"""G1 bike controller.

Layers
  nav      : pose (x, y, heading) from the geometry of successive gate distance/bearing fixes
  path     : smooth spline through the gates -> desired curvature -> lean command
  lean ref : second-order reference model for the lean, with the matching steer feedforward
  balance  : steer-into-the-lean feedback on (lean, lean rate + steer feedthrough)
  arms     : each arm pushes along its grip's path in proportion to the steer error and
             otherwise follows the torso; a hand that lets go searches for its grip again
  legs     : hip-pitch / knee targets step along joint-vs-crank curves; the lateral leg joints
             stay limp so the clipped feet are never twisted off the pedals

The servos are stiff and the targets are only updated at 20 Hz, so every joint that sits in a
closed chain (hands on the bar, feet on the pedals) is driven by small offsets from where it is
now, never by a far-away absolute target.

All model numbers below are simple relationships fitted to ride logs.
"""
import json
import math
import traceback

import numpy as np
from scipy.interpolate import CubicSpline

DT = 0.05
GRAV = 9.81
GATES = [(10.0, -2.5), (20.0, 2.5), (30.0, -2.5), (40.0, 0.0)]   # x ahead, y positive RIGHT

V_TARGET = 3.0
YAW_GAIN = 1.11          # yaw rate = YAW_GAIN * v * steer

# path following: curvature = feedforward(lookahead) - K_Y * cross-track error - K_PSI * heading error
K_Y = 0.10
K_PSI = 0.52
PATH_LEAD = 0.42         # s of lookahead for the curvature feedforward
# lean reference model (critically damped, natural frequency WR)
WR = 5.5
ACC_MAX = 3.5
ROLL_REF_H = 0.30        # height of the position reference point (sideslip = h*lean_rate/v)

# lean model:  lean_acc = LEAN_A*sin(lean) - LEAN_B*v^2*steer - (LEAN_KS*v)*steer_rate
LEAN_A = 10.0
LEAN_B = 1.15
LEAN_KS = 0.50

# ----------------------------------------------------------------------------- path
PATH_AMP = (2.6, 2.7, 2.7)     # lateral offset at gates 1..3 (gate centres are at 2.5)
PATH_YF = 0.0                  # lateral position at the finish
PATH_XK = 3.0                  # extra knot that makes the initial curvature zero


def _build_path():
    xs = [0.0, PATH_XK, 10.0, 20.0, 30.0, 40.0]

    def mk(yk):
        return CubicSpline(xs, [0.0, yk, -PATH_AMP[0], PATH_AMP[1], -PATH_AMP[2], PATH_YF],
                           bc_type=((1, 0.0), (2, 0.0)))
    c0 = float(mk(0.0)(0.0, 2))
    c1 = float(mk(-1.0)(0.0, 2))
    yk = -(0.0 - c0) / (c1 - c0)
    cs = mk(yk)
    step = 0.05
    xg = np.arange(0.0, 40.0 + 1e-9, step)
    return step, cs(xg), cs(xg, 1), cs(xg, 2)


P_STEP, P_Y, P_D1, P_D2 = _build_path()
P_N = len(P_Y)


def path(x):
    """Reference y(x) (positive right), slope, second derivative."""
    if x <= 0.0:
        return 0.0, 0.0, 0.0
    f = x / P_STEP
    i = int(f)
    if i >= P_N - 1:
        s = float(P_D1[-1])
        return float(P_Y[-1]) + s * (x - 40.0), s, 0.0
    a = f - i
    return (float(P_Y[i] * (1 - a) + P_Y[i + 1] * a), float(P_D1[i] * (1 - a) + P_D1[i + 1] * a),
            float(P_D2[i] * (1 - a) + P_D2[i + 1] * a))


# ----------------------------------------------------------------------------- helpers
def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ----------------------------------------------------------------------------- nav
class Nav:
    """Pose from the bearing/distance to the next gate (geometry of successive fixes)."""

    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.psi = 0.0
        self.prev = None

    def update(self, d, b, gp, v, steer, lean_rate):
        G = GATES[min(gp, len(GATES) - 1)]
        if self.prev is None:
            self.psi = 0.0
        else:
            d0, b0, gp0, v0, st0, lr0 = self.prev
            vm = 0.5 * (v + v0)
            ds = vm * DT
            dpsi_kin = YAW_GAIN * vm * 0.5 * (steer + st0) * DT
            sig = ROLL_REF_H * 0.5 * (lean_rate + lr0) / max(vm, 1.0)
            if gp == gp0:
                w = clip((min(d, d0) - 0.7) / 1.0, 0.0, 1.0)
                dpsi = dpsi_kin
                if w > 0.0:
                    for _ in range(3):
                        qx = d0 * math.cos(b0) - ds * math.cos(dpsi / 2 + sig)
                        qy = d0 * math.sin(b0) - ds * math.sin(dpsi / 2 + sig)
                        dpsi = wrap(math.atan2(qy, qx) - b)
                    dpsi = clip(dpsi, dpsi_kin - 0.04, dpsi_kin + 0.04)
                    dpsi = w * dpsi + (1 - w) * dpsi_kin
                self.psi = wrap(self.psi + dpsi)
            else:
                self.x += ds * math.cos(self.psi + dpsi_kin / 2 + sig)
                self.y += ds * math.sin(self.psi + dpsi_kin / 2 + sig)
                self.psi = wrap(math.atan2(G[1] - self.y, G[0] - self.x) - b)
        self.x = G[0] - d * math.cos(self.psi + b)
        self.y = G[1] - d * math.sin(self.psi + b)
        self.prev = (d, b, gp, v, steer, lean_rate)


# ----------------------------------------------------------------------------- legs
# joint angle vs pedal phase (right: crank angle, left: crank angle + pi), 3 harmonics
LEGFIT = {
    "right_hip_pitch": [-1.01266, -0.20735, 0.38512, 0.01476, 0.04304, 0.00293, -0.01023],
    "right_hip_roll": [0.00915, 0.00767, -0.00228, -0.00110, 0.00163, -0.00173, -0.00134],
    "right_hip_yaw": [0.02621, 0.00380, -0.01364, -0.00221, -0.00137, 0.00065, 0.00251],
    "right_knee": [1.61211, -0.12851, -0.59088, 0.01011, -0.00817, 0.00757, 0.01022],
    "right_ankle_pitch": [-0.00245, -0.00102, -0.00089, 0.00085, -0.00031, -0.00116, 0.00072],
    "right_ankle_roll": [0.01848, -0.01219, -0.00318, 0.00064, 0.00604, 0.00210, -0.00256],
    "left_hip_pitch": [-1.01359, -0.20768, 0.37954, 0.01495, 0.03735, 0.00246, -0.01274],
    "left_hip_roll": [-0.01285, -0.00195, -0.00226, 0.00240, 0.00020, 0.00066, -0.00025],
    "left_hip_yaw": [-0.01413, -0.00446, 0.01554, 0.00088, -0.00756, 0.00023, -0.00360],
    "left_knee": [1.60037, -0.12634, -0.58829, 0.01012, -0.00066, 0.00623, 0.01045],
    "left_ankle_pitch": [0.05951, -0.00075, -0.00097, 0.00044, -0.00166, -0.00174, 0.00025],
    "left_ankle_roll": [-0.02519, 0.01161, 0.00728, 0.00020, -0.00203, -0.00075, 0.00212],
}
ANKLE_PITCH0 = {"left": 0.0637, "right": 0.0021}


def fourier(co, th):
    return (co[0] + co[1] * math.cos(th) + co[2] * math.sin(th) + co[3] * math.cos(2 * th)
            + co[4] * math.sin(2 * th) + co[5] * math.cos(3 * th) + co[6] * math.sin(3 * th))


# ----------------------------------------------------------------------------- arms
# joint offset from the riding pose vs steer angle, cubic, LEFT-arm convention.
# The right arm is the mirror image: offset_R(steer) = sign * offset_L(-steer).
ARMFIT = {
    "shoulder_pitch": (-1.5108, 0.1840, 0.9341),
    "shoulder_roll": (-0.0131, -0.0478, -0.0191),
    "shoulder_yaw": (0.0126, -0.1065, -0.0371),
    "elbow": (0.7818, -0.0182, -0.8842),
    "wrist_roll": (0.0, 0.0, 0.0),
    "wrist_pitch": (0.0001, -0.5555, 1.5185),
    "wrist_yaw": (0.0, 0.0, 0.0),
}
ARM_FIT_RANGE = 0.38     # the fit is trusted up to this steer angle; beyond it the slope is held
ARM_MIRROR = {"shoulder_pitch": 1.0, "shoulder_roll": -1.0, "shoulder_yaw": -1.0, "elbow": 1.0,
              "wrist_roll": -1.0, "wrist_pitch": 1.0, "wrist_yaw": -1.0}
ARM_EPS = {"shoulder_pitch": 0.15, "elbow": 0.15, "shoulder_roll": 0.005, "shoulder_yaw": 0.005,
           "wrist_roll": 0.03, "wrist_pitch": 0.06, "wrist_yaw": 0.03}
ARM_EPS_FREE = {"shoulder_pitch": 0.12, "elbow": 0.12, "shoulder_roll": 0.06, "shoulder_yaw": 0.06,
                "wrist_roll": 0.06, "wrist_pitch": 0.08, "wrist_yaw": 0.06}
STEER_MAX = 0.48
SHOVE_JUMP = 0.12      # rad/s jump of the lean rate in one step that marks a shove (normal: < 0.03)
GENTLE_STEPS = 2       # steps of reduced arm push after a shove is detected
GENTLE_SCALE = 0.2
REGRAB_AMP = 0.25      # a free hand sweeps along its grip's path (in steer-angle units)
REGRAB_PERIOD = 0.3
PARK_HIP, PARK_KNEE, PARK_ROLL = -1.62, 2.50, 0.12   # loose leg: folded above the pedal circle, knee out
COAST_IN_FROM = 23.0   # m ahead: from here the bike can coast to the finish without pedalling


def _arm_poly(nm, d):
    a, b, c = ARMFIT[nm]
    r = ARM_FIT_RANGE
    if d > r:
        return a * r + b * r * r + c * r * r * r + (a + 2 * b * r + 3 * c * r * r) * (d - r)
    if d < -r:
        return -a * r + b * r * r - c * r * r * r + (a - 2 * b * r + 3 * c * r * r) * (d + r)
    return a * d + b * d * d + c * d * d * d


def _arm_poly_slope(nm, d):
    a, b, c = ARMFIT[nm]
    d = clip(d, -ARM_FIT_RANGE, ARM_FIT_RANGE)
    return a + 2 * b * d + 3 * c * d * d


def arm_offset(nm, side, steer):
    """Joint offset from the riding pose that goes with a steer angle."""
    if side == "left":
        return _arm_poly(nm, steer)
    return ARM_MIRROR[nm] * _arm_poly(nm, -steer)


def arm_slope(nm, side, steer):
    """d(arm_offset)/d(steer)."""
    if side == "left":
        return _arm_poly_slope(nm, steer)
    return -ARM_MIRROR[nm] * _arm_poly_slope(nm, -steer)


class Mem:
    q0 = None
    nav = Nav()
    step = 0
    u_int = 0.0
    steer_prev = 0.0
    c_last = 0.0
    # lean reference model
    pr = 0.0
    pdr = 0.0
    dff = [0.0, 0.0, 0.0]     # steer feedforward for times k-1, k, k+1
    # arms: slow record of how far (shoulder pitch, elbow) sit from the map (torso posture)
    post = {"left": [0.0, 0.0], "right": [0.0, 0.0]}
    hand_free_since = {"left": None, "right": None}
    foot_free_since = {"left": None, "right": None}
    pelvis_ref = 0.0
    waist_off = 0.0
    e_rate_prev = 0.0
    gentle = 0
    shove_time = -10.0
    regrab_soft = {"left": 0, "right": 0}
    log = {}


M = Mem()

def steer_command(state):
    """Navigation, path following, lean reference and balance -> commanded steer angle."""
    v = state["speed"]
    lean = state["lean"]
    lean_rate = state["lean_rate"]
    steer = state["steer"]

    nav = M.nav
    nav.update(state["waypoint_distance"], state["waypoint_bearing"], state["gates_passed"], v, steer, lean_rate)
    vv = clip(v, 2.2, 4.5)
    yr, dyr, _ = path(nav.x)
    _, dyl, ddyl = path(nav.x + PATH_LEAD * vv)
    psi_ref = math.atan(dyr)
    kap_ff = ddyl / (1 + dyl * dyl) ** 1.5
    e_y = clip((nav.y - yr) * math.cos(psi_ref), -1.2, 1.2)
    e_psi = clip(wrap(nav.psi - psi_ref), -0.4, 0.4)
    kap_des = clip(kap_ff - K_Y * e_y - K_PSI * e_psi, -0.31, 0.31)
    lean_cmd = clip(math.atan(vv * vv * kap_des / GRAV), -0.28, 0.28)

    # lean reference model + steer feedforward (inverse of the fitted lean model)
    pr_k, pdr_k = M.pr, M.pdr                       # reference at the current time
    acc = clip(WR * WR * (lean_cmd - M.pr) - 2.0 * WR * M.pdr, -ACC_MAX, ACC_MAX)
    M.pdr = clip(M.pdr + acc * DT, -0.9, 0.9)
    M.pr = clip(M.pr + M.pdr * DT, -0.29, 0.29)     # reference one step ahead
    ks = LEAN_KS * vv
    bv2 = LEAN_B * vv * vv
    u_r = (LEAN_A * math.sin(M.pr) - acc) / bv2
    tau = ks / bv2
    dff_next = M.dff[2] + (1.0 - math.exp(-DT / tau)) * (u_r - M.dff[2])
    M.dff = [M.dff[1], M.dff[2], dff_next]

    # balance feedback on lean and (lean rate + steer feedthrough)
    sc = (3.0 / vv) ** 2
    Kp = 2.9 * sc
    Kd = 0.6 * sc
    den = 1.0 + Kd * ks
    z = lean_rate + ks * M.steer_prev
    z_r = pdr_k + ks * M.dff[0]
    c = clip(M.dff[2] + (Kp / den) * (lean - pr_k) + (Kd / den) * (z - z_r), -STEER_MAX, STEER_MAX)
    M.steer_prev = steer
    # a sudden jump in the lean rate (a shove): go easy on the arms while it lasts
    e_rate = lean_rate - pdr_k
    if (abs(e_rate - M.e_rate_prev) > SHOVE_JUMP and state["time"] > 0.2
            and state["time"] - M.shove_time > 1.5):
        M.gentle = GENTLE_STEPS
        M.shove_time = state["time"]
    M.e_rate_prev = e_rate
    M.log.update({"c": round(c, 4), "dff": round(M.dff[2], 4), "lc": round(lean_cmd, 4), "pr": round(pr_k, 4),
                  "pdr": round(pdr_k, 4), "nx": round(nav.x, 3), "ny": round(nav.y, 3),
                  "npsi": round(nav.psi, 4), "kd": round(kap_des, 4), "kff": round(kap_ff, 4),
                  "ey": round(e_y, 3), "epsi": round(e_psi, 4)})
    return c


def arm_targets(state, q, q0, c, tg):
    t = state["time"]
    steer = state["steer"]
    grips = state["grips"]
    feet = state["feet_clipped"]
    # normally the arms only steer; if a foot is loose (the legs can then no longer hold the
    # torso's pitch) the arms also brace the torso: a stronger pull back to the nominal posture
    braced = not (feet["left"] and feet["right"])
    hold_gain, hold_max = (0.5, 0.05) if braced else (0.2, 0.01)
    gentle = M.gentle > 0
    gentle_scale = GENTLE_SCALE if M.gentle >= GENTLE_STEPS else 0.5     # first step softest
    if gentle:
        M.gentle -= 1
    M.log["gen"] = int(gentle)
    for side in ("left", "right"):
        sp = f"{side}_shoulder_pitch_joint"
        el = f"{side}_elbow_joint"
        if grips[side]:
            if M.hand_free_since[side] is not None:
                M.hand_free_since[side] = None
                M.regrab_soft[side] = 2            # ease in for two steps after taking hold again
            scale = gentle_scale if gentle else (0.35 if M.regrab_soft[side] > 0 else 1.0)
            if M.regrab_soft[side] > 0:
                M.regrab_soft[side] -= 1
            ps = M.post[side]
            for i, nm in enumerate(("shoulder_pitch", "elbow")):
                name = sp if i == 0 else el
                at_steer = arm_offset(nm, side, steer)
                # where this joint sits relative to the map at the measured steer (torso posture)
                dev = q[name] - q0[name] - at_steer
                ps[i] += 0.05 * (clip(dev, -0.2, 0.2) - ps[i])
                # push along the steering direction in proportion to the steer error; otherwise
                # follow the torso, with a weak bounded pull back to the nominal posture
                push = clip(arm_offset(nm, side, c) - at_steer, -scale * ARM_EPS[nm], scale * ARM_EPS[nm])
                tg[name] = q[name] + push + clip(-hold_gain * dev, -hold_max, hold_max)
            for nm in ("shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_pitch", "wrist_yaw"):
                name = f"{side}_{nm}_joint"
                tg[name] = q[name] + clip(q0[name] + arm_offset(nm, side, c) - q[name], -ARM_EPS[nm], ARM_EPS[nm])
        else:
            # a free hand sweeps along its grip's path around where the grip is now
            if M.hand_free_since[side] is None:
                M.hand_free_since[side] = t
            # (a search that starts at the expected spot and widens)
            dt_free = t - M.hand_free_since[side]
            amp = min(REGRAB_AMP, 0.05 + 0.8 * dt_free)
            ph = 2.0 * math.pi * dt_free / REGRAB_PERIOD
            s_free = clip(steer - amp * math.sin(ph) * (1.0 if side == "left" else -1.0), -0.6, 0.6)
            ps = M.post[side]
            # slower wobble across the path (hand up/down) so the search covers a patch
            wob = min(0.06, 0.15 * dt_free) * math.sin(2.0 * math.pi * dt_free / 1.1)
            for nm in ARMFIT:
                name = f"{side}_{nm}_joint"
                des = q0[name] + arm_offset(nm, side, s_free)
                if nm == "shoulder_pitch":
                    des += ps[0] + 0.38 * wob
                elif nm == "elbow":
                    des += ps[1] + 0.92 * wob
                tg[name] = q[name] + clip(des - q[name], -ARM_EPS_FREE[nm], ARM_EPS_FREE[nm])


def waist_target(state, q, q0, tg):
    """With both hands off, lean the torso back by however much the pelvis has tipped forward, so
    the shoulders (and the free hands' search) stay where the handlebar is."""
    wp = "waist_pitch_joint"
    pelvis = state["torso_tilt_forward"] - q[wp]
    grips = state["grips"]
    if grips["left"] and grips["right"]:
        if abs(M.waist_off) < 0.01:
            M.pelvis_ref += 0.05 * (pelvis - M.pelvis_ref)
        M.waist_off += clip(0.0 - M.waist_off, -0.003, 0.003)        # ease back slowly (hands are on)
    elif not (grips["left"] or grips["right"]):
        want = -clip(pelvis - M.pelvis_ref, -0.25, 0.25)
        M.waist_off += clip(want - M.waist_off, -0.06, 0.06)
    # with one hand holding, the torso is left where it is (moving it would load that grip)
    tg[wp] = clip(q0[wp] + M.waist_off, -0.05, 0.50)


def leg_targets(state, q, tg):
    t = state["time"]
    v = state["speed"]
    phi = state["crank_angle"]
    clipped = state["feet_clipped"]
    both = clipped["left"] and clipped["right"]
    err = V_TARGET - v
    M.u_int = clip(M.u_int + 0.08 * err * DT, -0.08, 0.12)
    u = clip(0.065 * v + 0.15 * err + M.u_int, 0.0, 0.40) * clip(t / 0.4, 0.0, 1.0)
    if state["cadence"] > 8.0:
        u = min(u, 0.1)
    grips = state["grips"]
    if not both:
        # a foot is loose: near the finish just coast in; further out keep pedalling with the
        # other leg, but only while both hands hold
        one_leg = (clipped["left"] or clipped["right"]) and grips["left"] and grips["right"]
        if not one_leg or M.nav.x > COAST_IN_FROM:
            u = 0.0
    M.log["u"] = round(u, 3)

    for side, phase in (("right", 0.0), ("left", math.pi)):
        th = phi + phase
        names = {nm: f"{side}_{nm}_joint" for nm in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")}
        if clipped[side]:
            M.foot_free_since[side] = None
            for nm in ("hip_pitch", "knee"):
                co = LEGFIT[f"{side}_{nm}"]
                j = names[nm]
                qf0 = fourier(co, th)
                qf1 = fourier(co, th + u)
                tg[j] = q[j] + (qf1 - qf0) + clip(0.40 * (qf0 - q[j]), -0.05, 0.05)
            j = names["ankle_pitch"]
            tg[j] = q[j] + clip(ANKLE_PITCH0[side] - q[j], -0.10, 0.10)
            j = names["hip_roll"]
            tg[j] = q[j] + clip(0.3 * (LEGFIT[f"{side}_hip_roll"][0] - q[j]), -0.012, 0.012)
            j = names["hip_yaw"]
            tg[j] = q[j] + clip(0.2 * (LEGFIT[f"{side}_hip_yaw"][0] - q[j]), -0.006, 0.006)
            tg[names["ankle_roll"]] = q[names["ankle_roll"]]
        else:
            # loose foot: park the leg folded up above the pedal circle (clear of the turning
            # crank) and keep pedalling with the other leg
            if M.foot_free_since[side] is None:
                M.foot_free_since[side] = t
            sgn = 1.0 if side == "left" else -1.0
            park = {"hip_pitch": PARK_HIP, "knee": PARK_KNEE, "ankle_pitch": ANKLE_PITCH0[side],
                    "hip_roll": sgn * PARK_ROLL, "hip_yaw": 0.0, "ankle_roll": 0.0}
            for nm, j in names.items():
                tg[j] = q[j] + clip(park[nm] - q[j], -0.10, 0.10)


def control(state):
    tg = {}
    M.log = {"t": round(state["time"], 3)}
    try:
        if M.q0 is None:
            M.q0 = dict(state["targets"])
        q0 = M.q0
        q = {k: a[0] for k, a in state["joints"].items()}
        M.step += 1
    except Exception:
        print("ERR " + traceback.format_exc())
        return {}
    try:
        M.c_last = steer_command(state)
    except Exception:
        print("ERR steer " + traceback.format_exc())
    try:
        arm_targets(state, q, q0, M.c_last, tg)
    except Exception:
        print("ERR arms " + traceback.format_exc())
    try:
        for name in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
            tg[name] = q0[name]
        waist_target(state, q, q0, tg)
        leg_targets(state, q, tg)
    except Exception:
        print("ERR legs " + traceback.format_exc())
    try:
        M.log["g"] = [int(state["grips"]["left"]), int(state["grips"]["right"])]
        M.log["f"] = [int(state["feet_clipped"]["left"]), int(state["feet_clipped"]["right"])]
        print(json.dumps(M.log))
    except Exception:
        pass
    return {"targets": tg, "throttle": 0.0}
