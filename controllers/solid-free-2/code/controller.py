"""Bike-riding controller.

Steering: the arms turn the bar with a pattern measured in attempt 1:
  per rad of steer: L shoulder pitch -1.28, R shoulder pitch +1.28,
  L elbow +0.13, R elbow -0.12, wrist yaws ~ -0.45, plus the wrist bend of
  the hand the bar pulls back; wrists are kept compliant while holding.
Balance: steer into the lean, delta = K1 (phi - phi_des) + K2 phidot + Kff phi_des,
  steer capped at 0.34 rad (0.40 when the bike is really falling).
Navigation: heading from the bearing rate (steer kinematics near gates),
  position from the gate bearing/distance; cross-track + heading control with
  curvature feedforward (lead = measured 0.3 s lag) on a smooth path through
  the gate centres; the planned turn is dropped when far off the path close
  to a gate.
Grip loss: a free hand goes to where its grip is, the torso is brought back
  to its riding pose, and a hand that grips again eases into the command.
Throttle: at most 0.08 m/s above the current speed, to avoid torque bursts.
"""
import math

DT = 0.05
G_STEER = 0.78        # steer per rad of differential shoulder pitch
GATES = [(10.0, 2.5), (20.0, -2.5), (30.0, 2.5), (40.0, 0.0)]  # (x fwd, y left)
AMP = 2.5
X0 = 0.9              # first curve starts here (absorbs the start-up lag)
SPEED = 3.0
LEAD = 0.30           # s, lag from lean command to achieved curvature
CURV_GAIN = 1.07      # achieved curvature-lean per commanded lean
PRELOAD = 0.04        # rad of shoulder pitch pushing both hands into the bar

ARM_PATTERN = {        # joint: d(target)/d(steer)
    "left": {"left_shoulder_pitch_joint": -1.0 / G_STEER,
             "left_elbow_joint": +0.13,
             "left_wrist_yaw_joint": -0.45},
    "right": {"right_shoulder_pitch_joint": +1.0 / G_STEER,
              "right_elbow_joint": -0.12,
              "right_wrist_yaw_joint": -0.45},
}

S = {
    "base": None,
    "psi": 0.0,
    "prev": None,        # (brg, dist, v, delta, phi, gates)
    "pos": (0.0, 0.0),
    "phi_des": 0.0,
    "dcmd": 0.0,
    "wp_trim": 0.0,
    "wr_trim": 0.0,
    "eng": {"left": 1.0, "right": 1.0},
}


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def path(x):
    """y_ref, dy/dx, d2y/dx2 of the reference path."""
    A = AMP
    k = math.pi / 10.0
    if x <= X0 or x >= 40.0:
        return 0.0, 0.0, 0.0
    if x < 10.0:
        k1 = math.pi / (10.0 - X0)
        u = x - X0
        return 0.5 * A * (1 - math.cos(k1 * u)), 0.5 * A * k1 * math.sin(k1 * u), 0.5 * A * k1 * k1 * math.cos(k1 * u)
    if x < 30.0:
        return -A * math.cos(k * x), A * k * math.sin(k * x), A * k * k * math.cos(k * x)
    u = x - 30.0
    return 0.5 * A * (1 + math.cos(k * u)), -0.5 * A * k * math.sin(k * u), -0.5 * A * k * k * math.cos(k * u)


def arm_targets(base, dcmd, delta, grips, eng=None):
    """Arm joint targets that turn the bar to dcmd.

    Linear pattern plus the wrist bend of the hand that the bar pulls back
    (left hand when steering left, right hand when steering right), which
    beyond ~0.175 rad grows ~1.1 rad/rad in pitch and ~0.9 rad/rad extra in
    yaw (measured, x1.3 since the wrists were still resisting)."""
    out = {}
    for side, pat in ARM_PATTERN.items():
        # a hand that has let go goes to where its grip actually is
        if not grips[side]:
            sd = clip(delta, -0.45, 0.45)
        else:
            w = 1.0 if eng is None else eng[side]
            sd = w * dcmd + (1.0 - w) * clip(delta, -0.45, 0.45)
        for j, k in pat.items():
            out[j] = base[j] + k * sd
        pulled = (side == "left" and sd < 0) or (side == "right" and sd > 0)
        if pulled:
            ex = max(0.0, abs(sd) - 0.175)
            out[side + "_wrist_pitch_joint"] = base[side + "_wrist_pitch_joint"] - 1.4 * ex
            out[side + "_wrist_yaw_joint"] += -1.15 * ex if sd > 0 else 1.15 * ex
        else:
            out[side + "_wrist_pitch_joint"] = base[side + "_wrist_pitch_joint"]
    return out


def curvature(x):
    _, y1, y2 = path(x)
    return y2 / (1 + y1 * y1) ** 1.5


def control(state):
    t = state["time"]
    if S["base"] is None:
        S["base"] = dict(state["targets"])
    base = S["base"]

    phi = state["lean"]
    phid = state["lean_rate"]
    delta = state["steer"]
    v = max(state["speed"], 0.3)
    brg = state["waypoint_bearing"]
    dist = state["waypoint_distance"]
    gp = state["gates_passed"]
    grips = state["grips"]

    # ---- heading estimate ----
    gi = min(gp, len(GATES) - 1)
    prev = S["prev"]
    if prev is not None:
        pbrg, pdist, pv, pdelta, pphi, pgp = prev
        if pgp == gp and dist > 0.6 and pdist > 0.6:
            # exact kinematics of the bearing to a fixed point
            db = (brg - pbrg + math.pi) % (2.0 * math.pi) - math.pi
            dpsi = db - DT * 0.5 * (v * math.sin(brg) / dist + pv * math.sin(pbrg) / pdist)
        else:
            dm = 0.5 * (delta + pdelta)
            pm = 0.5 * (phi + pphi)
            dpsi = -DT * 0.5 * (v + pv) * math.tan(dm) / (0.92 * math.cos(pm))
        S["psi"] += dpsi
        if pgp != gp:
            # re-anchor: position known well from the gate just passed
            px, py = S["pos"]
            px += v * DT * math.cos(S["psi"])
            py += v * DT * math.sin(S["psi"])
            gx, gy = GATES[gi]
            S["psi"] = math.atan2(gy - py, gx - px) + brg
            print("ANCHOR gate=%d psi=%.3f pos=(%.2f,%.2f)" % (gp, S["psi"], px, py))
    S["prev"] = (brg, dist, v, delta, phi, gp)
    psi = S["psi"]
    gx, gy = GATES[gi]
    th = psi - brg
    px = gx - dist * math.cos(th)
    py = gy - dist * math.sin(th)
    S["pos"] = (px, py)

    # ---- navigation: path following ----
    yr, y1, _ = path(px)
    psi_r = math.atan(y1)
    e_y = (yr - py) * math.cos(psi_r)          # + : path is to the left
    e_psi = psi_r - psi                         # + : path heads more left
    # near a gate: drop the planned turn if far off the path
    ky = 0.065
    kpsi = 0.37
    ff_scale = 1.0
    if dist < 6.0:
        ff_scale = clip(1.0 - (abs(e_y) - 0.4) / 0.6, 0.0, 1.0)
    x_lead = px + v * LEAD * math.cos(psi_r)
    kap = ff_scale * curvature(x_lead) + ky * e_y + kpsi * e_psi
    c_cmd = clip(-kap, -0.35, 0.35)             # right-positive curvature command
    pd = math.atan(v * v * c_cmd / 9.81) / CURV_GAIN   # lean right for a right turn
    pd = clip(pd, -0.25, 0.25)
    if abs(phi) > 0.45:
        pd = 0.0
    step = 0.5 * DT
    S["phi_des"] += clip(pd - S["phi_des"], -step, step)
    phi_des = S["phi_des"]

    # ---- balance: steer into the lean ----
    sc = (3.0 / v) ** 2
    K1 = clip(2.6 * sc, 1.2, 5.0)
    K2 = clip(0.15 * (3.0 / v), 0.05, 0.25)
    Kff = clip(1.05 * sc, 0.5, 3.0)
    dd = K1 * (phi - phi_des) + K2 * phid + Kff * phi_des
    # hands have let go in sustained hard turns (steer ~0.3-0.4): keep the
    # steer within 0.34 unless the bike is really falling
    emergency = abs(phi) > 0.25 or abs(phi - phi_des) > 0.15 or abs(phid) > 0.6
    lim = 0.40 if emergency else 0.34
    dd = clip(dd, -lim, lim)
    if not (grips["left"] or grips["right"]):
        # no hand on the bar: the command can't act, so let it follow the
        # bar, so a hand that grips again starts from where the bar is
        S["dcmd"] = clip(delta, -0.45, 0.45)
    dd = S["dcmd"] + clip(dd - S["dcmd"], -0.10, 0.10)
    S["dcmd"] = dd

    # a hand that has just gripped again eases from the bar's actual angle
    # to the command over ~0.3 s instead of yanking the bar
    for side in ("left", "right"):
        if grips[side]:
            S["eng"][side] = min(1.0, S["eng"][side] + DT / 0.3)
        else:
            S["eng"][side] = 0.0
    targets = arm_targets(base, dd, delta, grips, S["eng"])
    # preload: both holding arms push the bar forward a little (equal and
    # opposite about the steering axis, so no net steering torque); the hand
    # on the inside of a turn, which pulls the bar back, then has to overcome
    # the preload before it is in tension. Hands have let go mostly that way.
    for side in ("left", "right"):
        if grips[side]:
            targets[side + "_shoulder_pitch_joint"] -= PRELOAD * S["eng"][side] * min(1.0, t / 0.5)
    # the wrists are weak (5 N.m) and, when they fight the bar's orientation,
    # push the hand off its grip; while a hand holds, let its wrist pitch and
    # yaw follow the bar, nudged at most 0.04 rad toward the pattern
    for side in ("left", "right"):
        if grips[side]:
            for j in (side + "_wrist_pitch_joint", side + "_wrist_yaw_joint"):
                q = state["joints"][j][0]
                targets[j] = q + clip(targets[j] - q, -0.04, 0.04)

    # ---- torso posture: while a hand is off, bring the torso back to its
    # riding pose (pitch 0.25 rad, rolled with the bike) so the hands can
    # find their grips again; relax the correction once both hands hold ----
    fwd = state["torso_tilt_forward"]
    rel_roll = state["torso_tilt_right"] - phi
    if not (grips["left"] and grips["right"]):
        S["wp_trim"] = clip(S["wp_trim"] - 2.0 * (fwd - 0.25) * DT, -0.25, 0.15)
        S["wr_trim"] = clip(S["wr_trim"] - 2.0 * rel_roll * DT, -0.2, 0.2)
    else:
        S["wp_trim"] *= 1.0 - DT / 1.0
        S["wr_trim"] *= 1.0 - DT / 1.0
    # and always lean against a forward pitch of the torso (slowing down,
    # backpack), which otherwise pushes the hands off the bar
    wp_p = -0.8 * clip(fwd - 0.25, -0.05, 0.15)
    targets["waist_pitch_joint"] = base["waist_pitch_joint"] + S["wp_trim"] + wp_p
    targets["waist_roll_joint"] = base["waist_roll_joint"] + S["wr_trim"]

    # ---- throttle: a full step to 3 m/s lets the motor burst torque after a
    # big speed dip, eating the rear tire's grip; a target at most 0.08 m/s
    # above the current speed (~1.4 m/s^2 by a fit to attempt 16) limits
    # that, yet holds speed through hard turns (cornering drag ~6.8 steer^2
    # m/s^2), where slowing down pitches the torso into the bar. ----
    throttle = v + clip(SPEED - v, -0.03, 0.08)

    print("t=%.2f phi=%+.3f phid=%+.3f del=%+.3f dcmd=%+.3f pdes=%+.3f pd=%+.3f psi=%+.3f pos=(%.2f,%+.2f) ey=%+.2f epsi=%+.3f brg=%+.3f d=%.2f g=%d grips=%d%d seat=%d ffs=%.2f thr=%.2f v=%.2f" % (
        t, phi, phid, delta, dd, phi_des, pd, psi, px, py, e_y, e_psi, brg, dist, gp,
        grips["left"], grips["right"], state["seated"], ff_scale, throttle, v))
    return {"targets": targets, "throttle": throttle}
