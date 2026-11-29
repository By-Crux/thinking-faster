"""Bike-riding controller for the G1 humanoid.

Cascade of plain feedback loops (no model rollouts):
  guidance : follow a smooth reference path through the gates: the path's own curvature as
             feed-forward, plus feedback on lateral offset and heading error -> desired lean,
             passed through a smooth (rate- and acceleration-limited) reference filter
  balance  : PD on lean error -> desired steer angle (steer into the fall)
  steering : desired steer angle -> small, smooth increments of the arm joints, computed
             relative to where the arms actually are, so the arms give way to the handlebar
             instead of fighting it (the grips let go when pulled hard).
"""
import json
import math

DT = 0.05
G_ACC = 9.81

# ---- course: x forward, y to the RIGHT (so left is negative), metres from the start ----
GATE_CENTRES = [(10.0, -2.5), (20.0, 2.5), (30.0, -2.5), (40.0, 0.0)]
AMP = 2.4                                  # lateral offset of the path at each gate line:
                                           # the rider's body passes mid-way between the posts
NODE_X = [0.0, 10.0, 20.0, 30.0, 40.0]
NODE_Y = [0.0, -AMP, AMP, -AMP, 0.0]
SEG = 10.0
# Between two gates the path's second derivative is a trapezoid: constant for A_FLAT metres
# after a gate, a linear swing to the opposite value, constant again for A_FLAT metres before
# the next gate.  For the same sideways travel this needs less curvature at the gates than a
# sine wave does.
A_FLAT = 3.0
D_TRAP = 25.0 / 3.0 + 5.0 * A_FLAT / 3.0 - A_FLAT * A_FLAT / 6.0
# first and last legs: quintic blend 0->1 with zero slope/curvature at 0, zero slope at 1 and
# the second derivative there that matches the trapezoid of the neighbouring leg
_QK = 100.0 / D_TRAP
QA5 = (12.0 - _QK) / 2.0
QA4 = -3.0 - 2.0 * QA5
QA3 = 4.0 + QA5

# ---- tuning ----
V_CRUISE = 3.0
V_BOOST = 0.4            # m/s added while the bike hangs deep in a lean at near-full lock:
                         # more speed rights it with the same steer angle
T_LEAD = 0.40            # s, how far ahead the feed-forward curvature is read (the lag of
                         # the lean-reference filter, 2/WF)
L_COM = 1.0              # m, height of the point that is steered along the path (about g/a
                         # of the fitted lean response): it does not swing the wrong way
                         # when the bike countersteers
WN = 0.9                 # rad/s, path-following bandwidth with no load on the back
WN_LOAD = 0.3            # ... reduced by this much per 8 kg of load (a load slows the lean
                         # response; with the unloaded gains the bike then weaves, and the
                         # weave grows)
WN_MIN = 0.5
KD_LOAD = 0.10           # extra lean-rate gain per 8 kg of load
SAG_PER_8KG = 0.024      # rad of waist-pitch sag that an 8 kg backpack causes (measured)
ZETA = 1.0
R_LOOP = 4.0             # m, radius of the circle ridden to re-approach a missed gate
LOOP_TIMEOUT = 16.0      # s
GATE_HALF = 1.5          # m, posts are this far either side of a gate's centre
POST_LOOK = 3.0          # m before the gate line where post clearance is checked
POST_CLEAR = 0.8         # m, wanted clearance between the bike's centre line and a post
                         # centre (a post was clipped by the handlebar at about 0.6 m)
POST_PUSH = 0.15         # rad of lean used to move away from a post
D_SAT_LOOP = 1.6         # m, same while converging on the re-approach circle (faster)
D_SAT = 0.7              # m, lateral offset beyond which the bike closes on the path at a
                         # steady, modest speed instead of ever faster (no overshoot)
PHI_FB_MAX = 0.18        # rad, limit of the lean asked for by path feedback
PHI_MAX = 0.30           # max commanded lean (rad)
WF = 5.0                 # rad/s, lean-reference filter
PHI_RATE_MAX = 0.35      # rad/s
PHI_ACC_MAX = 0.8        # rad/s^2
E_MAX = 0.07             # rad, the lean reference is kept this close to the actual lean
W_EFF = 1.07             # effective wheelbase for steer feed-forward (m)
K_YAW = 1.117            # yaw rate = K_YAW * v * tan(steer)   (fitted from logs)
H_REF = 0.274            # m, height of the point the waypoint is measured from (fitted)
KP0 = 3.0                # steer per lean error at 3 m/s
KD0 = 0.30               # steer per lean-rate error at 3 m/s
KFFD = 0.26              # extra steer per rate of the lean reference (from the lean fit)
DELTA_MAX = 0.55

# steering through the arms
KS = 0.60                # fraction of the steer error asked for per step
# When its target jumps by more than about 0.06 rad the shoulder-pitch servo saturates (25 N.m)
# and lags; if the elbow then runs ahead, the hand leaves the grip's path and the grip lets go.
# So (a) the steer increment per step is limited through the shoulder-pitch increment it implies,
# and (b) each arm's other joints are slaved to where that arm's own shoulder actually is.
DQ_MAX = 0.070           # rad, max shoulder-pitch target increment per step, both hands holding
DQ_BOOST = 0.015         # extra allowed only when the lean is large and still growing
DQ_MAX_ONE = 0.045       # while only one hand holds (or one has just re-gripped)
DU_MAX = 0.04            # max change of the steer increment per step
DU_MAX_ONE = 0.025
KAPPA = 0.6              # pull of roll/yaw/elbow toward the pose consistent with the shoulder
GAMMA = 0.8              # share of the commanded increment the shoulder is expected to make
EPS = 0.10               # weak pull of the arm joints toward their nominal pose
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"]
# nominal arm path: joint offset from the riding pose as a polynomial in steer (c1, c2, c3),
# plus a linear correction for how far the torso has pitched forward / rolled relative to the
# bike (kF, kR).  Fitted from the arms' measured motion while they followed the handlebar
# compliantly (both hands gripping).
PATH = {
    "left": {"shoulder_pitch": (-0.966, -0.212, 0.065, 0.36, 0.0),
             "shoulder_roll": (0.0565, -0.0765, -0.094, 0.124, 0.0),
             "shoulder_yaw": (0.305, -0.391, 0.05, 0.243, 0.17),
             "elbow": (0.666, 0.403, -0.207, -1.19, 0.85)},
    "right": {"shoulder_pitch": (0.966, -0.212, -0.065, 0.36, 0.0),
              "shoulder_roll": (0.0565, 0.0765, -0.094, -0.124, 0.0),
              "shoulder_yaw": (0.305, 0.391, 0.05, -0.243, 0.17),
              "elbow": (-0.666, 0.403, 0.207, -1.19, -0.85)},
}
TILT_F0 = 0.25           # torso forward tilt of the riding pose
# posture: slow corrections at the waist.  Pitch: take out the sag of the waist servo under a
# load on the back, so the torso sits on the pelvis as in the riding pose.  Roll: keep the
# torso upright on the bike when the pelvis has shifted on the saddle.
K_WAIST_PITCH = 1.0      # 1/s
WAIST_PITCH_MAX = 0.06   # rad
K_WAIST_ROLL = 0.5       # 1/s
WAIST_ROLL_MAX = 0.06    # rad
# a hand that has let go only takes hold again after it has been more than 10 cm away from
# its grip and then comes back to within about 2-3 cm (measured in practice): lift it ~14 cm
AWAY = {"shoulder_pitch": 0.28, "shoulder_roll": 0.0, "shoulder_yaw": 0.0, "elbow": -0.70}
RETURN_WAIT = 10         # steps to wait at the grip before backing off and trying again
TEST_RELEASE = False     # practice only: let go of the left grip on the last leg, to test re-gripping
TEST_MISS = None         # practice only: (path node, lateral offset) to miss a gate on purpose; None = off

S = {
    "k": 0,
    "q0": None,
    "psi": 0.0,
    "prev": None,          # (forward, right, gates_passed) of the waypoint last step
    "phi_ref": 0.0,
    "phi_ref_dot": 0.0,
    "u": 0.0,
    "prd_f": 0.0,
    "soft": 0,
    "thr": V_CRUISE,
    "wp_i": 0.0,
    "wr_i": 0.0,
    "loop": None,
    "gave_up": -1,
    "tm_done": False,
    "tested": False,
    "arm": {
        "left": {"mode": "hold", "timer": 0, "scale": 1.0, "dev": {j: 0.0 for j in ARM}},
        "right": {"mode": "hold", "timer": 0, "scale": 1.0, "dev": {j: 0.0 for j in ARM}},
    },
}


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _quintic(s):
    f1 = 3.0 * QA3 * s * s + 4.0 * QA4 * s ** 3 + 5.0 * QA5 * s ** 4
    f2 = 6.0 * QA3 * s + 12.0 * QA4 * s * s + 20.0 * QA5 * s ** 3
    return QA3 * s ** 3 + QA4 * s ** 4 + QA5 * s ** 5, f1, f2


def path(x):
    """Reference path at x: lateral position, slope dy/dx and curvature (right-positive)."""
    if x <= NODE_X[0]:
        return NODE_Y[0], 0.0, 0.0
    if x >= NODE_X[-1]:
        return NODE_Y[-1], 0.0, 0.0
    n = len(NODE_X) - 1
    i = min(int(x // SEG), n - 1)
    s = (x - NODE_X[i]) / SEG
    if i == 0:
        f, f1, f2 = _quintic(s)
        a = NODE_Y[1] - NODE_Y[0]
        y, dy, ddy = NODE_Y[0] + a * f, a * f1 / SEG, a * f2 / (SEG * SEG)
    elif i == n - 1:
        f, f1, f2 = _quintic(1.0 - s)
        a = NODE_Y[i] - NODE_Y[i + 1]
        y, dy, ddy = NODE_Y[i + 1] + a * f, -a * f1 / SEG, a * f2 / (SEG * SEG)
    else:
        c = 0.5 * (NODE_Y[i + 1] - NODE_Y[i]) / D_TRAP
        xi = x - NODE_X[i]
        if xi <= A_FLAT:
            y, dy, ddy = NODE_Y[i] + 0.5 * c * xi * xi, c * xi, c
        elif xi >= SEG - A_FLAT:
            z = SEG - xi
            y, dy, ddy = NODE_Y[i + 1] - 0.5 * c * z * z, c * z, -c
        else:
            u = xi - A_FLAT
            w = SEG - 2.0 * A_FLAT
            y = NODE_Y[i] + 0.5 * c * A_FLAT * A_FLAT + c * A_FLAT * u + c * (0.5 * u * u - u ** 3 / (3.0 * w))
            dy = c * A_FLAT + c * (u - u * u / w)
            ddy = c * (1.0 - 2.0 * u / w)
    return y, dy, ddy / (1.0 + dy * dy) ** 1.5


def arm_nominal(side, j, steer, tf, tr):
    """Nominal joint offset and its slope against steer (tf, tr: torso pitch / roll offsets)."""
    c1, c2, c3, kf, kr = PATH[side][j]
    d = clip(steer, -0.55, 0.55)
    off = c1 * d + c2 * d * d + c3 * d * d * d + kf * tf + kr * tr
    return off, c1 + 2.0 * c2 * d + 3.0 * c3 * d * d


LAST = {"out": {}}


def control(state):
    """Called by the simulation every 50 ms.  Never raises: on an unexpected error the last
    good command is repeated (an exception would freeze the robot for the rest of the ride)."""
    try:
        LAST["out"] = _control(state)
    except Exception as exc:  # pragma: no cover - safety net only
        print(json.dumps({"error": repr(exc)}))
    return LAST["out"]


def _control(state):
    k = S["k"]
    t = state["time"]
    v = max(state["speed"], 0.5)
    lean = state["lean"]
    lean_rate = state["lean_rate"]
    steer = state["steer"]
    beta = state["waypoint_bearing"]
    dist = state["waypoint_distance"]
    gp = state["gates_passed"]
    joints = state["joints"]
    grips = state["grips"]

    if S["q0"] is None:
        S["q0"] = dict(state["targets"])
    q0 = S["q0"]

    # ---------------- heading / position estimate ----------------
    # The waypoint is measured from the rear axle (H_REF above the ground), which swings
    # sideways as the bike leans; work with the rear tyre's contact point instead.
    # Heading change comes from the geometry of two successive waypoint measurements,
    # bridged with the steer-angle yaw rate very close to a gate and when the waypoint switches.
    fwd = dist * math.cos(beta)
    rgt = dist * math.sin(beta) + H_REF * math.sin(lean)
    prev = S["prev"]
    if prev is not None:
        pf, pr, pgp = prev
        dpsi_kin = K_YAW * v * math.tan(steer) * DT
        if pgp == gp and math.hypot(fwd, rgt) > 0.5 and math.hypot(pf, pr) > 0.5:
            # the waypoint is fixed on the ground: its sideways shift between two steps gives
            # the heading change (valid for a waypoint ahead or behind; not when exactly abeam)
            a1 = fwd + pf
            dpsi = 2.0 * math.atan((pr - rgt) / a1) if abs(a1) > 0.2 else dpsi_kin
            if abs(dpsi - dpsi_kin) > 0.04:
                dpsi = dpsi_kin
        else:
            dpsi = dpsi_kin
        S["psi"] += dpsi
    S["prev"] = (fwd, rgt, gp)
    psi = S["psi"]
    gi = min(gp, len(GATE_CENTRES) - 1)
    gx, gy = GATE_CENTRES[gi]
    cps, sps = math.cos(psi), math.sin(psi)
    x = gx - (fwd * cps - rgt * sps)
    y = gy - (fwd * sps + rgt * cps)

    # ---------------- guidance -> lean reference ----------------
    n_wp = len(GATE_CENTRES)
    if TEST_MISS and not S["tm_done"]:
        # practice only: bend the path so that one gate is missed on purpose
        NODE_Y[TEST_MISS[0]] = TEST_MISS[1]
    loop = S["loop"]
    if loop is not None and (gp != loop["gate"] or t - loop["t0"] > LOOP_TIMEOUT):
        if gp == loop["gate"]:
            S["gave_up"] = loop["gate"]
        S["loop"] = loop = None
    if loop is None and gp < n_wp and x > gx + 0.8 and S["gave_up"] != gp and t < 30.0:
        # went past the gate line without passing the gate: ride a full circle that comes
        # back through the gate's centre, heading the right way
        if TEST_MISS and not S["tm_done"]:
            S["tm_done"] = True
            NODE_Y[TEST_MISS[0]] = (-AMP, AMP, -AMP, 0.0)[TEST_MISS[0] - 1]
        # circle through the gate's centre, turning the way the slalom itself turns there
        # (centre of the circle on the course's centre-line side), so that the bike leaves
        # the circle at the gate in the same state as on the normal path
        if abs(gy) > 0.1:
            dirn = -1.0 if gy > 0.0 else 1.0
        else:
            dirn = -1.0 if y > gy else 1.0
        S["loop"] = loop = {"gate": gp, "cx": gx, "cy": gy + dirn * R_LOOP, "dirn": dirn, "t0": t}
    if loop is not None:
        rx, ry = x - loop["cx"], y - loop["cy"]
        rho = math.hypot(rx, ry)
        psi_p = math.atan2(ry, rx) + loop["dirn"] * math.pi / 2
        d_path = -loop["dirn"] * (rho - R_LOOP)
        kappa = loop["dirn"] / R_LOOP
        mode = "loop"
    else:
        yp, dyp, _ = path(x)
        psi_p = math.atan(dyp)
        _, _, kappa = path(x + v * T_LEAD * math.cos(psi_p))
        d_path = (y - yp) * math.cos(psi_p)
        mode = "path"
    th = psi - psi_p
    th = math.atan2(math.sin(th), math.cos(th))
    sth = math.sin(th) if abs(th) < math.pi / 2 else math.copysign(1.0, th)
    # lateral offset and lateral speed of the point L_COM above the tyre contact line
    d_lat = d_path + L_COM * math.sin(lean)
    d_dot = v * sth + L_COM * lean_rate * math.cos(lean)
    d_sat = D_SAT if loop is None else D_SAT_LOOP
    # the load on the back, as felt by the waist servo (0 = none, 1 = about 8 kg)
    load = clip(S["wp_i"] / SAG_PER_8KG, 0.0, 1.6)
    wn = max(WN_MIN, WN - WN_LOAD * load)
    phi_fb = clip(-(wn * wn * clip(d_lat, -d_sat, d_sat) + 2.0 * ZETA * wn * d_dot) / G_ACC,
                  -PHI_FB_MAX, PHI_FB_MAX)
    # keep clear of the posts of the gate ahead: shortly before the gate line, predict where
    # the bike crosses it if it keeps its present lean.  Too close to a post on the inside:
    # lean toward the middle of the gate.  On the post line or just outside it: lean away
    # and pass outside (the gate is then taken on a second approach, see the loop above).
    push = 0.0
    psi_w = math.atan2(sps, cps)
    if gp < n_wp and gx - POST_LOOK < x < gx + 0.3 and abs(psi_w) < 1.0:
        t_go = clip((gx - x) / max(v * math.cos(psi_w), 1.0), 0.0, 1.0)
        vy = v * math.sin(psi_w) + L_COM * lean_rate * math.cos(lean)
        sl = math.sin(lean)
        y_body = y + L_COM * sl + vy * t_go + 0.5 * G_ACC * math.tan(lean) * t_go * t_go
        o = y_body - 0.5 * L_COM * sl - gy          # crossing point relative to the gate centre
        clear = POST_CLEAR + 0.5 * L_COM * abs(sl)
        if GATE_HALF - clear <= abs(o) < GATE_HALF:
            push = -math.copysign(POST_PUSH * min(1.0, (abs(o) - (GATE_HALF - clear)) / 0.25 + 0.2), o)
            if phi_fb * push <= 0.0 or abs(phi_fb) < abs(push):
                phi_fb = push
        elif GATE_HALF <= abs(o) < GATE_HALF + clear + 0.15:
            push = math.copysign(POST_PUSH, o)
            phi_fb = push
    phi_des = clip(math.atan(v * v * kappa / G_ACC) + phi_fb, -PHI_MAX, PHI_MAX)
    # smooth second-order reference filter with rate and acceleration limits
    acc = WF * WF * (phi_des - S["phi_ref"]) - 2.0 * WF * S["phi_ref_dot"]
    acc = clip(acc, -PHI_ACC_MAX, PHI_ACC_MAX)
    S["phi_ref_dot"] = clip(S["phi_ref_dot"] + acc * DT, -PHI_RATE_MAX, PHI_RATE_MAX)
    S["phi_ref"] += S["phi_ref_dot"] * DT
    # keep the reference within reach of the actual lean (after a shove the bike is first
    # caught, then led back at the filter's pace instead of being thrown back)
    if S["phi_ref"] > lean + E_MAX:
        S["phi_ref"] = lean + E_MAX
        S["phi_ref_dot"] = 0.0
    elif S["phi_ref"] < lean - E_MAX:
        S["phi_ref"] = lean - E_MAX
        S["phi_ref_dot"] = 0.0
    phi_ref = S["phi_ref"]
    # the reference rate used by the PD is smoothed, so that the clamp above cannot kick the steer
    S["prd_f"] += 0.35 * (S["phi_ref_dot"] - S["prd_f"])
    phi_ref_dot = S["prd_f"]

    # ---------------- balance: PD on lean error -> steer ----------------
    sc = (3.0 / clip(v, 1.5, 6.0)) ** 2
    kd = KD0 + KD_LOAD * load
    kffd = KFFD * max(0.3, 1.0 - 0.45 * load)
    delta_ff = W_EFF * G_ACC * math.tan(phi_ref) / (v * v) - kffd * sc * phi_ref_dot
    delta_cmd = delta_ff + KP0 * sc * (lean - phi_ref) + kd * sc * (lean_rate - phi_ref_dot)
    delta_cmd = clip(delta_cmd, -DELTA_MAX, DELTA_MAX)

    # ---------------- steering: smooth increments through the arms ----------------
    n_held = int(bool(grips["left"])) + int(bool(grips["right"]))
    arms_hold = S["arm"]["left"]["mode"] == "hold" and S["arm"]["right"]["mode"] == "hold"
    tf = clip(state["torso_tilt_forward"] - TILT_F0, -0.15, 0.15)
    tr = clip(state["torso_tilt_right"] - lean, -0.06, 0.06)
    sl_max = max(abs(arm_nominal("left", "shoulder_pitch", steer, tf, tr)[1]),
                 abs(arm_nominal("right", "shoulder_pitch", steer, tf, tr)[1]), 0.5)
    if n_held == 2 and arms_hold and S["soft"] == 0:
        dq, du_max = DQ_MAX, DU_MAX
        if lean * lean_rate > 0.0:
            dq += DQ_BOOST * clip((abs(lean) - 0.30) / 0.08, 0.0, 1.0)
    else:
        dq, du_max = DQ_MAX_ONE, DU_MAX_ONE
    u_max = dq / sl_max
    if S["soft"] > 0:
        S["soft"] -= 1
    u_des = clip(KS * (delta_cmd - steer), -u_max, u_max)
    u = S["u"] + clip(u_des - S["u"], -du_max, du_max)
    u = clip(u, -u_max, u_max)
    if n_held == 0:
        u = 0.0
    S["u"] = u

    if TEST_RELEASE and not S["tested"] and gp >= 3 and x > 31.5:
        S["tested"] = True
        S["arm"]["left"]["mode"] = "away"
        S["arm"]["left"]["timer"] = 0

    targets = {}
    for side in ("left", "right"):
        A = S["arm"][side]
        held = bool(grips[side])
        if A["mode"] == "hold" and not held:
            A["mode"] = "away"
            A["timer"] = 0
        elif A["mode"] == "return" and held:
            A["mode"] = "hold"
            A["scale"] = 1.0
            S["soft"] = 1
        # steer angle at which this arm's shoulder pitch would sit on the nominal path
        c1, c2, c3, kf, kr = PATH[side]["shoulder_pitch"]
        spn = f"{side}_shoulder_pitch_joint"
        o = joints[spn][0] - q0[spn] - kf * tf - kr * tr - A["dev"]["shoulder_pitch"]
        d_a = clip(steer, -0.55, 0.55)
        for _ in range(3):
            d_a -= (c1 * d_a + c2 * d_a * d_a + c3 * d_a ** 3 - o) / (c1 + 2.0 * c2 * d_a + 3.0 * c3 * d_a * d_a)
        d_a = clip(d_a, steer - 0.12, steer + 0.12)
        for j in ARM:
            name = f"{side}_{j}_joint"
            q = joints[name][0]
            off, sl = arm_nominal(side, j, steer, tf, tr)
            nom = q0[name] + off
            if A["mode"] == "hold":
                if j == "shoulder_pitch":
                    # relative to the actual pose: steer increment + weak pull to nominal
                    targets[name] = q + sl * u + EPS * (nom - q)
                else:
                    # follow this arm's own shoulder along the nominal path
                    cons = q0[name] + arm_nominal(side, j, d_a + GAMMA * u, tf, tr)[0] + A["dev"][j]
                    targets[name] = q + KAPPA * (cons - q)
                A["dev"][j] += 0.05 * (q - nom - A["dev"][j])
            elif A["mode"] == "away":
                targets[name] = nom + A["dev"][j] + AWAY[j] * A["scale"]
            else:  # return: bring the hand back to where its grip should be
                frac = max(0.0, 1.0 - (A["timer"] + 1) / 2.0)
                targets[name] = nom + A["dev"][j] + AWAY[j] * A["scale"] * frac
        if A["mode"] == "away":
            A["timer"] += 1
            if A["timer"] >= 2:
                A["mode"] = "return"
                A["timer"] = 0
        elif A["mode"] == "return":
            A["timer"] += 1
            if A["timer"] > RETURN_WAIT:
                A["mode"] = "away"
                A["timer"] = 0
                A["scale"] = min(A["scale"] * 1.25, 1.6)

    print(json.dumps({
        "k": k, "t": round(t, 3), "mode": mode, "psi": round(psi, 5), "x": round(x, 4), "y": round(y, 4),
        "d": round(d_lat, 4), "dd": round(d_dot, 4), "th": round(th, 4), "kappa": round(kappa, 5),
        "fb": round(phi_fb, 4), "push": round(push, 3),
        "phi_ref": round(phi_ref, 5), "prd": round(phi_ref_dot, 4), "delta_cmd": round(delta_cmd, 5),
        "u": round(u, 5), "L": S["arm"]["left"]["mode"], "R": S["arm"]["right"]["mode"],
    }))
    # posture at the waist (slow integral corrections)
    S["wp_i"] = clip(S["wp_i"] + K_WAIST_PITCH * (q0["waist_pitch_joint"] - joints["waist_pitch_joint"][0]) * DT,
                     0.0, WAIST_PITCH_MAX)
    S["wr_i"] = clip(S["wr_i"] - K_WAIST_ROLL * (state["torso_tilt_right"] - lean) * DT,
                     -WAIST_ROLL_MAX, WAIST_ROLL_MAX)
    targets["waist_pitch_joint"] = q0["waist_pitch_joint"] + S["wp_i"]
    targets["waist_roll_joint"] = q0["waist_roll_joint"] + S["wr_i"]

    # throttle: hold the cruise speed; add speed while hanging deep in a lean at near-full lock
    deep = lean * steer > 0.0 and abs(steer) > 0.38 and abs(lean) > 0.26
    thr_des = V_CRUISE + (V_BOOST if deep else 0.0)
    S["thr"] += clip(thr_des - S["thr"], -0.03, 0.03)   # gently: hard acceleration rocks the rider back
    S["k"] = k + 1
    return {"targets": targets, "throttle": S["thr"]}
