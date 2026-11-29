"""Bike-riding controller for the G1.

Layers:
 1. Pose estimate: bike heading integrated from the bearing to the next gate
    (d heading = d bearing - v*sin(bearing)/dist*dt; torso yaw rate near a gate);
    position from the gate's known position plus the measured distance and bearing.
    The torso heading minus waist yaw minus bike heading = how far the rider's pelvis
    has turned on the saddle; the waist yaw turns the torso back square to the bike.
 2. Path following: a smooth (C2) slalom reference through the gates;
    desired lean = curvature feedforward + lateral/heading error feedback.
 3. Balance: steer into the lean,
    delta = kss*phi_turn + k1*(phi - phi_des) + k2*phi_dot   (gains scheduled on speed).
 4. Steering actuator: the arms. For a wanted bar angle, the shoulder pitch/roll/yaw
    and elbow targets put each hand where its grip is (an IK table fitted offline to
    ride logs, see fit_arm_ik.py: the grips turn about the steering axis). Steer
    commands are rate limited so the hands never yank the bar hard enough to lose
    the grip (faster only when the lean is running away).
 5. Re-grab: a hand that lost its grip lifts off, comes slowly back down onto where
    its grip is now and searches around it; when it catches, it holds where it caught
    and the offset fades; steering pauses briefly and the path asks for little lean
    until both hands are firm.
 Speed: 3.3 m/s, reached with a gentle throttle ramp.
Coordinates: x ahead, y to the LEFT, heading counter-clockwise positive (as in logs).
Lean, steer, bearing: positive to the right (as in state).
"""
import math
import time

G = 9.81
DT = 0.05

Q0 = {
    "left_hip_pitch_joint": -0.740, "left_hip_roll_joint": -0.007, "left_hip_yaw_joint": -0.021,
    "left_knee_joint": 1.622, "left_ankle_pitch_joint": 0.106, "left_ankle_roll_joint": -0.022,
    "right_hip_pitch_joint": -0.985, "right_hip_roll_joint": -0.001, "right_hip_yaw_joint": 0.016,
    "right_knee_joint": 1.241, "right_ankle_pitch_joint": 0.109, "right_ankle_roll_joint": 0.016,
    "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.250,
    "left_shoulder_pitch_joint": 0.092, "left_shoulder_roll_joint": 0.346, "left_shoulder_yaw_joint": 0.088,
    "left_elbow_joint": -0.206, "left_wrist_roll_joint": 1.210, "left_wrist_pitch_joint": -0.037,
    "left_wrist_yaw_joint": 0.168,
    "right_shoulder_pitch_joint": 0.092, "right_shoulder_roll_joint": -0.346, "right_shoulder_yaw_joint": -0.088,
    "right_elbow_joint": -0.206, "right_wrist_roll_joint": -1.210, "right_wrist_pitch_joint": -0.037,
    "right_wrist_yaw_joint": -0.168,
}

# Arm joint angles (quartic in bar angle, rad, highest power first) that put each
# hand on its grip. Fitted offline: G1 forward kinematics of logged rides gave the
# grip paths (rotation about the steering axis), then inverse kinematics.
IK_POLY = {
    "left_shoulder_pitch_joint": (-0.175175, +0.296200, -0.059183, -1.182328, +0.087264),
    "left_shoulder_roll_joint": (+0.282099, -0.512598, -0.153408, +0.108198, +0.346815),
    "left_shoulder_yaw_joint": (+0.183328, +0.298583, -0.496103, +0.034695, +0.091483),
    "left_elbow_joint": (+0.026861, -0.136122, +0.326800, +0.682342, -0.203684),
    "right_shoulder_pitch_joint": (-0.185957, -0.306992, -0.063655, +1.175565, +0.103218),
    "right_shoulder_roll_joint": (-0.246743, -0.518200, +0.121548, +0.105431, -0.343956),
    "right_shoulder_yaw_joint": (-0.194911, +0.284520, +0.506656, +0.048371, -0.087148),
    "right_elbow_joint": (+0.022828, +0.138333, +0.327356, -0.670323, -0.221074),
}
ARM = {s: [f"{s}_shoulder_pitch_joint", f"{s}_shoulder_roll_joint",
           f"{s}_shoulder_yaw_joint", f"{s}_elbow_joint"] for s in ("left", "right")}
STEER_GAIN = 1.0   # bar angle asked of the arms per rad of steer command
STEER_OFF = 0.0
# hand lifted ~8 cm straight up off the grip (offset added to the grip pose): coming
# back down onto it, the catch pulls down on the bar, not fore-aft, so it does not
# jerk the steering and the other hand's grip
AWAY = {"shoulder": +0.04, "elbow": -0.36}
# approach: fraction of the pull-back left at each step (~8.5 cm at 1.0): quick to
# ~5 cm, then ~0.5 cm per step so the hand meets the grip slowly
APPROACH = [0.8, 0.6, 0.54, 0.48, 0.42, 0.36, 0.30, 0.24, 0.18, 0.12, 0.06, 0.0]
# search pattern around the grip (shoulder pitch, elbow, shoulder roll offsets, rad):
# the rider may have shifted on the saddle, so cover ~+-2-3 cm in every direction,
# moving ~1-1.5 cm per step
SEEK = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.05), (0.0, 0.0, 0.10), (0.03, 0.03, 0.10),
        (0.06, 0.0, 0.05), (0.06, -0.04, 0.0), (0.03, -0.06, 0.0), (0.0, -0.06, -0.05),
        (0.0, -0.03, -0.10), (-0.03, 0.0, -0.10), (-0.06, 0.03, -0.05), (-0.06, 0.06, 0.0),
        (-0.03, 0.06, 0.05), (0.0, 0.03, 0.05), (0.0, 0.0, 0.0)]

# course: x ahead, y left
GATES = [(10.0, 2.5), (20.0, -2.5), (30.0, 2.5), (40.0, 0.0)]
AMP = 2.55         # a little wide of the gate centres: upsets tend to make the bike cut inside
# quintic entry/exit matching the cosine slalom in y, y', y''
QA3, QA4, QA5 = 4.0 + (12.0 - math.pi ** 2) / 2.0, -3.0 - (12.0 - math.pi ** 2), (12.0 - math.pi ** 2) / 2.0

# balance gains (true steer units, at V_REF)
K1 = 2.2
K2 = 0.25
WB = 0.93          # effective wheelbase for steady turns
V_REF = 3.0
THROTTLE = 3.3
THR_RATE = 0.3     # m/s per s
STEER_MAX = 0.50
DSTEP = 0.045      # max steer command change per step (rad)
DSTEP_EMERG = 0.065
DSTEP_FALL = 0.10
TEST_RELEASE_AT = None  # experiment: pull the left hand off its grip at this time (None = off)

# path loop
KY = 0.08          # rad lean per m lateral error
KPSI = 0.45        # rad lean per rad heading error (at V_REF)
PREV = (0.15, 0.6)  # curvature preview window, s
PHI_MAX = 0.35
KI_Y = 0.015       # rad lean per (m s) lateral error
PHI0 = -0.005      # bike leans this much to ride straight (rider CoM offset)

S = {"init": False}


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def poly(c, x):
    r = 0.0
    for a in c:
        r = r * x + a
    return r


def ref_path(x):
    """y_ref, dy/dx, d2y/dx2 at x (y left)."""
    A = AMP
    if x <= 0.0:
        return 0.0, 0.0, 0.0
    if x < 10.0:
        s = x / 10.0
        p = QA3 * s ** 3 + QA4 * s ** 4 + QA5 * s ** 5
        dp = 3 * QA3 * s ** 2 + 4 * QA4 * s ** 3 + 5 * QA5 * s ** 4
        ddp = 6 * QA3 * s + 12 * QA4 * s ** 2 + 20 * QA5 * s ** 3
        return A * p, A * dp / 10.0, A * ddp / 100.0
    if x <= 30.0:
        w = math.pi / 10.0
        return -A * math.cos(w * x), A * w * math.sin(w * x), A * w * w * math.cos(w * x)
    if x < 40.0:
        s = (40.0 - x) / 10.0
        p = QA3 * s ** 3 + QA4 * s ** 4 + QA5 * s ** 5
        dp = 3 * QA3 * s ** 2 + 4 * QA4 * s ** 3 + 5 * QA5 * s ** 4
        ddp = 6 * QA3 * s + 12 * QA4 * s ** 2 + 20 * QA5 * s ** 3
        return A * p, -A * dp / 10.0, A * ddp / 100.0
    return 0.0, 0.0, 0.0


def curvature(x):
    _, dy, ddy = ref_path(x)
    return ddy / (1.0 + dy * dy) ** 1.5


def arm_targets(side, d, away=0.0):
    """Arm targets that put the hand on its grip with the bar at angle d,
    pulled back off it by fraction `away`."""
    d = clip(d, -0.6, 0.6)
    q = {j: poly(IK_POLY[j], d) for j in ARM[side]}
    if away > 0.0:
        q[ARM[side][0]] += AWAY["shoulder"] * away
        q[ARM[side][3]] += AWAY["elbow"] * away
    return q


def control(state):
    t0 = time.perf_counter()
    if not S["init"]:
        S["init"] = True
        S["dcmd"] = 0.0
        S["psi"] = 0.0      # bike heading (ccw +)
        S["psiT"] = 0.0     # torso heading (integrated yaw rate)
        S["prev"] = None
        S["twist"] = 0.0
        S["wyt"] = 0.0
        S["n"] = 0
        # soft start: the arms ease from the starting pose onto the grip-pose map
        S["hand"] = {s: {"mode": "held", "c": 2, "d": state["steer"], "blend": 0.0,
                         "qg": {j: state["joints"][j][0] for j in ARM[s]}, "dg": state["steer"]}
                     for s in ("left", "right")}
        S["dcmd"] = state["steer"]
        S["iwp"] = 0.0
        S["thr"] = state.get("throttle", state["speed"])
        S["t_firm"] = -10.0
        S["iy"] = 0.0
    S["n"] += 1
    t = state["time"]
    v = max(state["speed"], 0.5)
    phi = state["lean"]
    phid = state["lean_rate"]
    delta = state["steer"]
    beta = state["waypoint_bearing"]
    dist = state["waypoint_distance"]
    gp = min(state["gates_passed"], len(GATES) - 1)
    grips = state["grips"]

    # --- pose estimate ---
    # Bike heading from the bearing to the next gate: with the gate fixed,
    # d(heading)/dt = d(bearing)/dt - v*sin(bearing)/dist (bearing is relative to
    # the bike, so this ignores how the rider sits). Close to a gate, or when the
    # next gate changes, carry it on with the torso's yaw rate instead.
    spin = state["torso_spin"][2]
    wy = state["joints"]["waist_yaw_joint"][0]
    pv = S["prev"]
    if pv is not None:
        d_torso = 0.5 * (spin + pv["spin"]) * DT
        S["psiT"] += d_torso
        if gp == pv["gp"] and dist > 1.5 and pv["dist"] > 1.5:
            rate = 0.5 * (v * math.sin(beta) / dist + pv["v"] * math.sin(pv["beta"]) / pv["dist"])
            S["psi"] += wrap(beta - pv["beta"]) - rate * DT
        else:
            S["psi"] += d_torso - (wy - pv["wy"])
    S["prev"] = {"spin": spin, "gp": gp, "dist": dist, "beta": beta, "v": v, "wy": wy}
    psi = S["psi"]
    # how far the rider's pelvis has turned on the saddle (torso heading less waist yaw,
    # relative to the bike)
    S["twist"] += 0.3 * ((S["psiT"] - wy - psi) - S["twist"])
    th = psi - beta
    Px, Py = GATES[gp]
    X = Px - dist * math.cos(th)
    Y = Py - dist * math.sin(th)

    # --- path following (y left, ccw positive) ---
    yr, dyr, _ = ref_path(X)
    psi_ref = math.atan(dyr)
    e_lat = (Y - yr) * math.cos(psi_ref)
    e_psi = math.atan2(math.sin(psi - psi_ref), math.cos(psi - psi_ref))
    ks = [curvature(X + v * (PREV[0] + (PREV[1] - PREV[0]) * i / 4.0)) for i in range(5)]
    kap = sum(ks) / len(ks)
    phi_ff = -math.atan(v * v * kap / G)
    kpsi = KPSI * v / V_REF
    phi_fb = KY * clip(e_lat, -2.0, 2.0) + clip(kpsi * e_psi, -0.15, 0.15)
    n_held = int(bool(grips["left"])) + int(bool(grips["right"]))
    firm = n_held == 2 and all(S["hand"][s]["mode"] == "held" and S["hand"][s]["blend"] >= 1.0
                               for s in ("left", "right"))
    if not firm and S["n"] > 12:
        S["t_firm"] = t
    # after losing a grip, ask the path for little lean until both hands are firm
    # again, then give it back over 1.5 s
    pmax = 0.12 + (PHI_MAX - 0.12) * clip((t - S["t_firm"]) / 1.5, 0.0, 1.0)
    phi_turn = clip(phi_ff + phi_fb + S["iy"], -pmax, pmax)
    # slow trim for small steady biases only (no wind-up after big upsets)
    if firm and t - S["t_firm"] > 1.5 and abs(e_lat) < 0.4 and abs(phi - phi_turn - PHI0) < 0.05:
        S["iy"] = clip(S["iy"] + KI_Y * e_lat * DT, -0.015, 0.015)
    # desired lean of the bike: turn lean plus the rider's small static offset
    phi_des = phi_turn + PHI0

    # --- balance ---
    sc = V_REF / v
    k1 = K1 * sc * sc
    k2 = K2 * sc
    kss = G * WB / (v * v)
    dcmd = kss * phi_turn + k1 * (phi - phi_des) + k2 * phid
    dcmd = clip(dcmd, -STEER_MAX, STEER_MAX)
    dprev = S["dcmd"]
    # faster steering allowed only when the lean is running away
    emerg = abs(phi - phi_des) > 0.08 or abs(phid) > 0.4
    # hands that caught the bar again recently (their grip is still fragile)
    fresh = [S["hand"][s] for s in ("left", "right")
             if grips[s] and S["hand"][s]["mode"] != "held"]
    fresh += [S["hand"][s] for s in ("left", "right")
              if grips[s] and S["hand"][s]["mode"] == "held" and S["hand"][s]["blend"] < 1.0
              and S["n"] > 12]
    # fast steering only with both hands firmly on the bar
    dstep = DSTEP_EMERG if (emerg and n_held == 2 and not fresh) else DSTEP
    if t < 0.5 and not emerg:
        dstep = 0.025
    if fresh and any(h["mode"] != "held" or h["c"] < 3 for h in fresh):
        dstep = 0.02   # let a hand that just caught the bar settle (0.15 s)
    lean_err = phi - phi_des
    if abs(phid) > 0.9 or (abs(lean_err) > 0.2 and phid * lean_err > 0.1):
        dstep = DSTEP_FALL   # falling: steer fast whatever it costs the grips
    dcmd = clip(dcmd, dprev - dstep, dprev + dstep)
    # no hand on the bar: follow the bar, so a hand that takes hold starts from it
    if n_held == 0:
        dcmd = delta
    S["dcmd"] = dcmd

    # --- arms (steering + re-grab) ---
    # both hands share one bar angle target
    d_cmd = STEER_GAIN * dcmd + STEER_OFF
    d_pred = delta + state["steer_rate"] * DT
    bar_fast = abs(state["steer_rate"]) > 0.6
    targets = {}
    for side in ("left", "right"):
        h = S["hand"][side]
        if (side == "left" and TEST_RELEASE_AT is not None and grips[side]
                and TEST_RELEASE_AT <= t < TEST_RELEASE_AT + 0.3):
            q = arm_targets(side, d_cmd)
            q["left_shoulder_pitch_joint"] += 0.6
            q["left_elbow_joint"] -= 0.6
            targets.update(q)
            continue
        if grips[side]:
            if h["mode"] != "held":
                # just took hold again: keep the arm where it is (no yank); the shared
                # bar target is frozen for a few steps, then moves gently
                h["mode"], h["c"] = "held", 0
                h["qg"] = {j: state["joints"][j][0] for j in ARM[side]}
                h["dg"] = d_cmd
                h["blend"] = 0.0 if S["n"] > 2 else 1.0
            q = arm_targets(side, d_cmd)
            if h["blend"] < 1.0:
                h["c"] += 1
                if h["c"] > 2:
                    # where the hand caught the grip tells where the grip really is:
                    # keep that offset and fade it slowly
                    h["blend"] = min(1.0, h["blend"] + (0.125 if S["n"] < 15 else 0.04))
                w = h["blend"]
                qb = arm_targets(side, h["dg"])
                for j in ARM[side]:
                    q[j] = w * q[j] + (1.0 - w) * (h["qg"][j] + q[j] - qb[j])
            targets.update(q)
            continue
        if h["mode"] == "held":
            h["mode"], h["c"] = "away", 0
            h["blend"] = 1.0
        c = h["c"]
        if h["mode"] == "away":          # pull back off the grip (re-arms the grab)
            targets.update(arm_targets(side, delta, min(1.0, (c + 1) / 2.0)))
            h["c"] += 1
            if h["c"] >= 3:
                h["mode"], h["c"] = "approach", 0
        elif bar_fast:                   # bar swinging: wait ~4 cm off the grip
            targets.update(arm_targets(side, d_pred, 0.5))
            if h["mode"] == "seek":
                h["mode"], h["c"] = "approach", 2
        elif h["mode"] == "approach":    # quick to ~5 cm off, then slowly onto the grip
            frac = APPROACH[min(c, len(APPROACH) - 1)]
            targets.update(arm_targets(side, d_pred, frac))
            h["c"] += 1
            if h["c"] >= len(APPROACH):
                h["mode"], h["c"] = "seek", 0
        else:                            # slow search around where the grip should be
            ds, de, dr = SEEK[c % len(SEEK)]
            q = arm_targets(side, d_pred)
            q[ARM[side][0]] += ds
            q[ARM[side][1]] += dr
            q[ARM[side][3]] += de
            targets.update(q)
            h["c"] += 1
            if h["c"] >= len(SEEK):
                h["mode"], h["c"] = "away", 0

    # hold the torso's pitch on the waist at the riding pose (a backpack sags it),
    # so the shoulders stay where the grip-pose map expects them
    wp = state["joints"]["waist_pitch_joint"][0]
    S["iwp"] = clip(S["iwp"] + 1.5 * (Q0["waist_pitch_joint"] - wp) * DT, -0.06, 0.06)
    targets["waist_pitch_joint"] = Q0["waist_pitch_joint"] + S["iwp"]
    # if the pelvis has turned on the saddle, turn the torso back square to the bike
    # so the shoulders sit where the grip-pose map expects (matters most for re-grabs)
    tw = S["twist"]
    goal = -math.copysign(max(0.0, abs(tw) - 0.02), tw)
    goal = clip(goal, -0.25, 0.25)
    S["wyt"] += clip(goal - S["wyt"], -0.015, 0.015)
    targets["waist_yaw_joint"] = S["wyt"]

    ms = (time.perf_counter() - t0) * 1000
    print(f"t={t:.2f} X={X:.2f} Y={Y:+.2f} psi={psi:+.3f} yr={yr:+.2f} elat={e_lat:+.3f} epsi={e_psi:+.3f} "
          f"phiff={phi_ff:+.3f} iy={S['iy']:+.4f} phides={phi_des:+.3f} phi={phi:+.3f} phid={phid:+.3f} "
          f"dcmd={dcmd:+.3f} d={delta:+.3f} "
          f"gp={gp} v={v:.2f} grips={int(grips['left'])}{int(grips['right'])} "
          f"hands={S['hand']['left']['mode']},{S['hand']['right']['mode']} seat={int(state['seated'])} "
          f"em={int(emerg)} thr={S['thr']:.2f} tw={S['twist']:+.3f} wyt={S['wyt']:+.3f} ms={ms:.2f}",
          flush=True)
    # gentle speed changes: a hard surge pulls the rider back against the grips
    S["thr"] += clip(THROTTLE - S["thr"], -THR_RATE * DT, THR_RATE * DT)
    return {"targets": targets, "throttle": S["thr"]}
