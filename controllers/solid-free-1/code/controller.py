"""Bicycle-riding controller for the G1.

Conventions used inside this file
---------------------------------
* state: lean, steer, bearing are positive to the RIGHT (as given).
* world frame for the course: x ahead, y to the LEFT, heading psi CCW (left) positive,
  curvature kappa positive = turning left.

Structure
---------
1. pose estimate (x, y, psi) from distance/bearing to the next gate (+ dead reckoning)
2. path following on a smooth slalom through the gates -> desired curvature
3. lean reference for that curvature, balance law (steer into the lean) -> desired steer
4. steer command -> arm joint targets from a table of how the arms sit on the bar at each
   steer angle (fitted from earlier rides), rate limited so the grips are not yanked
"""
import json
import math
import os
import time

DT = 0.05
GRAV = 9.81

# gate centres (x ahead, y left); the last one is the finish
GATES = [(10.0, 2.5), (20.0, -2.5), (30.0, 2.5), (40.0, 0.0)]

P = dict(
    v_target=3.5,
    accel=0.4,             # m/s^2 throttle ramp at the start
    # balance law, in real steer angle:  delta = d_ff + Kp*(phi - phi_ref) + Kd*phid  (at 3 m/s)
    Kp=3.0,
    Kd=0.45,
    Kd2=0.3,               # extra lean-rate damping beyond |phid| > phid_knee
    phid_knee=0.5,
    wheelbase=0.91,        # effective: yaw rate = v*tan(steer)/(wb*cos(lean))
    max_steer=0.36,
    max_lean_ref=0.37,
    lean_scale=1.0,        # 0.9 was tried (attempt 15): worse tracking
    lean_leash=0.2,        # |phi_ref - phi| limit: balance first, path second
    lean_ref_rate=0.6,     # rad/s limit on phi_ref changes
    # path following
    k_y=0.18,              # 1/m: heading correction atan(k_y * lateral error)
    k_h=1.25,              # rad/s: heading-error -> yaw-rate gain
    ki=0.004,
    max_eh=0.5,
    preview=0.4,
    max_kappa=0.26,
    # re-grip search for a free hand
    search_amp=0.035,
    search_period=0.6,
    max_dsteer=0.05,       # max steer-command change per 50 ms step (grip safety)
    alat_max=5.0,          # m/s^2: steer limit so v^2 tan(steer)/wb stays below this
    unwind_from=0.26,      # above this |steer|, moves back toward centre are slowed ...
    unwind_step=0.025,     # ... to this per step (grip losses happened on fast reversals at the limit)
    h_axle=0.30,           # height of the tracked point (lateral shift with lean)
)

S = {}

# ---------------------------------------------------------------- arm table
_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "armtable.json")) as f:
    _AT = json.load(f)
_GRID = _AT.pop("grid")
_G0, _GSTEP, _GN = _GRID[0], _GRID[1] - _GRID[0], len(_GRID)
# joints driven by the steer command (the rest of each arm holds its riding pose)
_LIN = ("shoulder_pitch", "elbow")       # extrapolated linearly beyond the table


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def arm_side(side, d):
    """joint targets for one arm holding the bar at steer d."""
    out = {}
    u = (d - _G0) / _GSTEP
    for name, tab in _AT.items():
        if not name.startswith(side):
            continue
        if u <= 0 or u >= _GN - 1:
            i = 0 if u <= 0 else _GN - 1
            v = tab[i]
            if any(k in name for k in _LIN):
                j = 1 if i == 0 else _GN - 2
                slope = (tab[i] - tab[j]) / ((i - j) * _GSTEP)
                v += slope * (d - _GRID[i])
        else:
            i = int(u)
            f = u - i
            v = tab[i] * (1 - f) + tab[i + 1] * f
        out[name] = v
    return out


# ---------------------------------------------------------------- reference path
# Through the gate centres, heading straight along x at each gate.
#  * gate 1 -> gate 2 -> gate 3: S-curves made of circular arcs (|kappa| = KA) joined by a
#    linear-curvature transition of length LT at the half-way point (lower peak curvature
#    than a cosine, so less steer and less lean are needed).
#  * start -> gate 1 and gate 3 -> finish: quintic y(x) with y''(gate) = -KA so the
#    curvature is continuous at the gates.
AMP = 2.5
LT = 5.0


def _half_s(ka, a, lt, n=400):
    """end point of: arc (kappa=-ka, length a) + transition (-ka -> 0 over lt/2)."""
    th = -ka * a
    x, y = math.sin(ka * a) / ka, -(1 - math.cos(ka * a)) / ka
    L = lt / 2
    ds = L / n
    for i in range(n):
        sm = (i + 0.5) * ds
        thm = th - ka * sm + ka * sm * sm / (2 * L)
        x += math.cos(thm) * ds
        y += math.sin(thm) * ds
    return x, y


def _solve_arc(lt, dx=5.0, dy=-AMP):
    ka, a = 0.17, 3.5
    for _ in range(60):
        x, y = _half_s(ka, a, lt)
        fx, fy = x - dx, y - dy
        if abs(fx) < 1e-10 and abs(fy) < 1e-10:
            break
        h = 1e-6
        x1, y1 = _half_s(ka + h, a, lt)
        x2, y2 = _half_s(ka, a + h, lt)
        j11, j12, j21, j22 = (x1 - x) / h, (x2 - x) / h, (y1 - y) / h, (y2 - y) / h
        det = j11 * j22 - j12 * j21
        ka -= (j22 * fx - j12 * fy) / det
        a -= (-j21 * fx + j11 * fy) / det
    return ka, a


KA, ARC_A = _solve_arc(LT)


def _build_middle(ds=0.01, dxg=0.05):
    """gate 1 (10, AMP) -> gate 2 (20, -AMP): tabulate y, slope, kappa on an x grid."""
    stot = 2 * ARC_A + LT
    n = int(round(stot / ds))
    ds = stot / n
    xs, ys, ths, ks = [10.0], [AMP], [0.0], [-KA]
    x, y, th = 10.0, AMP, 0.0

    def kap(s):
        if s < ARC_A:
            return -KA
        if s < ARC_A + LT:
            return -KA + 2 * KA * (s - ARC_A) / LT
        return KA

    for i in range(n):
        s0 = i * ds
        k0, k1 = kap(s0), kap(s0 + ds)
        thm = th + 0.5 * ds * (0.75 * k0 + 0.25 * k1)
        x += math.cos(thm) * ds
        y += math.sin(thm) * ds
        th += 0.5 * ds * (k0 + k1)
        xs.append(x)
        ys.append(y)
        ths.append(th)
        ks.append(k1)
    # resample on a uniform x grid
    gy, gs, gk = [], [], []
    m = int(round(10.0 / dxg))
    j = 0
    for i in range(m + 1):
        xq = 10.0 + i * dxg
        while j < len(xs) - 2 and xs[j + 1] < xq:
            j += 1
        f = _clip((xq - xs[j]) / (xs[j + 1] - xs[j]), 0.0, 1.0)
        gy.append(ys[j] + f * (ys[j + 1] - ys[j]))
        gs.append(math.tan(ths[j] + f * (ths[j + 1] - ths[j])))
        gk.append(ks[j] + f * (ks[j + 1] - ks[j]))
    return dxg, gy, gs, gk, (x, y, th)


MID_DX, MID_Y, MID_S, MID_K, MID_END = _build_middle()


def _quintic_coeffs(A, kend):
    # y(u) = a3 u^3 + a4 u^4 + a5 u^5 on u in [0,1] (x = 10u):
    # y(0)=y'(0)=y''(0)=0, y(1)=A, y'(1)=0, y''(x=10) = kend
    c = kend * 100.0
    a5 = (c + 12.0 * A) / 2.0
    a4 = -3.0 * A - 2.0 * a5
    a3 = 4.0 * A + a5
    return a3, a4, a5


QC = _quintic_coeffs(AMP, -KA)


def _first(x):
    a3, a4, a5 = QC
    u = x / 10.0
    y = a3 * u ** 3 + a4 * u ** 4 + a5 * u ** 5
    dy = (3 * a3 * u ** 2 + 4 * a4 * u ** 3 + 5 * a5 * u ** 4) / 10.0
    ddy = (6 * a3 * u + 12 * a4 * u ** 2 + 20 * a5 * u ** 3) / 100.0
    return y, dy, ddy / (1.0 + dy * dy) ** 1.5


def _middle(x):
    """x in [10, 20]"""
    u = (x - 10.0) / MID_DX
    i = int(u)
    if i >= len(MID_Y) - 1:
        i = len(MID_Y) - 2
    f = u - i
    return (MID_Y[i] + f * (MID_Y[i + 1] - MID_Y[i]),
            MID_S[i] + f * (MID_S[i + 1] - MID_S[i]),
            MID_K[i] + f * (MID_K[i + 1] - MID_K[i]))


def path_ref(x):
    """reference lateral position y(x), slope y'(x), curvature kappa(x)."""
    if x <= 0.0:
        return 0.0, 0.0, 0.0
    if x < 10.0:
        return _first(x)
    if x < 20.0:
        return _middle(x)
    if x < 30.0:
        y, s, k = _middle(x - 10.0)
        return -y, -s, -k
    if x < 40.0:
        y, s, k = _first(40.0 - x)
        return y, -s, k
    return 0.0, 0.0, 0.0


# ---------------------------------------------------------------- pose estimate
def estimate(state):
    v = state["speed"]
    phi = state["lean"]
    k = min(state["gates_passed"], 3)
    gx, gy = GATES[k]
    d = state["waypoint_distance"]
    b = state["waypoint_bearing"]
    rx, ry = d * math.cos(b), -d * math.sin(b)
    e = S["est"]
    dphi = phi - e["phi"]
    psi0 = e["psi"]
    # dead-reckoned position of the tracked point (it shifts right as the bike leans right)
    xdr = e["x"] + v * DT * math.cos(psi0) + P["h_axle"] * dphi * math.sin(psi0)
    ydr = e["y"] + v * DT * math.sin(psi0) - P["h_axle"] * dphi * math.cos(psi0)
    src = "kin"
    if e["k"] is not None and e["k"] != k:
        # new landmark: heading from the dead-reckoned position and the new bearing
        psi_new = psi0 + _wrap(math.atan2(gy - ydr, gx - xdr) + b - psi0)
        omega = -v * math.tan(state["steer"]) / (P["wheelbase"] * math.cos(phi))
        psi_kin = psi0 + omega * DT
        if abs(psi_new - psi_kin) < 0.3:
            psi = psi_new
            src = "reset"
        else:
            psi = psi_kin
            src = "noreset"
    else:
        omega = None
        if e["rx"] is not None:
            rxm = 0.5 * (rx + e["rx"])
            if rxm > 3.0:
                omega = -((ry - e["ry"]) - P["h_axle"] * dphi) / DT / rxm
                src = "meas"
        if omega is None:
            omega = -v * math.tan(state["steer"]) / (P["wheelbase"] * math.cos(phi))
        psi = psi0 + omega * DT
    if d > 2.0:
        th = psi - b
        x, y = gx - d * math.cos(th), gy - d * math.sin(th)
    else:
        x, y = xdr, ydr
    e.update(x=x, y=y, psi=psi, k=k, rx=rx, ry=ry, phi=phi, omega=omega, src=src)
    return x, y, psi, omega


def control(state):
    try:
        return _control(state)
    except Exception as exc:                       # never leave the joints frozen
        print("ERROR in control:", repr(exc), flush=True)
        try:
            v = max(float(state.get("speed", 3.0)), 1.5)
            sc = 3.0 / min(v, 6.0)
            d = (P["Kp"] * sc * sc * float(state.get("lean", 0.0))
                 + P["Kd"] * sc * float(state.get("lean_rate", 0.0)))
            d = _clip(d, -0.3, 0.3)
            prev = S.get("dc", d)
            d = prev + _clip(d - prev, -P["max_dsteer"], P["max_dsteer"])
            S["dc"] = d
            tg = arm_side("left", d)
            tg.update(arm_side("right", d))
            return {"targets": tg, "throttle": P["v_target"]}
        except Exception as exc2:
            print("ERROR in fallback:", repr(exc2), flush=True)
            return {}


def _control(state):
    t0 = time.perf_counter()
    if not S:
        S["est"] = {"x": 0.0, "y": 0.0, "psi": 0.0, "k": None, "rx": None, "ry": None,
                    "phi": state["lean"]}
        S["dc"] = state["steer"]
        S["dh"] = {"left": state["steer"], "right": state["steer"]}
        S["eint"] = 0.0
        S["pr"] = 0.0
        S["free_t"] = {"left": 0.0, "right": 0.0}
        S["off"] = {s: {"shoulder_pitch": 0.0, "elbow": 0.0, "shoulder_roll": 0.0}
                    for s in ("left", "right")}
        print("PARAMS", P, flush=True)
    tt = state["time"]
    v = max(state["speed"], 0.5)
    phi = state["lean"]
    phid = state["lean_rate"]
    delta = state["steer"]

    x, y, psi, omega = estimate(state)

    # ---- path following -> desired curvature
    yr, dyr, _ = path_ref(x)
    psi_r = math.atan(dyr)
    e_y = (y - yr) * math.cos(psi_r)
    e_psi = _wrap(psi - psi_r)
    xa = x + v * P["preview"] * math.cos(psi)
    _, _, kff = path_ref(xa)
    if abs(e_y) < 0.5:
        S["eint"] = _clip(S["eint"] + e_y * DT, -3.0, 3.0)
    psi_d = psi_r - math.atan(P["k_y"] * (e_y + P["ki"] / P["k_y"] * S["eint"]))
    e_h = _clip(_wrap(psi_d - psi), -P["max_eh"], P["max_eh"])
    kap = kff + P["k_h"] / v * e_h
    kap = _clip(kap, -P["max_kappa"], P["max_kappa"]) * min(1.0, tt / 0.5)

    # ---- lean reference (rate limited, leashed to the actual lean) and balance law
    pr = _clip(-math.atan(P["lean_scale"] * v * v * kap / GRAV), -P["max_lean_ref"], P["max_lean_ref"])
    rl = P["lean_ref_rate"] * DT
    pr = S["pr"] + _clip(pr - S["pr"], -rl, rl)
    pr = _clip(pr, phi - P["lean_leash"], phi + P["lean_leash"])
    S["pr"] = pr
    phi_ref = pr
    kap = -math.tan(phi_ref) * GRAV / (P["lean_scale"] * v * v)   # curvature for the lean actually asked for
    vs = _clip(v, 1.5, 6.0)
    sc = 3.0 / vs
    Kp = P["Kp"] * sc * sc
    Kd = P["Kd"] * sc
    d_ff = -math.atan(P["wheelbase"] * kap * math.cos(phi_ref))
    kn = P["phid_knee"]
    phid_x = phid - _clip(phid, -kn, kn)
    d_des = d_ff + Kp * (phi - phi_ref) + Kd * phid + P["Kd2"] * sc * phid_x
    dmax = min(P["max_steer"], math.atan(P["alat_max"] * P["wheelbase"] / (v * v)))
    d_des = _clip(d_des, -dmax, dmax)

    # ---- steer command with slew limit, per-hand targets
    mx = P["max_dsteer"]
    step = _clip(d_des - S["dc"], -mx, mx)
    if abs(S["dc"]) > P["unwind_from"] and step * S["dc"] < 0:
        step = _clip(step, -P["unwind_step"], P["unwind_step"])
    dc = S["dc"] + step
    S["dc"] = dc
    grips = state["grips"]
    d_bar = _clip(delta + _clip(state["steer_rate"], -2.0, 2.0) * DT, -0.45, 0.45)  # where the grips will be
    targets = {}
    for side in ("left", "right"):
        off = S["off"][side]
        if grips[side]:
            dh = S["dh"][side] + _clip(dc - S["dh"][side], -mx, mx)
            S["free_t"][side] = 0.0
            for k in off:                   # fade any search offset out after re-gripping
                off[k] *= 0.7
        else:
            dh = d_bar
            S["free_t"][side] += DT
            r = _clip((S["free_t"][side] - 0.15) / 0.3, 0.0, 1.0)
            ph = 2 * math.pi * tt / P["search_period"]
            a = P["search_amp"] * r
            off["shoulder_pitch"] = a * math.sin(ph)
            off["elbow"] = a * math.cos(ph)
            off["shoulder_roll"] = 0.6 * a * math.sin(0.5 * ph)
        S["dh"][side] = dh
        tg = arm_side(side, dh)
        for k, val in off.items():
            tg["%s_%s_joint" % (side, k)] += val
        targets.update(tg)

    # gentle speed-up from the 3 m/s start (little motor torque -> no wheel spin on low grip)
    thr = min(P["v_target"], 3.0 + P["accel"] * tt)
    out = {"targets": targets, "throttle": thr}
    ms = (time.perf_counter() - t0) * 1000
    print("LOG t=%.2f x=%.3f y=%.3f psi=%.4f om=%.4f src=%s ey=%.3f epsi=%.3f kff=%.3f kap=%.3f "
          "phi_ref=%.4f d_des=%.4f dc=%.4f dl=%.4f dr=%.4f g=%d%d ms=%.2f" % (
              tt, x, y, psi, omega, S["est"]["src"], e_y, e_psi, kff, kap, phi_ref, d_des, dc,
              S["dh"]["left"], S["dh"]["right"], grips["left"], grips["right"], ms),
          flush=True)
    return out
