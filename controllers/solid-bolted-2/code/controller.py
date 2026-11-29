"""Bike-riding controller for the G1.

Balance: steer into the lean  (steer = steer_ff + Kphi*(lean - lean_ref) + Kd*lean_rate).
Steering actuator: arm synergy (left hand forward / right hand back = steer right),
    feedforward plus an integral correction on the measured steer angle.
Navigation: position/heading estimated from the bearing & distance to the (known) next gate
    (plus the gyro near a gate); a smooth reference path through the gate centres is tracked
    with previewed curvature feedforward plus heading/lateral-error feedback, turned into a
    lean reference (with a slow yaw-rate integral to absorb calibration errors).
Frame: x ahead, y left, heading psi CCW (+ = left). Bearing/lean/steer are + = right.
"""
import math

DT = 0.05
G = 9.81

GATES = [(10.0, 2.5), (20.0, -2.5), (30.0, 2.5), (40.0, 0.0)]  # last = finish

# arm synergy, + = steer right (left hand forward, right hand back)
SYN = {
    "left_shoulder_pitch_joint": -1.0,
    "left_elbow_joint": +0.7,
    "right_shoulder_pitch_joint": +1.0,
    "right_elbow_joint": -0.7,
}
G_STEER = 0.77      # steer rad per unit synergy (measured, attempt 1)
K_I = 4.0           # integral correction on steer error (1/s)
K_PHI = 3.5
K_DPHI = 0.45
A_DPHI = 0.5        # low-pass on lean rate for the D term (steer feeds through to lean rate)
WHEELBASE = 0.91    # effective, from yaw rate vs steer
V_SET = 3.0
R_MAX = 1.0         # rad/s yaw-rate command limit
STEER_MAX = 0.5
K_LEAN = 0.81       # bike lean per point-mass lean in a steady turn (measured)
K_RI = 0.1          # yaw-rate error integral -> lean reference (rad per rad/s per s)
T_PREVIEW = 0.35    # s, yaw-rate response delay (measured)
K_PSI = 1.5         # 1/s, heading-error gain
K_Y = 0.32          # 1/(m s), lateral-error gain

# Gain sets. PRIMARY is the tuned set (K_PHI .. K_Y above). If a sustained steering
# oscillation is detected (conditions far from those practised, e.g. a heavy load),
# the controller blends over to GENTLE, an earlier, softer set that also rode the course.
PRIMARY = {"K_PHI": K_PHI, "K_DPHI": K_DPHI, "T_PREVIEW": T_PREVIEW, "K_PSI": K_PSI, "K_Y": K_Y}
GENTLE = {"K_PHI": 2.5, "K_DPHI": 0.35, "T_PREVIEW": 0.45, "K_PSI": 1.0, "K_Y": 0.2}
OSC_TAU_HP = 0.4    # s, high-pass on the steer angle
OSC_THR = 0.12      # rad, a swing counts when the high-passed steer passes +-OSC_THR
OSC_WINDOW = 3.0    # s
OSC_SWINGS = 6      # alternating swings within the window that mean "oscillating"
BLEND_TIME = 1.0    # s, PRIMARY -> GENTLE

_base = None
_s = {}


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


AMP = 2.6          # path swing at the gates (gates at +-2.5; the bike cuts slightly inside)
_W = math.pi / 10.0
# quintic p(u) = a3 u^3 + a4 u^4 + a5 u^5 with p(0)=p'(0)=p''(0)=0, p(1)=1, p'(1)=0,
# p''(1) = -pi^2 (so its curvature at the gate matches the sinusoid)
_A3, _A4, _A5 = 5.0651978, -5.1303956, 1.0651978


def _p(u):
    """quintic and its first two derivatives"""
    return (u ** 3 * (_A3 + u * (_A4 + u * _A5)),
            u * u * (3.0 * _A3 + u * (4.0 * _A4 + u * 5.0 * _A5)),
            u * (6.0 * _A3 + u * (12.0 * _A4 + u * 20.0 * _A5)))


def path(x):
    """Reference path y(x) through the gate centres: returns y, dy/dx, d2y/dx2.
    Sinusoid through the gates, quintic lead-in/lead-out; curvature continuous everywhere."""
    if x <= 0.0 or x >= 40.0:
        return 0.0, 0.0, 0.0
    if x <= 10.0:
        p, p1, p2 = _p(x / 10.0)
        return AMP * p, AMP * p1 / 10.0, AMP * p2 / 100.0
    if x <= 30.0:
        c, s = math.cos(_W * x), math.sin(_W * x)
        return -AMP * c, AMP * _W * s, AMP * _W * _W * c
    p, p1, p2 = _p((40.0 - x) / 10.0)
    return AMP * p, -AMP * p1 / 10.0, AMP * p2 / 100.0


def y_ref(x):
    return path(x)[0]


def curvature(x):
    _, d1, d2 = path(x)
    return d2 / (1.0 + d1 * d1) ** 1.5


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _estimate(inp):
    """Heading psi and position P from bearing/distance to the known next waypoint.

    thG = world direction from the bike to the waypoint; psi = thG + bearing.
    Far from the waypoint thG is integrated from d(thG)/dt = -v sin(bearing)/d (trapezoid);
    close to it (where that blows up) from the gyro: d(thG) = d(psi) - d(bearing)."""
    k = max(0, min(inp["gates_passed"], len(GATES) - 1))
    gx, gy = GATES[k]
    d = inp["distance"]
    b = inp["bearing"]
    v = inp["speed"]
    wg = inp["yaw_rate"]
    if "thG" not in _s or not math.isfinite(_s["thG"]):
        if _finite(_s.get("px", float("nan")), _s.get("py", float("nan"))):
            _s["thG"] = math.atan2(gy - _s["py"], gx - _s["px"])   # re-init from last fix
        else:
            _s["thG"] = -b          # psi = 0 at the start
    elif k != _s["k"]:
        # new waypoint: direction to it from the predicted position
        px, py, psi = _s["px"], _s["py"], _s["psi"]
        px += v * DT * math.cos(psi)
        py += v * DT * math.sin(psi)
        _s["thG"] = math.atan2(gy - py, gx - px)
    else:
        i_bear = -v * DT * 0.5 * (math.sin(b) / max(d, 0.2) + math.sin(_s["b"]) / max(_s["d"], 0.2))
        i_gyro = 0.5 * (wg + _s["wg"]) * DT - _wrap(b - _s["b"])
        w = _clip((min(d, _s["d"]) - 1.0) / 2.0, 0.0, 1.0)
        _s["thG"] += w * i_bear + (1.0 - w) * i_gyro
    th = _s["thG"]
    _s["k"] = k
    _s["b"] = b
    _s["d"] = d
    _s["wg"] = wg
    _s["px"] = gx - d * math.cos(th)
    _s["py"] = gy - d * math.sin(th)
    _s["psi"] = th + b
    return _s["px"], _s["py"], _s["psi"]


def _finite(*xs):
    return all(math.isfinite(x) for x in xs)


_last_good = {}


def _sane(name, value, default=0.0):
    """Return value if it is a finite number, else the last good one (keeps filters healthy)."""
    try:
        x = float(value)
        if math.isfinite(x):
            _last_good[name] = x
            return x
    except (TypeError, ValueError):
        pass
    return _last_good.get(name, default)


def _inputs(state):
    """The scalar inputs the controller uses, sanitised."""
    spin = state.get("torso_spin") or [0.0, 0.0, 0.0]
    try:
        wy_rate = state["joints"]["waist_yaw_joint"][1]
    except (KeyError, IndexError, TypeError):
        wy_rate = None
    return {
        "time": _sane("time", state.get("time")),
        "speed": _sane("speed", state.get("speed"), V_SET),
        "lean": _sane("lean", state.get("lean")),
        "lean_rate": _sane("lean_rate", state.get("lean_rate")),
        "steer": _sane("steer", state.get("steer")),
        "bearing": _sane("bearing", state.get("waypoint_bearing")),
        "distance": _sane("distance", state.get("waypoint_distance"), 10.0),
        "gates_passed": int(_sane("gates_passed", state.get("gates_passed"))),
        "yaw_rate": _sane("yaw_rate", spin[2] if len(spin) > 2 else None)
                    - _sane("waist_yaw_rate", wy_rate),       # CCW +
    }


def _oscillation_watch(t, st):
    """Count alternating large swings of the (high-passed) steer angle; latch the time
    at which a sustained oscillation is first seen."""
    a = DT / (OSC_TAU_HP + DT)
    lp = _s.get("osc_lp", st)
    lp += a * (st - lp)
    _s["osc_lp"] = lp
    hp = st - lp
    sign = _s.get("osc_sign", 0)
    hist = _s.setdefault("osc_hist", [])
    if hp > OSC_THR and sign <= 0:
        _s["osc_sign"] = 1
        hist.append(t)
    elif hp < -OSC_THR and sign >= 0:
        _s["osc_sign"] = -1
        hist.append(t)
    while hist and t - hist[0] > OSC_WINDOW:
        hist.pop(0)
    if len(hist) >= OSC_SWINGS and "osc_t" not in _s:
        _s["osc_t"] = t
        print(f"OSCILLATION detected at t={t:.2f}: switching to gentle gains")


def _gains(t):
    """Current gain set: PRIMARY, or blending to GENTLE after an oscillation."""
    if "osc_t" not in _s:
        return PRIMARY
    w = _clip((t - _s["osc_t"]) / BLEND_TIME, 0.0, 1.0)
    return {k: PRIMARY[k] + w * (GENTLE[k] - PRIMARY[k]) for k in PRIMARY}


def _navigate(inp, v, gn):
    """Desired yaw rate (+ = right) from path following; also returns diagnostics."""
    px, py, psi = _estimate(inp)
    if not _finite(px, py, psi):
        _s.pop("thG", None)
        raise ValueError("estimate not finite")
    yr, d1, _ = path(px)
    th_ref = math.atan(d1)
    e_lat = (py - yr) * math.cos(th_ref)                 # + = left of path
    psi_e = _wrap(psi - th_ref)
    x_prev = px + v * gn["T_PREVIEW"] * math.cos(th_ref)
    w_ref = v * curvature(x_prev) - gn["K_PSI"] * psi_e - gn["K_Y"] * _clip(e_lat, -2.0, 2.0)
    return _clip(-w_ref, -R_MAX, R_MAX), (px, py, psi, e_lat, psi_e)


def _control(state):
    global _base
    if _base is None:
        _base = dict(state["targets"])
        _s["u_int"] = 0.0
        _s["r_ref"] = 0.0
        _s["phi_i"] = 0.0
    inp = _inputs(state)
    t = inp["time"]
    v = max(inp["speed"], 0.5)
    # 2-sample averages null the every-step (10 Hz) frame/torso mode the steering excites
    lean, rate, st = inp["lean"], inp["lean_rate"], inp["steer"]
    p_lean, p_rate, p_st = _s.get("prev", (lean, rate, st))
    _s["prev"] = (lean, rate, st)
    phi = 0.5 * (lean + p_lean)
    _s["dphi_f"] = _s.get("dphi_f", 0.0) + A_DPHI * (0.5 * (rate + p_rate) - _s.get("dphi_f", 0.0))
    dphi = _s["dphi_f"]
    steer = 0.5 * (st + p_st)
    _oscillation_watch(t, st)
    gn = _gains(t)

    try:
        r_des, diag = _navigate(inp, v, gn)
    except Exception as e:  # navigation trouble: ride straight, keep balancing
        print("NAV ERR", repr(e))
        r_des, diag = 0.0, (0.0, 0.0, 0.0, 0.0, 0.0)
    # smooth the yaw-rate command (rate limit)
    r_ref = _s["r_ref"] + _clip(r_des - _s["r_ref"], -3.0 * DT, 3.0 * DT)
    # balance has priority when the lean is large
    if abs(phi) > 0.35:
        r_ref *= max(0.0, 1.0 - (abs(phi) - 0.35) / 0.15)
    _s["r_ref"] = r_ref

    # measured yaw rate (+ = right): torso yaw rate minus waist-yaw joint speed
    r_meas = -inp["yaw_rate"]
    _s["phi_i"] = _clip(_s["phi_i"] + K_RI * (r_ref - r_meas) * DT, -0.15, 0.15)
    phi_ref = K_LEAN * math.atan(v * r_ref / G) + _s["phi_i"]
    d_ff = WHEELBASE * r_ref / v
    d_cmd = d_ff + gn["K_PHI"] * (phi - phi_ref) + gn["K_DPHI"] * dphi
    d_cmd = _clip(d_cmd, -STEER_MAX, STEER_MAX)

    _s["u_int"] = _clip(_s["u_int"] + K_I * (d_cmd - steer) * DT, -0.4, 0.4)
    u = _clip(d_cmd / G_STEER + _s["u_int"], -0.8, 0.8)
    if not _finite(u):
        for key in ("prev", "dphi_f"):
            _s.pop(key, None)
        _s["u_int"], _s["r_ref"], _s["phi_i"] = 0.0, 0.0, 0.0
        raise ValueError("steering command not finite")

    targets = {j: _base[j] + c * u for j, c in SYN.items()}
    px, py, psi, e_lat, psi_e = diag
    print(f"t={t:.2f} px={px:.2f} py={py:+.2f} psi={psi:+.3f} ey={e_lat:+.3f} "
          f"epsi={psi_e:+.3f} rref={r_ref:+.3f} "
          f"phi={phi:+.3f} dphi={dphi:+.3f} steer={steer:+.3f} dcmd={d_cmd:+.3f} "
          f"u={u:+.3f} ui={_s['u_int']:+.3f} rm={r_meas:+.3f} phii={_s['phi_i']:+.3f}")
    return {"targets": targets, "throttle": V_SET}


def _fallback(state):
    """Plain steer-into-the-lean, used only if the main controller fails."""
    lean = _sane("lean", state.get("lean"))
    rate = _sane("lean_rate", state.get("lean_rate"))
    d_cmd = _clip(K_PHI * lean + 0.3 * rate, -STEER_MAX, STEER_MAX)
    u = _clip(d_cmd / G_STEER, -0.8, 0.8)
    if _base is None or not _finite(u):
        return {"throttle": V_SET}
    return {"targets": {j: _base[j] + c * u for j, c in SYN.items()}, "throttle": V_SET}


def control(state):
    try:
        return _control(state)
    except Exception as e:  # never let an error kill the ride
        print("ERR", repr(e))
        try:
            return _fallback(state)
        except Exception:
            return {}
