"""Bike-riding controller for the G1.

Structure (a cascade; no model of the bike is simulated or rolled out anywhere)
  estimator : pose (x, y, heading) from the gate distance/bearing      (estimator.py)
  path      : fixed smooth reference path through the gates             (path.py)
  guidance  : curvature = path curvature 0.3 s ahead
                          - K_E * cross-track error - K_PSI * sin(heading error)
  lean loop : lean_ref = atan(LEAN_FACTOR * v^2 * curvature / g), rate limited;
              steer_des = curvature/KAPPA_PER_STEER + K_PHI*(lean - lean_ref)
                          + K_PHID*(lean_rate - lean_ref_rate)
  steer     : the bar turns freely, so steer with the arms: left/right shoulder pitch
              = q0 -/+ C_SP*u, u = (steer_des + K_SERVO*(steer_des - steer)) / STEER_GAIN
  throttle  : constant 3 m/s.  Everything else holds the riding pose.

Constants fitted to ride logs (simple regressions, v ~ 3 m/s):
  steer ~= 0.557*u (one-step lag); curvature ~= 1.12*steer; steady-ish slalom lean ~= 0.95x the
  point-mass lean; within a step d(lean_rate) ~= -0.63*v*d(steer) (fast steer->lean-rate path,
  which is why K_PHID is kept small).

Conventions: lean, steer, bearing positive to the right.
World frame here: x forward (start heading), y to the right.
"""
import math
import json
import time

from estimator import PoseEstimator
from path import Path

DT = 0.05
G = 9.81

Q0 = {
    "left_hip_pitch_joint": -0.5644401177947787,
    "left_hip_roll_joint": -0.000653926980800121,
    "left_hip_yaw_joint": -0.016893845150269683,
    "left_knee_joint": 1.4334152768938233,
    "left_ankle_pitch_joint": 0.001171596165443472,
    "left_ankle_roll_joint": -0.01690649531320683,
    "right_hip_pitch_joint": -1.0098014014841767,
    "right_hip_roll_joint": -0.002609980069466705,
    "right_hip_yaw_joint": 0.014227876580034701,
    "right_knee_joint": 1.2242410501233771,
    "right_ankle_pitch_joint": -0.009775319279659276,
    "right_ankle_roll_joint": 0.014465269035759662,
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.25,
    "left_shoulder_pitch_joint": 0.11717303146600672,
    "left_shoulder_roll_joint": 0.3508566759884783,
    "left_shoulder_yaw_joint": 0.14279945997527085,
    "left_elbow_joint": -0.3904779153670591,
    "left_wrist_roll_joint": 1.1818606497349933,
    "left_wrist_pitch_joint": -0.022792624289803026,
    "left_wrist_yaw_joint": 0.10529631984882905,
    "right_shoulder_pitch_joint": 0.11717688246583055,
    "right_shoulder_roll_joint": -0.35090508299931267,
    "right_shoulder_yaw_joint": -0.14282075249206094,
    "right_elbow_joint": -0.3904573989333722,
    "right_wrist_roll_joint": -1.181808196088388,
    "right_wrist_pitch_joint": -0.022800149642839208,
    "right_wrist_yaw_joint": -0.10530165549517986,
}

# ---------------- parameters ----------------
V_REF = 3.0
PATH_A = 2.7         # lateral amplitude of the reference path (gate centres at 2.5). The bike cuts
                     # ~0.1 inside the path, and leans toward the inner post, so aim ~0.1 m outside.
TAU_LEAD = 0.3       # s, curvature feedforward taken this far ahead along the path
PHI_REF_RATE_MAX = 0.6  # rad/s, rate limit on the lean reference
PHI_SAFE = 0.35      # above this lean, navigation yields to balance
K_E = 0.11           # curvature per m cross-track error
K_PSI = 0.55         # curvature per rad heading error
KFB_MAX = 0.22
KAPPA_MAX = 0.32
PHI_REF_MAX = 0.30
LEAN_FACTOR = 0.95   # bike lean ref = atan(LEAN_FACTOR * v^2 * kappa / g) (slalom-corrected)
KAPPA_PER_STEER = 1.12
K_PHI = 2.3          # steer (rad) per rad lean error
K_PHID = 0.35        # steer (rad) per rad/s lean-rate error (0.5 rang at ~5 Hz after shoves)
STEER_GAIN = 0.557   # measured: steer ~= STEER_GAIN * u (u = shoulder cmd / C_SP)
C_SP = 0.8           # shoulder pitch rad per unit u
K_SERVO = 0.5        # steer-error feedback (1.0, ~deadbeat for the fitted actuator, rang and fell
                     # after a shove; steer[n+1] ~= 0.46*0.557*u[n] + 0.50*steer[n])
DMAX = 0.7
UMAX = 1.4


class Ctl:
    def __init__(self):
        self.est = PoseEstimator()
        self.path = Path(A=PATH_A)
        self.phi_ref_prev = None
        self.phi_ref_rate = 0.0
        self.n = 0


ctl = Ctl()


def clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _control(state):
    t0 = time.perf_counter()
    t = float(state["time"])
    v = float(state["speed"])
    phi = float(state["lean"])
    phid = float(state["lean_rate"])
    delta = float(state["steer"])
    gidx = int(state["gates_passed"])
    beta = float(state["waypoint_bearing"])
    dist = float(state["waypoint_distance"])
    # validate before touching any persistent state (a NaN would poison the estimator)
    for val in (t, v, phi, phid, delta, beta, dist):
        if not math.isfinite(val):
            raise ValueError("non-finite state")

    dpsi_model = KAPPA_PER_STEER * v * delta * DT   # used only at a gate switch
    px, py, psi = ctl.est.update(gidx, dist, beta, v, phi, dpsi_model)
    vv = max(v, 1.0)

    # ---- guidance ----
    e, epsi, i0 = ctl.path.errors(px, py, psi)
    k_ff = ctl.path.curvature_ahead(i0, vv * TAU_LEAD)
    k_fb = clip(-K_E * e - K_PSI * math.sin(epsi), -KFB_MAX, KFB_MAX)
    kappa = clip(k_ff + k_fb, -KAPPA_MAX, KAPPA_MAX)

    # ---- lean loop ----
    phi_ref = clip(math.atan(LEAN_FACTOR * vv * vv * kappa / G), -PHI_REF_MAX, PHI_REF_MAX)
    # balance first when the lean is large
    if abs(phi) > PHI_SAFE:
        phi_ref *= max(0.0, 1.0 - (abs(phi) - PHI_SAFE) / 0.15)
    if ctl.phi_ref_prev is None:
        ctl.phi_ref_prev = phi_ref
    step = PHI_REF_RATE_MAX * DT
    phi_ref = clip(phi_ref, ctl.phi_ref_prev - step, ctl.phi_ref_prev + step)
    r = (phi_ref - ctl.phi_ref_prev) / DT          # bounded by the rate limit
    ctl.phi_ref_prev = phi_ref
    ctl.phi_ref_rate += 0.5 * (r - ctl.phi_ref_rate)

    # Steering a step changes the lean rate at once (dlean_rate ~= -0.63*v*dsteer).  Feeding the raw
    # lean rate back keeps a little phase lead (needed: compensating it out made the ride weave), but
    # a large K_PHID makes that fast path ring after shoves, so K_PHID is kept small; the
    # steer->lean-rate coupling itself supplies most of the lean damping.
    delta_des = kappa / KAPPA_PER_STEER + K_PHI * (phi - phi_ref) + K_PHID * (phid - ctl.phi_ref_rate)
    delta_des = clip(delta_des, -DMAX, DMAX)

    if not (math.isfinite(delta_des) and math.isfinite(delta)):
        raise ValueError("non-finite steer command")  # -> plain balance fallback

    # ---- steer actuation ----
    u = clip((delta_des + K_SERVO * (delta_des - delta)) / STEER_GAIN, -UMAX, UMAX)

    targets = {
        "left_shoulder_pitch_joint": Q0["left_shoulder_pitch_joint"] - C_SP * u,
        "right_shoulder_pitch_joint": Q0["right_shoulder_pitch_joint"] + C_SP * u,
    }
    ctl.n += 1
    cms = (time.perf_counter() - t0) * 1000
    print(json.dumps({
        "t": round(t, 3), "k": round(kappa, 4), "kff": round(k_ff, 4), "pr": round(phi_ref, 4),
        "prr": round(ctl.phi_ref_rate, 4),
        "dd": round(delta_des, 4), "u": round(u, 4), "e": round(e, 3), "ep": round(epsi, 4),
        "x": round(px, 3), "y": round(py, 3), "psi": round(psi, 4),
        "ms": round(cms, 2),
    }))
    return {"targets": targets, "throttle": V_REF}


def _fallback(state):
    """Plain balance (no navigation), used only if the main controller raises."""
    phi = float(state.get("lean", 0.0))
    phid = float(state.get("lean_rate", 0.0))
    delta = float(state.get("steer", 0.0))
    if not all(math.isfinite(x) for x in (phi, phid, delta)):
        return {"throttle": V_REF}  # nothing usable: hold the last targets
    dd = clip(K_PHI * phi + K_PHID * phid, -DMAX, DMAX)
    u = clip((dd + K_SERVO * (dd - delta)) / STEER_GAIN, -UMAX, UMAX)
    return {"targets": {
        "left_shoulder_pitch_joint": Q0["left_shoulder_pitch_joint"] - C_SP * u,
        "right_shoulder_pitch_joint": Q0["right_shoulder_pitch_joint"] + C_SP * u,
    }, "throttle": V_REF}


def control(state):
    try:
        return _control(state)
    except Exception as e:  # never let the ride lose the controller
        print("ERR", repr(e))
        try:
            return _fallback(state)
        except Exception:
            return {"throttle": V_REF}
