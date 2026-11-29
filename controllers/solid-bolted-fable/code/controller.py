"""Bike-riding controller for the G1 on the slalom course.

Structure
  1. heading: from how the gate's bearing changes as the bike rides (gyro when very close to a
     gate), re-fixed exactly at each gate switch
  2. position: from the gate bearing/distance + heading
  3. reference path y_ref(x) through the gates; its curvature gives the feedforward steer, and
     the same curvature smoothed ahead and behind gives the lean that goes with it
  4. one steering law on [cross-track error, heading error, lean, lean rate (+C*steer)], with a
     steer limit and a limit on how fast it steers away from straight
  5. steer angle -> arm joint targets (differential shoulder pitch / elbow)

There is no simulation or prediction of the bike here: the controller only reacts to the state
it is given, plus a fixed feedforward computed from the path's shape.

The numbers in "fitted relationships" come from regressions on ride logs:
  lean_accel = A_LEAN*sin(lean) - B1*v^2*steer - C1*v*steer_rate
  yaw_rate   = KY*v*tan(steer)
  steer      = G_MAP*u one step after commanding u
"""
import json
import math

import numpy as np

DT = 0.05
GATES = [(10.0, -2.5), (20.0, 2.5), (30.0, -2.5), (40.0, 0.0)]  # x ahead, y to the right (m)

# ---------------------------------------------------------------- fitted relationships
A_LEAN = 11.17        # 1/s^2
B1 = 1.236            # lean accel per (v^2 * steer)
C1 = 0.498            # lean accel per (v * steer_rate)
KY = 1.10             # yaw rate per (v * tan steer)
H_REF = 0.27          # height of the measured position point above the ground contact (m)
F_SHOULDER = 1.29     # shoulder-pitch rad per steer-command rad
F_ELBOW = 0.72        # elbow rad per steer-command rad
G_MAP = 1.0           # steer per steer-command with the mapping above

# ---------------------------------------------------------------- tuning
A_PATH = 2.75         # lateral offset of the path at the gates (m): 0.25 m outside the gate centres,
                      # because a shove into the turn pushes the bike further inward than a shove
                      # out of the turn pushes it outward
V_TARGET = 3.0        # throttle (m/s)
POLES = (1.0, 0.8, 3.66, 0.706)   # (w1, z1, w2, z2): slow and fast pole pairs of the closed loop;
                                  # gives steer gains [0.12, 0.72, 2.4, 0.5] at 3 m/s, which stay well
                                  # damped when a backpack lowers the steering-kick term
OUT_MAX = 0.15        # max lean-equivalent of the path-error feedback (rad)
U_MAX = 0.45          # max steer command (rad)
U_ATTACK = 2.0        # max rate of steering further away from straight (rad/s): keeps the
                      # front tyre gripping; steering back toward straight is not limited
# when the lean is far from the lean being asked for, the bike is going down: allow more steer,
# faster (a 150 N shove stays below this threshold, so its catch keeps the gentler limits)
E_EMERG = 0.12        # lean error (rad) beyond which the limits open up
K_CAP = 3.0           # extra steer range per rad of lean error beyond E_EMERG
K_ATTACK = 40.0       # extra attack rate (rad/s) per rad of lean error beyond E_EMERG
# the same when the steering law asks for far more steer than any 150 N shove made it ask for
# (the most seen was 0.63 rad): that is a bigger shove, and it shows one or two steps earlier
U_KNEE = 0.72         # steer demand (rad) beyond which the limits open up
K_CAP_D = 0.5         # extra steer range per rad of demand beyond U_KNEE
K_ATTACK_D = 10.0     # extra attack rate (rad/s) per rad of demand beyond U_KNEE
U_HARD = 0.58         # steer command never goes beyond this (rad)
LOG_EVERY = 10        # steps between log lines


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clip(a, lo, hi):
    return lo if a < lo else hi if a > hi else a


# ---------------------------------------------------------------- reference path
# x in [10, 30]: y = -A cos(pi (x - 10) / 10), peaks at the gates.
# x in [0, 10] and [30, 40]: 9th-order blends from/to the straight centre line that match
# the cosine up to the 4th derivative, so curvature and its first two derivatives are continuous.
_W = math.pi / 10.0


def _blend_coeffs(A):
    L = 10.0
    c = A * _W * _W
    end = [-A, 0.0, c, 0.0, -c * _W * _W]      # y, y', y'', y''', y'''' at x = 10
    n = 5
    M = np.zeros((2 * n, 2 * n))
    rhs = np.zeros(2 * n)
    for d in range(n):
        M[d, d] = math.factorial(d)             # all derivatives zero at x = 0
        for j in range(d, 2 * n):
            M[n + d, j] = math.factorial(j) / math.factorial(j - d) * L ** (j - d)
        rhs[n + d] = end[d]
    return [float(a) for a in np.linalg.solve(M, rhs)]


_BLEND = _blend_coeffs(A_PATH)


def _blend(t):
    a = _BLEND
    y = yp = ypp = 0.0
    for n in range(9, -1, -1):
        y = y * t + a[n]
    for n in range(9, 0, -1):
        yp = yp * t + n * a[n]
    for n in range(9, 1, -1):
        ypp = ypp * t + n * (n - 1) * a[n]
    return y, yp, ypp


def path(x):
    """y, dy/dx, d2y/dx2 of the reference path at x."""
    if x <= 0.0 or x >= 40.0:
        return 0.0, 0.0, 0.0
    if x < 10.0:
        return _blend(x)
    if x <= 30.0:
        a = _W * (x - 10.0)
        return (-A_PATH * math.cos(a), A_PATH * _W * math.sin(a), A_PATH * _W * _W * math.cos(a))
    y, yp, ypp = _blend(40.0 - x)
    return y, -yp, ypp


def path_kappa(x):
    _, yp, ypp = path(x)
    return ypp / (1.0 + yp * yp) ** 1.5


def steer_ref(x):
    """Steer angle that turns the bike along the path at x."""
    return math.atan(path_kappa(x) / KY)


def preview(x, v, dx=0.1, n=64):
    """Exponentially weighted averages of the path's steer angle ahead of and behind x.

    The lean that goes with a steer profile satisfies lean'' = A lean - B steer - C steer',
    whose bounded solution is the steer profile smoothed by exp(-sqrt(A) |time|); time along
    the path is distance / speed.  Returns (ahead, behind).
    """
    a = math.sqrt(A_LEAN)
    out = []
    for sgn in (1.0, -1.0):
        acc = 0.0
        sig = 0.0
        xx = x
        f0 = steer_ref(xx)
        for _ in range(n):
            yp = path(xx)[1]
            dsig = dx * math.sqrt(1.0 + yp * yp) / v
            xx += sgn * dx
            f1 = steer_ref(xx)
            e0 = math.exp(-a * sig)
            sig += dsig
            e1 = math.exp(-a * sig)
            acc += 0.5 * (f0 * e0 + f1 * e1) * dsig
            f0 = f1
        out.append(a * acc)
    return out[0], out[1]


# ---------------------------------------------------------------- gains
def gains(v, poles=POLES):
    """Steer = ke*e + kpsi*psi_e + kphi*lean + kw*(lean_rate + C*steer).

    Closed-form pole placement: the closed-loop characteristic polynomial of the
    fitted lean / yaw relationships is linear in the four gains.
    """
    w1, z1, w2, z2 = poles
    A = A_LEAN
    B = B1 * v * v
    C = C1 * v
    Y = KY * v
    a1, b1, a2, b2 = 2 * z1 * w1, w1 * w1, 2 * z2 * w2, w2 * w2
    p3, p2, p1, p0 = a1 + a2, b1 + b2 + a1 * a2, a1 * b2 + a2 * b1, b1 * b2
    ke = p0 / (v * Y * A)
    kpsi = p1 / (Y * A)
    r1 = p3 + kpsi * Y
    r2 = p2 + A + ke * v * Y
    det = C * C * A - B * B
    kphi = (r1 * C * A - B * r2) / det
    kw = (C * r2 - B * r1) / det
    return ke, kpsi, kphi, kw


# ---------------------------------------------------------------- controller
class Controller:
    def __init__(self):
        self.q0 = None
        self.psi = 0.0
        self.prev = None
        self.u_prev = 0.0
        self.n_step = 0
        self.last_out = {}

    def estimate(self, s, v):
        """Heading and ground-contact position.

        The gate's distance and bearing give the bike's position once the heading is known.
        Heading: each step, the turn is whatever makes the gate's new bearing agree with the
        distance ridden (speed * time along the heading, plus the small sideways motion of the
        measured point as the bike leans).  Very close to the gate centre that is ill-conditioned,
        so the yaw-rate gyro takes over there.  At a gate switch the old and the new gate seen
        from (almost) the same place fix the heading exactly.
        """
        b = s["waypoint_bearing"]
        d = s["waypoint_distance"]
        gp = min(int(s["gates_passed"]), len(GATES) - 1)
        # yaw rate of the bike frame, positive to the right: the gyro is on the torso, so take
        # out the waist joints' own rates (sampled at the same instant; coefficients fitted)
        j = s["joints"]
        r = -s["torso_spin"][2] + 0.95 * j["waist_yaw_joint"][1] - 0.22 * j["waist_roll_joint"][1]
        lean_rate = s["lean_rate"]
        fix = None
        if self.prev is not None:
            pv = self.prev
            dt = clip(s["time"] - pv["t"], 0.5 * DT, 6 * DT)   # more than DT if a step was late
            dgyro = dt * 0.5 * (r + pv["r"])
            d1, b1 = pv["d"], pv["b"]
            sd = 0.5 * (v + pv["v"]) * dt
            if gp != pv["gp"]:
                ox = d1 * math.cos(b1) - sd * math.cos(dgyro / 2)
                oy = d1 * math.sin(b1) - sd * math.sin(dgyro / 2)
                cr, sr = math.cos(-dgyro), math.sin(-dgyro)
                pox, poy = cr * ox - sr * oy, sr * ox + cr * oy
                pnx, pny = d * math.cos(b), d * math.sin(b)
                gx = GATES[gp][0] - GATES[gp - 1][0]
                gy = GATES[gp][1] - GATES[gp - 1][1]
                fix = wrap(math.atan2(gy, gx) - math.atan2(pny - poy, pnx - pox))
                self.psi_pre = wrap(self.psi + dgyro)
                self.psi = fix
            else:
                sl = H_REF * 0.5 * (lean_rate + pv["lr"]) * dt      # sideways motion of the point
                dpsi = dgyro
                for _ in range(2):
                    ch, sh = math.cos(dpsi / 2), math.sin(dpsi / 2)
                    sx = sd * ch - sl * sh
                    sy = sd * sh + sl * ch
                    dpsi = wrap(math.atan2(d1 * math.sin(b1) - sy, d1 * math.cos(b1) - sx) - b)
                wgt = clip((min(d, d1) - 0.3) / 0.6, 0.0, 1.0)
                if abs(dpsi - dgyro) > 3.0 * dt:    # never trust a wild geometric value
                    wgt = 0.0
                self.psi = wrap(self.psi + wgt * dpsi + (1.0 - wgt) * dgyro)
        self.prev = {"r": r, "gp": gp, "d": d, "b": b, "v": v, "lr": lean_rate, "t": s["time"]}
        psi = self.psi
        gxw, gyw = GATES[gp]
        x = gxw - d * math.cos(psi + b)
        y = gyw - d * math.sin(psi + b)
        # measured point is H_REF above the ground: move to the contact line
        off = H_REF * math.sin(s["lean"])
        x += off * math.sin(psi)
        y -= off * math.cos(psi)
        return x, y, psi, gp, fix

    def step(self, s):
        t = s["time"]
        v = max(s["speed"], 1.0)
        lean = s["lean"]
        lean_rate = s["lean_rate"]
        steer = s["steer"]
        if self.q0 is None:
            self.q0 = dict(s["targets"])

        dt = DT if self.prev is None else clip(t - self.prev["t"], 0.5 * DT, 6 * DT)
        x, y, psi, gp, fix = self.estimate(s, v)

        # ---- reference: path, steer and lean that go with it
        yr, yp, _ = path(x)
        psi_ref = math.atan(yp)
        A = A_LEAN
        B = B1 * v * v
        C = C1 * v
        d0 = steer_ref(x)
        fwd, bwd = preview(x, v)
        a = math.sqrt(A)
        phi_ref = B / (2 * A) * (fwd + bwd) + C / (2 * a) * (fwd - bwd)
        w_ref = B / (2 * a) * (fwd - bwd) + C / 2 * (fwd + bwd)

        # ---- errors
        e = (y - yr) * math.cos(psi_ref)
        psi_e = wrap(psi - psi_ref)

        # ---- state feedback
        ke, kpsi, kphi, kw = gains(v)
        n_out = kphi - (A / B) * (1.0 - kw * C)      # steer per unit of lean-equivalent
        outer = clip(ke * e + kpsi * psi_e, -OUT_MAX * n_out, OUT_MAX * n_out)
        w = lean_rate + C * steer
        delta = d0 + outer + kphi * (lean - phi_ref) + kw * (w - w_ref)
        lean_cmd = phi_ref - outer / n_out               # lean the feedback is steering toward
        over = max(0.0, abs(lean - lean_cmd) - E_EMERG)
        over_d = max(0.0, abs(delta) - U_KNEE)
        cap = min(U_HARD, U_MAX + K_CAP * over + K_CAP_D * over_d)
        attack = (U_ATTACK + K_ATTACK * over + K_ATTACK_D * over_d) * dt
        delta = clip(delta, -cap, cap)
        u_raw = delta / G_MAP
        u = clip(u_raw, min(self.u_prev, 0.0) - attack, max(self.u_prev, 0.0) + attack)
        self.u_prev = u

        q0 = self.q0
        targets = {
            "left_shoulder_pitch_joint": q0["left_shoulder_pitch_joint"] - F_SHOULDER * u,
            "right_shoulder_pitch_joint": q0["right_shoulder_pitch_joint"] + F_SHOULDER * u,
            "left_elbow_joint": q0["left_elbow_joint"] + F_ELBOW * u,
            "right_elbow_joint": q0["right_elbow_joint"] - F_ELBOW * u,
        }

        # a short log: every LOG_EVERY-th step, plus gate switches and anything unusual
        self.n_step += 1
        if fix is not None or over > 0.0 or over_d > 0.0 or self.n_step % LOG_EVERY == 1:
            log = {
                "t": round(t, 3), "x": round(x, 3), "y": round(y, 3), "psi": round(psi, 4),
                "e": round(e, 3), "psi_e": round(psi_e, 4), "d_ref": round(d0, 4),
                "phi_ref": round(phi_ref, 4), "w_ref": round(w_ref, 4), "outer": round(outer, 4),
                "u": round(u, 4), "u_raw": round(u_raw, 4), "gp": gp,
            }
            if fix is not None:
                log["fix"] = round(fix, 4)
                log["psi_pre"] = round(self.psi_pre, 4)
            if over > 0.0 or over_d > 0.0:
                log["over"] = round(over, 4)
                log["over_d"] = round(over_d, 4)
            print(json.dumps(log))
        return {"targets": targets, "throttle": V_TARGET}


_CTL = Controller()


def control(state):
    try:
        out = _CTL.step(state)
        _CTL.last_out = out
        return out
    except Exception as ex:  # keep riding on the last command
        print("ERR", repr(ex))
        return _CTL.last_out or {}
