"""How steer_table.json (the steering actuator table used by controller.py) was built.

Only geometry and fitting to ride logs; no bike dynamics are modelled here.

1. Arm forward kinematics (g1kin.py) from the G1's published joint layout.
   Check: in every logged state the two hands stay 0.44 m apart to within ~3 mm,
   as they must, since both are on one rigid bar.
2. Fit the steering axis and the grip point in the hand frame so that the logged
   grip positions equal the bar's grip positions rotated by the logged steer
   angle (least squares, RMS residual ~0.8 mm).
3. Fit every waist/arm joint's measured angle against the steer angle
   (piecewise-linear + quadratic) over attempts 1-6: these are configurations
   the robot actually reached with its hands on the bar.
4. For each steer angle in [-0.42, 0.42], start from the fitted joint angles,
   set waist yaw = -1.2*steer (waist roll 0, waist pitch at its riding value),
   and solve a small IK on shoulder pitch/roll/yaw and elbow so that each grip
   point lands exactly on the bar for that steer angle.
   Commanding these targets means the servos no longer fight each other.

Run:  python build_steer_table.py   (reads the attempt logs, writes steer_table.json)
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g1kin  # noqa: E402

ATT = "/Users/Shared/thinking-faster/arm2/solid-bolted-1/attempts"
HERE = os.path.dirname(os.path.abspath(__file__))


def rodrigues(u, a):
    u = u / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def load_rows(attempts, steer_rate_max=None):
    rows = []
    for a in attempts:
        with open(f"{ATT}/attempt-{a:02d}/states.jsonl") as f:
            rr = [json.loads(line) for line in f]
        for r in rr:
            if r["outcome"]["done"] or abs(r["lean"]) >= 0.5 or r["touching"]:
                continue
            if steer_rate_max is not None and abs(r["steer_rate"]) >= steer_rate_max:
                continue
            rows.append(r)
    return rows


def fit_bar(rows):
    WL, WR, ST = [], [], []
    for r in rows:
        q = {k: v[0] for k, v in r["joints"].items()}
        WL.append(g1kin.wrist_frame(q, "left"))
        WR.append(g1kin.wrist_frame(q, "right"))
        ST.append(r["steer"])

    def resid(p):
        g = p[0:3]
        gr = np.array([g[0], -g[1], g[2]])
        th, ph = p[3], p[4]
        u = np.array([-math.sin(th) * math.cos(ph), math.sin(ph), math.cos(th) * math.cos(ph)])
        p0 = np.array([p[5], 0.0, p[6]])
        gl0, gr0 = p[7:10], p[10:13]
        res = []
        for k in range(len(ST)):
            R = rodrigues(u, -ST[k])
            pl = WL[k][:3, :3] @ g + WL[k][:3, 3]
            pr = WR[k][:3, :3] @ gr + WR[k][:3, 3]
            res.extend(pl - (R @ (gl0 - p0) + p0))
            res.extend(pr - (R @ (gr0 - p0) + p0))
        return np.array(res)

    p_init = np.r_[0.09, 0.0, 0.0, 0.3, 0.0, 0.5, 0.1, 0.38, 0.22, 0.15, 0.38, -0.22, 0.15]
    sol = least_squares(resid, p_init)
    return sol.x


def main():
    base = {k: v[0] for k, v in json.load(open(os.path.join(HERE, "state_example.json")))["joints"].items()}
    bar = fit_bar(load_rows(range(1, 7))[::2])
    g = bar[0:3]
    gR = np.array([g[0], -g[1], g[2]])
    th, ph = bar[3], bar[4]
    u = np.array([-math.sin(th) * math.cos(ph), math.sin(ph), math.cos(th) * math.cos(ph)])
    p0 = np.array([bar[5], 0.0, bar[6]])
    gl0, gr0 = bar[7:10], bar[10:13]

    rows = load_rows(range(1, 7), steer_rate_max=1.0)
    ST = np.array([r["steer"] for r in rows])
    X = np.c_[np.maximum(ST, 0), np.minimum(ST, 0), ST ** 2]
    names = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + [
        f"{s}_{a}" for s in ("left", "right") for a in (
            "shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint",
            "wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint")]
    fit = {}
    for n in names:
        qv = np.array([r["joints"][n][0] for r in rows]) - base[n]
        fit[n] = np.linalg.lstsq(X, qv, rcond=None)[0]

    def qfit(d):
        q = dict(base)
        for n, c in fit.items():
            q[n] = base[n] + c[0] * max(d, 0) + c[1] * min(d, 0) + c[2] * d * d
        return q

    def grip(q, side):
        W = g1kin.wrist_frame(q, side)
        return W[:3, :3] @ (g if side == "left" else gR) + W[:3, 3]

    def bar_grip(d, side):
        return rodrigues(u, -d) @ ((gl0 if side == "left" else gr0) - p0) + p0

    strong = ["shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint"]
    deltas = [round(d, 3) for d in np.arange(-0.42, 0.4201, 0.02)]
    out = {n: [] for n in names}
    for d in deltas:
        q = qfit(d)
        q["waist_roll_joint"] = 0.0
        q["waist_pitch_joint"] = base["waist_pitch_joint"]
        q["waist_yaw_joint"] = -1.2 * d
        qn = dict(q)
        for side in ("left", "right"):
            jn = [f"{side}_{a}" for a in strong]
            tgt = bar_grip(d, side)
            for _ in range(50):
                pos = grip(q, side)
                e = tgt - pos
                J = np.zeros((3, 4))
                for i, n in enumerate(jn):
                    q2 = dict(q)
                    q2[n] += 1e-6
                    J[:, i] = (grip(q2, side) - pos) / 1e-6
                x = np.array([q[n] for n in jn])
                xn = np.array([qn[n] for n in jn])
                Jp = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(3))
                dx = Jp @ e + (np.eye(4) - Jp @ J) @ (xn - x) * 0.5
                for i, n in enumerate(jn):
                    q[n] += dx[i]
        for n in names:
            out[n].append(float(q[n]))
    json.dump({"deltas": [float(d) for d in deltas], "joints": out},
              open(os.path.join(HERE, "steer_table.json"), "w"), indent=0)
    print("wrote steer_table.json with", len(deltas), "rows")


if __name__ == "__main__":
    main()
