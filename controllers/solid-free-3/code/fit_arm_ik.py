"""Offline derivation of IK_POLY in controller.py (not used at run time).

1. Forward kinematics of the G1 arm (link offsets of the standard G1 29-DoF model)
   gives each palm point in the pelvis frame for every logged step where both hands
   held their grips (attempts 3, 4, 5, 6, 7).
2. Fit the grip motion as a rotation about one steering axis: grip(d) =
   c + Rot(axis, -s*d) (grip0 - c), with d the logged steer angle. Fitted: axis tilted
   back ~22 deg, s ~1.15, residual ~1-2 mm.
3. Inverse kinematics (shoulder pitch/roll/yaw, elbow; wrists at the riding pose)
   puts each palm point on its grip for bar angles -0.6..0.6 rad; a quartic in the
   bar angle is fitted per joint.
Only kinematics of the robot's own arm is used here; no bike dynamics.
Run: python fit_arm_ik.py  (reads ../attempts logs; prints the polynomial table)
"""
import json
import numpy as np
from scipy.optimize import least_squares

ATT = "/Users/Shared/thinking-faster/arm2/solid-free-3/attempts/attempt-{:02d}/states.jsonl"


def quat2mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot(axis, th):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


WAIST = [((0, 0, 0), (1, 0, 0, 0), (0, 0, 1), "waist_yaw_joint"),
         ((-0.0039635, 0, 0.035), (1, 0, 0, 0), (1, 0, 0), "waist_roll_joint"),
         ((0, 0, 0.019), (1, 0, 0, 0), (0, 1, 0), "waist_pitch_joint")]


def arm(side):
    s = 1 if side == "left" else -1
    return [((0.0039563, s * 0.10022, 0.24778), (0.990264, s * 0.139201, 1.38722e-05, -s * 9.86868e-05),
             (0, 1, 0), f"{side}_shoulder_pitch_joint"),
            ((0, s * 0.038, -0.013831), (0.990268, -s * 0.139172, 0, 0), (1, 0, 0), f"{side}_shoulder_roll_joint"),
            ((0, s * 0.00624, -0.1032), (1, 0, 0, 0), (0, 0, 1), f"{side}_shoulder_yaw_joint"),
            ((0.015783, 0, -0.080518), (1, 0, 0, 0), (0, 1, 0), f"{side}_elbow_joint"),
            ((0.1, s * 0.00188791, -0.01), (1, 0, 0, 0), (1, 0, 0), f"{side}_wrist_roll_joint"),
            ((0.038, 0, 0), (1, 0, 0, 0), (0, 1, 0), f"{side}_wrist_pitch_joint"),
            ((0.046, 0, 0), (1, 0, 0, 0), (0, 0, 1), f"{side}_wrist_yaw_joint")]


CHAIN = {s: WAIST + arm(s) for s in ("left", "right")}


def fk(q, chain):
    R, p = np.eye(3), np.zeros(3)
    for pos, quat, axis, name in chain:
        p = p + R @ np.array(pos)
        R = R @ quat2mat(quat) @ rot(axis, q.get(name, 0.0))
    return p, R


def main():
    D, PL, RL, PR, RR = [], [], [], [], []
    for att, tmax in [(3, 99), (4, 99), (5, 99), (6, 11.99), (7, 7.2)]:
        for line in open(ATT.format(att)):
            r = json.loads(line)
            if r["time"] < 0.2 or r["time"] > tmax or not (r["grips"]["left"] and r["grips"]["right"]):
                continue
            q = {k: v[0] for k, v in r["joints"].items()}
            pl, rl = fk(q, CHAIN["left"])
            pr, rr = fk(q, CHAIN["right"])
            D.append(r["steer"]); PL.append(pl); RL.append(rl); PR.append(pr); RR.append(rr)
    D, PL, RL, PR, RR = map(np.array, (D, PL, RL, PR, RR))

    def unpack(x):
        ax, gL, gR, th, cx, s = x[0], x[1:4], x[4:7], x[7], x[8], x[9]
        return ax, gL, gR, np.array([-np.sin(th), 0, np.cos(th)]), np.array([cx, 0, 0.0]), s

    def resid(x):
        ax, gL, gR, u, c, s = unpack(x)
        pl = PL + np.einsum("kij,j->ki", RL, [ax, 0.003, 0])
        pr = PR + np.einsum("kij,j->ki", RR, [ax, -0.003, 0])
        out = []
        for k in range(len(D)):
            Rk = rot(u, -s * D[k])
            out += [pl[k] - (c + Rk @ (gL - c)), pr[k] - (c + Rk @ (gR - c))]
        return np.concatenate(out)

    sol = least_squares(resid, [0.08, 0.277, 0.22, 0.103, 0.277, -0.22, 0.103, 0.35, 0.3, 1.0])
    ax, gL, gR, u, c, s = unpack(sol.x)
    print("fit rms (mm):", 1000 * np.sqrt(np.mean(resid(sol.x) ** 2)))

    q0 = {k: v for k, v in json.load(open("state_example.json"))["targets"].items()}
    for side, g, a in [("left", gL, np.array([ax, 0.003, 0])), ("right", gR, np.array([ax, -0.003, 0]))]:
        names = [f"{side}_shoulder_pitch_joint", f"{side}_shoulder_roll_joint",
                 f"{side}_shoulder_yaw_joint", f"{side}_elbow_joint"]
        x0 = np.array([q0[n] for n in names])
        prev, rows = x0.copy(), []
        for d in np.linspace(-0.6, 0.6, 121):
            target = c + rot(u, -s * d) @ (g - c)

            def f(x):
                q = dict(q0); q.update(zip(names, x))
                p, R = fk(q, CHAIN[side])
                return np.r_[(p + R @ a - target) * 100.0, 0.02 * (x - x0)]
            prev = least_squares(f, prev).x
            rows.append(np.r_[d, prev])
        rows = np.array(rows)
        for j, n in enumerate(names):
            print(f'"{n}": {tuple(np.round(np.polyfit(rows[:, 0], rows[:, 1 + j], 4), 6))},')


if __name__ == "__main__":
    main()
