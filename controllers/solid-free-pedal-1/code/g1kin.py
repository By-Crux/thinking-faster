"""Forward kinematics of the Unitree G1 (29 dof) legs and arms, from its published URDF geometry.

Frames: pelvis root, x forward, y left, z up.
"""
import numpy as np


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy(r, p, y):
    return rot_z(y) @ rot_y(p) @ rot_x(r)


AX = {"x": rot_x, "y": rot_y, "z": rot_z}

# (joint name, xyz offset in parent, rpy of joint frame, axis)
LEG = {
    "left": [
        ("left_hip_pitch_joint", (0, 0.064452, -0.1027), (0, 0, 0), "y"),
        ("left_hip_roll_joint", (0, 0.052, -0.030465), (0, -0.1749, 0), "x"),
        ("left_hip_yaw_joint", (0.025001, 0, -0.12412), (0, 0, 0), "z"),
        ("left_knee_joint", (-0.078273, 0.0021489, -0.17734), (0, 0.1749, 0), "y"),
        ("left_ankle_pitch_joint", (0, -9.4445e-05, -0.30001), (0, 0, 0), "y"),
        ("left_ankle_roll_joint", (0, 0, -0.017558), (0, 0, 0), "x"),
    ],
    "right": [
        ("right_hip_pitch_joint", (0, -0.064452, -0.1027), (0, 0, 0), "y"),
        ("right_hip_roll_joint", (0, -0.052, -0.030465), (0, -0.1749, 0), "x"),
        ("right_hip_yaw_joint", (0.025001, 0, -0.12412), (0, 0, 0), "z"),
        ("right_knee_joint", (-0.078273, -0.0021489, -0.17734), (0, 0.1749, 0), "y"),
        ("right_ankle_pitch_joint", (0, 9.4445e-05, -0.30001), (0, 0, 0), "y"),
        ("right_ankle_roll_joint", (0, 0, -0.017558), (0, 0, 0), "x"),
    ],
}

WAIST = [
    ("waist_yaw_joint", (0, 0, 0), (0, 0, 0), "z"),
    ("waist_roll_joint", (-0.0039635, 0, 0.044), (0, 0, 0), "x"),
    ("waist_pitch_joint", (0, 0, 0), (0, 0, 0), "y"),
]

ARM = {
    "left": [
        ("left_shoulder_pitch_joint", (0.0039563, 0.10022, 0.24778), (0.27931, 5.4949e-05, -0.00019159), "y"),
        ("left_shoulder_roll_joint", (0, 0.038, -0.013831), (-0.27925, 0, 0), "x"),
        ("left_shoulder_yaw_joint", (0, 0.00624, -0.1032), (0, 0, 0), "z"),
        ("left_elbow_joint", (0.015783, 0, -0.080518), (0, 0, 0), "y"),
        ("left_wrist_roll_joint", (0.100, 0.00188791, -0.010), (0, 0, 0), "x"),
        ("left_wrist_pitch_joint", (0.038, 0, 0), (0, 0, 0), "y"),
        ("left_wrist_yaw_joint", (0.046, 0, 0), (0, 0, 0), "z"),
    ],
    "right": [
        ("right_shoulder_pitch_joint", (0.0039563, -0.10021, 0.24778), (-0.27931, 5.4949e-05, 0.00019159), "y"),
        ("right_shoulder_roll_joint", (0, -0.038, -0.013831), (0.27925, 0, 0), "x"),
        ("right_shoulder_yaw_joint", (0, -0.00624, -0.1032), (0, 0, 0), "z"),
        ("right_elbow_joint", (0.015783, 0, -0.080518), (0, 0, 0), "y"),
        ("right_wrist_roll_joint", (0.100, -0.00188791, -0.010), (0, 0, 0), "x"),
        ("right_wrist_pitch_joint", (0.038, 0, 0), (0, 0, 0), "y"),
        ("right_wrist_yaw_joint", (0.046, 0, 0), (0, 0, 0), "z"),
    ],
}


def chain_fk(chain, q, R0=None, p0=None, upto=None):
    """Return list of (R, p) frames after each joint. q: dict name->angle."""
    R = np.eye(3) if R0 is None else R0.copy()
    p = np.zeros(3) if p0 is None else p0.copy()
    out = []
    for name, xyz, r, ax in chain:
        p = p + R @ np.array(xyz, float)
        R = R @ rpy(*r) @ AX[ax](q.get(name, 0.0))
        out.append((name, R.copy(), p.copy()))
        if upto is not None and name == upto:
            break
    return out


def torso_frame(q):
    f = chain_fk(WAIST, q)
    return f[-1][1], f[-1][2]


def hand_point(side, q, offset=(0.06, 0.0, 0.0), in_pelvis=True):
    if in_pelvis:
        R0, p0 = torso_frame(q)
    else:
        R0, p0 = np.eye(3), np.zeros(3)
    f = chain_fk(ARM[side], q, R0, p0)
    R, p = f[-1][1], f[-1][2]
    return p + R @ np.array(offset, float), R


def foot_point(side, q, offset=(0.04, 0.0, -0.035)):
    f = chain_fk(LEG[side], q)
    R, p = f[-1][1], f[-1][2]
    return p + R @ np.array(offset, float), R
