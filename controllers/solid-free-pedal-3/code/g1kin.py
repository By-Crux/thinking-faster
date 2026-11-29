"""Approximate Unitree G1 (29 dof) forward kinematics, from the published URDF numbers.

Frames: pelvis frame, x forward, y left, z up.  Used for pedal IK and arm steering IK.
"""
import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _axis_rot(axis, q):
    a = np.asarray(axis, float)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)


X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)

LEG = {
    'left': [
        ('left_hip_pitch_joint', (0, 0.064452, -0.1027), (0, 0, 0), Y),
        ('left_hip_roll_joint', (0, 0.052, -0.030465), (0, -0.1749, 0), X),
        ('left_hip_yaw_joint', (0.025001, 0, -0.12412), (0, 0, 0), Z),
        ('left_knee_joint', (-0.078273, 0.0021489, -0.17734), (0, 0.1749, 0), Y),
        ('left_ankle_pitch_joint', (0, -9.4445e-05, -0.30001), (0, 0, 0), Y),
        ('left_ankle_roll_joint', (0, 0, -0.017558), (0, 0, 0), X),
    ],
    'right': [
        ('right_hip_pitch_joint', (0, -0.064452, -0.1027), (0, 0, 0), Y),
        ('right_hip_roll_joint', (0, -0.052, -0.030465), (0, -0.1749, 0), X),
        ('right_hip_yaw_joint', (0.025001, 0, -0.12412), (0, 0, 0), Z),
        ('right_knee_joint', (-0.078273, -0.0021489, -0.17734), (0, 0.1749, 0), Y),
        ('right_ankle_pitch_joint', (0, 9.4445e-05, -0.30001), (0, 0, 0), Y),
        ('right_ankle_roll_joint', (0, 0, -0.017558), (0, 0, 0), X),
    ],
}

WAIST = [
    ('waist_yaw_joint', (0, 0, 0), (0, 0, 0), Z),
    ('waist_roll_joint', (-0.0039635, 0, 0.035), (0, 0, 0), X),
    ('waist_pitch_joint', (0, 0, 0.019), (0, 0, 0), Y),
]

ARM = {
    'left': [
        ('left_shoulder_pitch_joint', (0.0039563, 0.10022, 0.23778), (0.27931, 5.4949e-05, -0.00019159), Y),
        ('left_shoulder_roll_joint', (0, 0.038, -0.013831), (-0.27925, 0, 0), X),
        ('left_shoulder_yaw_joint', (0, 0.00624, -0.1032), (0, 0, 0), Z),
        ('left_elbow_joint', (0.015783, 0, -0.080518), (0, 0, 0), Y),
        ('left_wrist_roll_joint', (0.1, 0.00188791, -0.01), (0, 0, 0), X),
        ('left_wrist_pitch_joint', (0.038, 0, 0), (0, 0, 0), Y),
        ('left_wrist_yaw_joint', (0.046, 0, 0), (0, 0, 0), Z),
    ],
    'right': [
        ('right_shoulder_pitch_joint', (0.0039563, -0.10021, 0.23778), (-0.27931, 5.4949e-05, 0.00019159), Y),
        ('right_shoulder_roll_joint', (0, -0.038, -0.013831), (0.27925, 0, 0), X),
        ('right_shoulder_yaw_joint', (0, -0.00624, -0.1032), (0, 0, 0), Z),
        ('right_elbow_joint', (0.015783, 0, -0.080518), (0, 0, 0), Y),
        ('right_wrist_roll_joint', (0.1, -0.00188791, -0.01), (0, 0, 0), X),
        ('right_wrist_pitch_joint', (0.038, 0, 0), (0, 0, 0), Y),
        ('right_wrist_yaw_joint', (0.046, 0, 0), (0, 0, 0), Z),
    ],
}
HAND_OFFSET = {'left': (0.0415, 0.003, 0.0), 'right': (0.0415, -0.003, 0.0)}

# precompute fixed rotations
def _prep(chain):
    return [(n, np.array(p, float), _rpy(*r), np.array(a, float)) for n, p, r, a in chain]

LEG_P = {k: _prep(v) for k, v in LEG.items()}
WAIST_P = _prep(WAIST)
ARM_P = {k: _prep(v) for k, v in ARM.items()}


def chain_fk(chain, q, T0=None, tip=None):
    """q: dict name->angle.  Returns list of (name, joint origin pos, joint axis world) and tip pos/rot."""
    if T0 is None:
        R = np.eye(3); p = np.zeros(3)
    else:
        R, p = T0
    out = []
    for n, xyz, Rf, ax in chain:
        p = p + R @ xyz
        R = R @ Rf
        out.append((n, p.copy(), R @ ax))
        R = R @ _axis_rot(ax, q.get(n, 0.0))
    if tip is not None:
        ptip = p + R @ np.asarray(tip, float)
    else:
        ptip = p
    return out, (R, p), ptip


def torso_frame(q):
    _, (R, p), _ = chain_fk(WAIST_P, q)
    return R, p


def hand_pos(q, side, tip=None):
    T0 = torso_frame(q)
    if tip is None:
        tip = HAND_OFFSET[side]
    out, T, ptip = chain_fk(ARM_P[side], q, T0, tip)
    return ptip, out, T


def ankle_pos(q, side, tip=(0, 0, 0)):
    out, T, ptip = chain_fk(LEG_P[side], q, None, tip)
    return ptip, out, T
