"""Forward kinematics of the G1's own limbs (link offsets of the standard G1 29-dof model).

Only the robot's own geometry lives here: no bike, no dynamics.
Frames: x forward, y left, z up. Leg chains start at the pelvis; arm chains start at the torso.
"""
import numpy as np


def quat_to_mat(q):
    w, x, y, z = q
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def axis_rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


I = (1.0, 0.0, 0.0, 0.0)

# (joint name, pos in parent, quat in parent, axis)
CHAINS = {
    'left_leg': [
        ('left_hip_pitch_joint', (0, 0.064452, -0.1027), I, 'y'),
        ('left_hip_roll_joint', (0, 0.052, -0.030465), (0.996179, 0, -0.0873386, 0), 'x'),
        ('left_hip_yaw_joint', (0.025001, 0, -0.12412), I, 'z'),
        ('left_knee_joint', (-0.078273, 0.0021489, -0.17734), (0.996179, 0, 0.0873386, 0), 'y'),
        ('left_ankle_pitch_joint', (0, -9.4445e-05, -0.30001), I, 'y'),
        ('left_ankle_roll_joint', (0, 0, -0.017558), I, 'x'),
    ],
    'right_leg': [
        ('right_hip_pitch_joint', (0, -0.064452, -0.1027), I, 'y'),
        ('right_hip_roll_joint', (0, -0.052, -0.030465), (0.996179, 0, -0.0873386, 0), 'x'),
        ('right_hip_yaw_joint', (0.025001, 0, -0.12412), I, 'z'),
        ('right_knee_joint', (-0.078273, -0.0021489, -0.17734), (0.996179, 0, 0.0873386, 0), 'y'),
        ('right_ankle_pitch_joint', (0, 9.4445e-05, -0.30001), I, 'y'),
        ('right_ankle_roll_joint', (0, 0, -0.017558), I, 'x'),
    ],
    'waist': [
        ('waist_yaw_joint', (0, 0, 0), I, 'z'),
        ('waist_roll_joint', (-0.0039635, 0, 0.044), I, 'x'),
        ('waist_pitch_joint', (0, 0, 0), I, 'y'),
    ],
    'left_arm': [
        ('left_shoulder_pitch_joint', (0.0039563, 0.10022, 0.24778), (0.990264, 0.139201, 1.38722e-05, -9.86868e-05), 'y'),
        ('left_shoulder_roll_joint', (0, 0.038, -0.013831), (0.990268, -0.139172, 0, 0), 'x'),
        ('left_shoulder_yaw_joint', (0, 0.00624, -0.1032), I, 'z'),
        ('left_elbow_joint', (0.015783, 0, -0.080518), I, 'y'),
        ('left_wrist_roll_joint', (0.1, 0.00188791, -0.01), I, 'x'),
        ('left_wrist_pitch_joint', (0.038, 0, 0), I, 'y'),
        ('left_wrist_yaw_joint', (0.046, 0, 0), I, 'z'),
    ],
    'right_arm': [
        ('right_shoulder_pitch_joint', (0.0039563, -0.10021, 0.24778), (0.990264, -0.139201, 1.38722e-05, 9.86868e-05), 'y'),
        ('right_shoulder_roll_joint', (0, -0.038, -0.013831), (0.990268, 0.139172, 0, 0), 'x'),
        ('right_shoulder_yaw_joint', (0, -0.00624, -0.1032), I, 'z'),
        ('right_elbow_joint', (0.015783, 0, -0.080518), I, 'y'),
        ('right_wrist_roll_joint', (0.1, -0.00188791, -0.01), I, 'x'),
        ('right_wrist_pitch_joint', (0.038, 0, 0), I, 'y'),
        ('right_wrist_yaw_joint', (0.046, 0, 0), I, 'z'),
    ],
}
_PRE = {}
for _k, _ch in CHAINS.items():
    _PRE[_k] = [(n, np.array(p, float), quat_to_mat(q), ax) for n, p, q, ax in _ch]


def chain_fk(chain, q, base_R=None, base_p=None, upto=None):
    """Returns (R, p) of the last link frame (after its joint) in the base frame.
    q: dict joint name -> angle."""
    R = np.eye(3) if base_R is None else base_R.copy()
    p = np.zeros(3) if base_p is None else base_p.copy()
    for n, pos, Rq, ax in _PRE[chain]:
        p = p + R @ pos
        R = R @ Rq @ axis_rot(ax, q.get(n, 0.0))
        if upto is not None and n == upto:
            break
    return R, p


def torso_in_pelvis(q):
    return chain_fk('waist', q)


def hand_in_pelvis(side, q, hand_off=(0.0415, 0.0, 0.0)):
    Rt, pt = torso_in_pelvis(q)
    R, p = chain_fk(side + '_arm', q, Rt, pt)
    off = np.array(hand_off, float)
    if side == 'right':
        off = off * np.array([1, -1, 1])
    return R, p + R @ off


def hand_in_torso(side, q, hand_off=(0.0415, 0.0, 0.0)):
    R, p = chain_fk(side + '_arm', q)
    off = np.array(hand_off, float)
    if side == 'right':
        off = off * np.array([1, -1, 1])
    return R, p + R @ off


def foot_in_pelvis(side, q, foot_off=(0.037, 0.0, -0.03)):
    R, p = chain_fk(side + '_leg', q)
    return R, p + R @ np.array(foot_off, float)


def hip_in_pelvis(side, q):
    return chain_fk(side + '_leg', q, upto=side + '_hip_pitch_joint')


def rodrigues(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def leg_ik(side, target_xz, q_base, foot_off, iters=40):
    """Hip pitch + knee so that the foot point reaches (x, z) in the pelvis frame;
    all other leg joints stay as in q_base. Returns (hip, knee, foot_pitch)."""
    q = dict(q_base)
    names = [side + '_hip_pitch_joint', side + '_knee_joint']
    tgt = np.asarray(target_xz, float)

    def f(qq):
        R, p = foot_in_pelvis(side, qq, foot_off)
        return np.array([p[0], p[2]]), np.arctan2(-R[2, 0], R[0, 0])

    for _ in range(iters):
        x, _a = f(q)
        e = tgt - x
        if np.linalg.norm(e) < 1e-8:
            break
        J = np.zeros((2, 2))
        for j, n in enumerate(names):
            qq = dict(q)
            qq[n] += 1e-6
            J[:, j] = (f(qq)[0] - x) / 1e-6
        dq = np.linalg.lstsq(J, e, rcond=None)[0]
        step = np.linalg.norm(dq)
        if step > 0.3:
            dq *= 0.3 / step
        q[names[0]] += dq[0]
        q[names[1]] += dq[1]
    return q[names[0]], q[names[1]], f(q)[1]


LEG_IK5 = ['hip_pitch_joint', 'hip_roll_joint', 'hip_yaw_joint', 'knee_joint', 'ankle_roll_joint']


def foot_task(side, q, foot_off):
    """foot point position (pelvis frame) and foot yaw / roll"""
    R, p = foot_in_pelvis(side, q, foot_off)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    roll = np.arctan2(R[2, 1], R[2, 2])
    return np.array([p[0], p[1], p[2], yaw, roll])


def leg_ik5(side, target_xyz, q_base, foot_off, yaw=0.0, roll=0.0, iters=50):
    """Hip pitch/roll/yaw, knee and ankle roll so the foot point reaches target_xyz with the
    given foot yaw and roll (pitch left free: the pedal turns on its axle). Ankle pitch stays
    as in q_base. Returns dict of the 5 joint angles and the residual."""
    q = dict(q_base)
    names = [side + '_' + n for n in LEG_IK5]
    tgt = np.array([target_xyz[0], target_xyz[1], target_xyz[2], yaw, roll], float)
    e = np.zeros(5)
    for _ in range(iters):
        f = foot_task(side, q, foot_off)
        e = tgt - f
        if np.linalg.norm(e) < 1e-9:
            break
        J = np.zeros((5, 5))
        for j, n in enumerate(names):
            qq = dict(q)
            qq[n] += 1e-6
            J[:, j] = (foot_task(side, qq, foot_off) - f) / 1e-6
        dq = np.linalg.lstsq(J, e, rcond=None)[0]
        s = np.linalg.norm(dq)
        if s > 0.2:
            dq *= 0.2 / s
        for j, n in enumerate(names):
            q[n] += dq[j]
    return {n: q[n] for n in names}, float(np.linalg.norm(e))


ARM_IK_JOINTS =['shoulder_pitch_joint', 'shoulder_roll_joint', 'shoulder_yaw_joint', 'elbow_joint']


def arm_ik(side, target_p, q_start, q_rest, hand_off, iters=60, mu=0.05):
    """Shoulder pitch/roll/yaw + elbow so the hand point reaches target_p (pelvis frame).
    Redundancy is resolved toward q_rest. Returns dict of the 4 joint angles."""
    q = dict(q_start)
    names = [side + '_' + n for n in ARM_IK_JOINTS]
    tgt = np.asarray(target_p, float)
    for _ in range(iters):
        _, x = hand_in_pelvis(side, q, hand_off)
        e = tgt - x
        J = np.zeros((3, 4))
        for j, n in enumerate(names):
            qq = dict(q)
            qq[n] += 1e-6
            J[:, j] = (hand_in_pelvis(side, qq, hand_off)[1] - x) / 1e-6
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(3))
        dq_task = Jp @ e
        dq_rest = np.array([q_rest[n] - q[n] for n in names])
        dq = dq_task + mu * (np.eye(4) - Jp @ J) @ dq_rest
        for j, n in enumerate(names):
            q[n] += dq[j]
        if np.linalg.norm(e) < 1e-7 and np.linalg.norm((np.eye(4) - Jp @ J) @ dq_rest) < 1e-6:
            break
    return {n: q[n] for n in names}, np.linalg.norm(e)
