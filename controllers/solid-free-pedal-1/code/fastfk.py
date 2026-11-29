"""Fast pure-Python forward kinematics of both G1 hand points (pelvis frame, nominal waist pose),
equivalent to g1kin.hand_point(...) with waist (0, 0, 0.25). Avoids numpy overhead per call."""
import math
import g1kin as K

_WAIST_NOM = {'waist_yaw_joint': 0.0, 'waist_roll_joint': 0.0, 'waist_pitch_joint': 0.25}
_HAND_OFF = (0.06, 0.0, 0.0)


def _mat(m):
    return [[float(m[i][j]) for j in range(3)] for i in range(3)]


_R0, _p0 = K.torso_frame(_WAIST_NOM)
_TORSO_R = _mat(_R0)
_TORSO_P = [float(v) for v in _p0]
_CHAINS = {}
for _side in ('left', 'right'):
    _CHAINS[_side] = [(tuple(float(v) for v in xyz), _mat(K.rpy(*r)), ax) for (_, xyz, r, ax) in K.ARM[_side]]


def _mm(A, B):
    return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] for j in range(3)] for i in range(3)]


def _mul_axis(A, ax, q):
    """A @ rot_axis(q)."""
    c = math.cos(q)
    s = math.sin(q)
    if ax == 'x':
        return [[A[i][0], A[i][1] * c + A[i][2] * s, -A[i][1] * s + A[i][2] * c] for i in range(3)]
    if ax == 'y':
        return [[A[i][0] * c - A[i][2] * s, A[i][1], A[i][0] * s + A[i][2] * c] for i in range(3)]
    return [[A[i][0] * c + A[i][1] * s, -A[i][0] * s + A[i][1] * c, A[i][2]] for i in range(3)]


def _hand(side, qs):
    R = _TORSO_R
    p = list(_TORSO_P)
    for (xyz, C, ax), q in zip(_CHAINS[side], qs):
        p = [p[i] + R[i][0] * xyz[0] + R[i][1] * xyz[1] + R[i][2] * xyz[2] for i in range(3)]
        R = _mul_axis(_mm(R, C), ax, q)
    o = _HAND_OFF
    return [p[i] + R[i][0] * o[0] + R[i][1] * o[1] + R[i][2] * o[2] for i in range(3)]


def hand_points(q14):
    """q14: left 7 arm joints then right 7 (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw).
    Returns [lx, ly, lz, rx, ry, rz]."""
    q = [float(v) for v in q14]
    return _hand('left', q[:7]) + _hand('right', q[7:])
