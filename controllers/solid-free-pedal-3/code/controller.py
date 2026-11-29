"""Bike-riding controller for the Unitree G1.

Structure
  * pedalling: feet are clipped at the ankle-pitch axis; leg IK (hip pitch + knee) puts the
    ankles on the crank circle at a commanded crank angle a little ahead of the measured one.
  * steering: arm IK (shoulder pitch/roll/yaw + elbow) moves the hands along the arcs the grips
    follow when the bar turns about an assumed steering axis.
  * balance: steer into the lean (PD on lean about a reference lean), plus steady-turn feed-forward.
  * navigation: heading from the bearing rate, position from the gate's known place, then
    tracking of a smooth path through the gate centres.
"""
import gc
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import g1kin as K  # noqa: E402

Q0 = {
    'left_hip_pitch_joint': -0.7891178356596613, 'left_hip_roll_joint': -0.00933812131243485,
    'left_hip_yaw_joint': -0.02203490197820493, 'left_knee_joint': 1.7330850925971555,
    'left_ankle_pitch_joint': 0.06369416870865355, 'left_ankle_roll_joint': -0.02393163810542104,
    'right_hip_pitch_joint': -1.182883865730268, 'right_hip_roll_joint': 0.0017406534609359825,
    'right_hip_yaw_joint': 0.01766320050853779, 'right_knee_joint': 1.492019581284518,
    'right_ankle_pitch_joint': 0.002111656741734655, 'right_ankle_roll_joint': 0.017748752399810004,
    'waist_yaw_joint': 0.0, 'waist_roll_joint': 0.0, 'waist_pitch_joint': 0.25,
    'left_shoulder_pitch_joint': 0.2686217122392251, 'left_shoulder_roll_joint': 0.3448151861783985,
    'left_shoulder_yaw_joint': 0.2372311084375985, 'left_elbow_joint': -0.6747774954407688,
    'left_wrist_roll_joint': 1.1162821360470725, 'left_wrist_pitch_joint': -0.023143360697969347,
    'left_wrist_yaw_joint': 0.05284477354074199,
    'right_shoulder_pitch_joint': 0.2686293503327326, 'right_shoulder_roll_joint': -0.3448632722885429,
    'right_shoulder_yaw_joint': -0.2372677870499862, 'right_elbow_joint': -0.6747543990242014,
    'right_wrist_roll_joint': -1.1162220604101512, 'right_wrist_pitch_joint': -0.023149933797358906,
    'right_wrist_yaw_joint': -0.05285142830280977,
}

# ----------------------------------------------------------------------------------------------
# pedal kinematics
# ----------------------------------------------------------------------------------------------

# pedal clip point in the ankle-roll (foot) frame, crank centre (x, z) in the pelvis frame and
# crank radius: fitted to attempt-1 logs (both feet clipped, crank 0 -> 1.1 rad), rms 1.4 mm.
CLIP_P = np.array([0.0459, 0.0, -0.0383])
CRANK_C = np.array([0.1102, -0.5822])
CRANK_R = 0.1367


def _ankle(q, side):
    _, (R, p), _ = K.chain_fk(K.LEG_P[side], q)
    return p + R @ CLIP_P


def _clip_and_pitch(q, side):
    _, (R, p), _ = K.chain_fk(K.LEG_P[side], q)
    c = p + R @ CLIP_P
    return np.array([c[0], c[2], math.atan2(-R[2, 0], R[0, 0])])


def _leg_ik3(side, target, fpitch, guess):
    """Hip pitch, knee, ankle pitch putting the clip at target (x, z) with foot pitch fpitch
    (toe-down positive, pelvis frame).  Hip roll/yaw and ankle roll stay at the riding pose."""
    q = dict(Q0)
    names = (side + '_hip_pitch_joint', side + '_knee_joint', side + '_ankle_pitch_joint')
    for n, g in zip(names, guess):
        q[n] = g
    goal = np.array([target[0], target[1], fpitch])
    for _ in range(40):
        r = _clip_and_pitch(q, side) - goal
        if r @ r < 1e-18:
            break
        J = np.zeros((3, 3))
        for j, n in enumerate(names):
            qq = dict(q)
            qq[n] += 1e-6
            J[:, j] = (_clip_and_pitch(qq, side) - goal - r) / 1e-6
        dq = np.linalg.solve(J, -r)
        for j, n in enumerate(names):
            q[n] += dq[j]
    return [q[n] for n in names]


def _leg_ik2(side, target, guess):
    """Hip pitch and knee putting the clip at target (x, z), ankle at the riding pose."""
    q = dict(Q0)
    hp, kn = side + '_hip_pitch_joint', side + '_knee_joint'
    q[hp], q[kn] = guess
    for _ in range(30):
        p = _ankle(q, side)[[0, 2]]
        err = target - p
        if err @ err < 1e-16:
            break
        J = np.zeros((2, 2))
        for j, n in enumerate((hp, kn)):
            qq = dict(q)
            qq[n] += 1e-6
            J[:, j] = (_ankle(qq, side)[[0, 2]] - p) / 1e-6
        dq = np.linalg.solve(J, err)
        q[hp] += dq[0]
        q[kn] += dq[1]
    return q[hp], q[kn]


def _leg_jinv(side, hka):
    """Inverse of d(clip x,z)/d(hip pitch, knee) with the ankle held."""
    q = dict(Q0)
    names = (side + '_hip_pitch_joint', side + '_knee_joint', side + '_ankle_pitch_joint')
    for n, g in zip(names, hka):
        q[n] = g
    p = _ankle(q, side)[[0, 2]]
    J = np.zeros((2, 2))
    for j, n in enumerate(names[:2]):
        qq = dict(q)
        qq[n] += 1e-6
        J[:, j] = (_ankle(qq, side)[[0, 2]] - p) / 1e-6
    return np.linalg.inv(J)


# Foot pitch: the riding pose has the ankles near 0, which leaves the foot 50-60 deg toe-down
# at the back/top of the stroke, lined up with its own crank arm (the unclips and steering kicks
# of attempts 1-3 happened there).  Hold the foot at FOOT_PITCH instead, blended in at the start.
FOOT_PITCH = 0.40
N_TH = 180
N_B = 5
_TH = np.arange(N_TH) * (2 * math.pi / N_TH)
# per blend level b: columns rh, rk, ra, lh, lk, la, Jinv_r (4), Jinv_l (4)
LEG_TABS = np.zeros((N_B, N_TH + 1, 14))


def _build_leg_tables():
    for side, col, sgn in (('right', 0, 1.0), ('left', 3, -1.0)):
        g = [Q0[side + '_hip_pitch_joint'], Q0[side + '_knee_joint'], Q0[side + '_ankle_pitch_joint']]
        fp0 = []
        hk = (g[0], g[1])
        for t in _TH:   # foot pitch along the circle with the ankle held at the riding pose
            u = np.array([math.cos(t), -math.sin(t)]) * sgn
            hk = _leg_ik2(side, CRANK_C + CRANK_R * u, hk)
            q = dict(Q0)
            q[side + '_hip_pitch_joint'], q[side + '_knee_joint'] = hk
            fp0.append(_clip_and_pitch(q, side)[2])
        for b in range(N_B):
            w = b / (N_B - 1)
            g = [Q0[side + '_hip_pitch_joint'], Q0[side + '_knee_joint'], Q0[side + '_ankle_pitch_joint']]
            for i, t in enumerate(_TH):
                u = np.array([math.cos(t), -math.sin(t)]) * sgn
                fp = (1 - w) * fp0[i] + w * FOOT_PITCH
                g = _leg_ik3(side, CRANK_C + CRANK_R * u, fp, g)
                LEG_TABS[b, i, col:col + 3] = g
                LEG_TABS[b, i, 6 + (0 if side == 'right' else 4):10 + (0 if side == 'right' else 4)] = \
                    _leg_jinv(side, g).ravel()
    LEG_TABS[:, N_TH] = LEG_TABS[:, 0]


_build_leg_tables()


def _leg_interp(theta, blend):
    x = (theta % (2 * math.pi)) / (2 * math.pi) * N_TH
    i = int(x)
    f = x - i
    if i >= N_TH:
        i, f = N_TH - 1, 1.0
    bx = min(max(blend, 0.0), 1.0) * (N_B - 1)
    bi = min(int(bx), N_B - 2)
    bf = bx - bi
    a = LEG_TABS[bi, i] * (1 - f) + LEG_TABS[bi, i + 1] * f
    c = LEG_TABS[bi + 1, i] * (1 - f) + LEG_TABS[bi + 1, i + 1] * f
    return a * (1 - bf) + c * bf


def leg_targets(theta_r, theta_l=None, shift=(0.0, 0.0), blend=1.0):
    """Hip pitch / knee / ankle pitch targets putting the right clip at crank angle theta_r and
    the left at theta_l (angles in the pelvis frame), crank centre moved by `shift` (x, z)."""
    r = _leg_interp(theta_r, blend)
    l = r if theta_l is None else _leg_interp(theta_l, blend)
    s = np.asarray(shift)
    dr = r[6:10].reshape(2, 2) @ s
    dl = l[10:14].reshape(2, 2) @ s
    return {'right_hip_pitch_joint': r[0] + dr[0], 'right_knee_joint': r[1] + dr[1],
            'right_ankle_pitch_joint': r[2],
            'left_hip_pitch_joint': l[3] + dl[0], 'left_knee_joint': l[4] + dl[1],
            'left_ankle_pitch_joint': l[5]}


def clip_points(joints):
    """Clip points (pelvis frame) of both feet from measured joint angles."""
    q = {n: joints[n][0] for n in joints}
    return _ankle(q, 'left'), _ankle(q, 'right')


# ----------------------------------------------------------------------------------------------
# steering kinematics
# ----------------------------------------------------------------------------------------------
STEER_TILT = 0.24      # steering axis tilt from vertical (top back), fitted to attempts 1-2
STEER_OFFSET = 0.036   # axis this far in front of the grip midpoint, fitted
ARMJ = {s: [s + '_shoulder_pitch_joint', s + '_shoulder_roll_joint', s + '_shoulder_yaw_joint',
            s + '_elbow_joint'] for s in ('left', 'right')}

_HL0 = K.hand_pos(Q0, 'left')[0]
_HR0 = K.hand_pos(Q0, 'right')[0]
_AX = np.array([-math.sin(STEER_TILT), 0.0, math.cos(STEER_TILT)])
_M = 0.5 * (_HL0 + _HR0) + np.array([STEER_OFFSET, 0, 0])


def _arm_ik(side, target, guess):
    q = dict(Q0)
    names = ARMJ[side]
    for n, g in zip(names, guess):
        q[n] = g
    for _ in range(40):
        p = K.hand_pos(q, side)[0]
        err = target - p
        J = np.zeros((3, 4))
        for j, n in enumerate(names):
            qq = dict(q)
            qq[n] += 1e-6
            J[:, j] = (K.hand_pos(qq, side)[0] - p) / 1e-6
        dq0 = np.array([Q0[n] - q[n] for n in names])
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(3))
        dq = Jp @ err + (np.eye(4) - Jp @ J) @ dq0 * 0.5
        for j, n in enumerate(names):
            q[n] += dq[j]
        if err @ err < 1e-14 and dq @ dq < 1e-14:
            break
    return [q[n] for n in names]


D_MAX = 0.65
N_D = 67
_DG = np.linspace(-D_MAX, D_MAX, N_D)
ARM_TAB = np.zeros((N_D, 8))
_mid = N_D // 2
for _rng in (range(_mid, N_D), range(_mid, -1, -1)):
    _gl = [Q0[n] for n in ARMJ['left']]
    _gr = [Q0[n] for n in ARMJ['right']]
    for _i in _rng:
        _R = K._axis_rot(_AX, -_DG[_i])
        _gl = _arm_ik('left', _M + _R @ (_HL0 - _M), _gl)
        _gr = _arm_ik('right', _M + _R @ (_HR0 - _M), _gr)
        ARM_TAB[_i] = _gl + _gr
_ARM_NAMES = ARMJ['left'] + ARMJ['right']


def _arm_jpinv(side, q4):
    """Pseudo-inverse (4x3) of d(hand position)/d(shoulder pitch, roll, yaw, elbow)."""
    q = dict(Q0)
    names = ARMJ[side]
    for n, g in zip(names, q4):
        q[n] = g
    p = K.hand_pos(q, side)[0]
    J = np.zeros((3, 4))
    for j, n in enumerate(names):
        qq = dict(q)
        qq[n] += 1e-6
        J[:, j] = (K.hand_pos(qq, side)[0] - p) / 1e-6
    return J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(3))


ARM_JP = {'left': np.zeros((N_D, 4, 3)), 'right': np.zeros((N_D, 4, 3))}
for _i in range(N_D):
    ARM_JP['left'][_i] = _arm_jpinv('left', ARM_TAB[_i, :4])
    ARM_JP['right'][_i] = _arm_jpinv('right', ARM_TAB[_i, 4:])


def _dindex(delta):
    x = (min(max(delta, -D_MAX), D_MAX) + D_MAX) / (2 * D_MAX) * (N_D - 1)
    i = min(int(x), N_D - 2)
    return i, x - i


def arm_targets(delta):
    i, f = _dindex(delta)
    r = ARM_TAB[i] * (1 - f) + ARM_TAB[i + 1] * f
    return dict(zip(_ARM_NAMES, r))


def arm_jpinv(delta, side):
    i, f = _dindex(delta)
    return ARM_JP[side][i] * (1 - f) + ARM_JP[side][i + 1] * f


# arm joints sag this much (measured - target) under their own weight with the hand free
# (attempt 2, 8-9 s); aim that much higher so the servo, not the grip, carries the arm
GCOMP = {'left': -np.array([0.0055, -0.0050, -0.0039, 0.0081]),
         'right': -np.array([0.0038, 0.0049, 0.0015, 0.0072])}


def grip_model(delta, side):
    """Where the grip is (pelvis frame, nominal seat pose) with the bar turned to delta."""
    R = K._axis_rot(_AX, -delta)
    h0 = _HL0 if side == 'left' else _HR0
    return _M + R @ (h0 - _M)


def grip_expected(delta, side, pose):
    """grip_model moved into the current pelvis frame, given the pelvis pose against the bike
    as seen through the cranks: pose = (crank-centre shift (x, z), crank-angle offset)."""
    p = grip_model(delta, side)
    shift, off = pose
    c, s = math.cos(off), math.sin(off)
    vx, vz = p[0] - CRANK_C[0], p[2] - CRANK_C[1]
    return np.array([CRANK_C[0] + shift[0] + c * vx + s * vz, p[1],
                     CRANK_C[1] + shift[1] - s * vx + c * vz])


def hand_fk(joints, side):
    q = {n: joints[n][0] for n in joints}
    return K.hand_pos(q, side)[0]


# ----------------------------------------------------------------------------------------------
# course and path
# ----------------------------------------------------------------------------------------------
GATES = [(10.0, 2.5), (20.0, -2.5), (30.0, 2.5), (40.0, 0.0)]   # x ahead, y LEFT
# the bike cuts ~0.25 m inside each gate turn (attempts 13, 17); aim that much wide so it
# crosses near the centre and keeps its distance from the inside post
GATE_AMP = 2.7
PATH_PTS = [(0.0, 0.0), (10.0, GATE_AMP), (20.0, -GATE_AMP), (30.0, GATE_AMP), (40.0, 0.0), (60.0, 0.0)]


def path_eval(x):
    """y, dy/dx, d2y/dx2 of the cosine-blended path (zero slope at each gate)."""
    if x <= PATH_PTS[0][0]:
        return PATH_PTS[0][1], 0.0, 0.0
    for (x0, y0), (x1, y1) in zip(PATH_PTS[:-1], PATH_PTS[1:]):
        if x <= x1:
            L = x1 - x0
            s = math.pi * (x - x0) / L
            dy = y1 - y0
            return (y0 + dy * (1 - math.cos(s)) / 2, dy * math.sin(s) * math.pi / (2 * L),
                    dy * math.cos(s) * (math.pi / L) ** 2 / 2)
    return PATH_PTS[-1][1], 0.0, 0.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ----------------------------------------------------------------------------------------------
# controller
# ----------------------------------------------------------------------------------------------
G = 9.81
V_DES = 2.5
R_WHEEL = 0.36                # steady speed ~= 2 * R_WHEEL * mean crank rate (attempts 3-4)
STEER_RATE = 2.0              # rad/s, most the steer command may change
STEER_MAX = 0.55              # rad; at 2.5 m/s this can still right a ~0.37 rad lean
TEST_HOOKS = False             # must be False when submitted
POST_MAX = 0.008               # m, most the arms push the body back towards the riding pose
HOFF_MAX = 0.03                # m, most the learned grip offset may absorb (8 kg backpack: ~1.4 cm)
CSHIFT_MAX = 0.06             # m, most the crank centre may seem to move in the pelvis frame
COFF_MAX = 0.2                # rad, most the pelvis may seem pitched against the bike
FOLLOW = 0.85                 # how much of a quick body-vs-bar shift the arms give way to
FOLLOW_MAX = 0.04             # m, most of such a shift the arms follow
PHIREF_RATE = 0.3             # rad/s, most the reference lean may change
W_MAX = 5.0                   # cadence cap, rad/s
W_RAMP = 2.5                  # cadence ramp at the start, rad/s^2
LAG_MAX = 0.40                # most the crank reference may run ahead of the cranks, rad
T_LOOK = 0.04                 # aim the legs near the end of the next 50 ms
BLEND_T = 1.2                 # s to blend the feet from the riding pose to FOOT_PITCH
KP0, KD0 = 2.5, 0.35          # lean -> steer gains at 3 m/s
W_EST = 0.9                   # wheelbase guess for steady-turn feed-forward
K_YAW = 1.05                  # yaw rate = -K_YAW * v * tan(steer)   (fitted, attempt 1)
NAV_K1, NAV_K2 = 0.07, 0.45   # lateral / heading error -> curvature
PHI_REF_MAX = 0.35

S = {'init': False}


def _log(*a):
    print(*a, flush=True)


def _u(a):
    return math.cos(a), math.sin(a)


def _switch_heading(psi_guess, g_old, d_old, b_old, g_new, d_new, b_new, v, w, dt):
    """Heading that makes the last sighting of the old gate and the first of the new one agree."""
    def f(psi):
        psi0 = psi - w * dt
        c0, s0 = _u(psi0 - b_old)
        c1, s1 = _u(psi - b_new)
        cm, sm = _u(psi - 0.5 * w * dt)
        ex = (g_new[0] - d_new * c1) - (g_old[0] - d_old * c0 + v * dt * cm)
        ey = (g_new[1] - d_new * s1) - (g_old[1] - d_old * s0 + v * dt * sm)
        return ex * ex + ey * ey
    best, bv = psi_guess, f(psi_guess)
    for k in range(-60, 61):
        p = psi_guess + k * 0.01
        fv = f(p)
        if fv < bv:
            best, bv = p, fv
    h = 0.005
    for _ in range(25):
        a, b = f(best - h), f(best + h)
        if a < bv:
            best, bv = best - h, a
        elif b < bv:
            best, bv = best + h, b
        else:
            h *= 0.5
    return best, math.sqrt(bv)


def control(state):
    """Never let an exception stop the rider: fall back to the last good answer."""
    try:
        out = _control(state)
        S['last_out'] = out
        return out
    except Exception as e:  # noqa: BLE001
        _log(f'# control error at {state.get("time")}: {type(e).__name__}: {e}')
        return S.get('last_out', {})


def _control(state):
    t0 = time.perf_counter()
    t = state['time']
    v = max(state['speed'], 0.3)
    phi = state['lean']
    dphi = state['lean_rate']
    steer = state['steer']
    th = state['crank_angle']
    cad = state['cadence']
    beta = state['waypoint_bearing']
    dist = state['waypoint_distance']
    gi = min(state['gates_passed'], len(GATES) - 1)

    if not S['init']:
        S.update(init=True, psi=0.0, t_prev=t, beta_prev=beta, d_prev=dist, gi_prev=gi,
                 vint=0.0, dcmd=0.0, phiref=0.0, thref=th, cshift=np.zeros(2), coff=0.0,
                 loose_t=0.0, sint=0.0,
                 hoff={'left': np.zeros(3), 'right': np.zeros(3)},
                 hbias={'left': np.zeros(4), 'right': np.zeros(4)},
                 loose_h={'left': 0.0, 'right': 0.0}, grip_t={'left': 0.0, 'right': 0.0},
                 hfast={'left': np.zeros(3), 'right': np.zeros(3)},
                 hslow={'left': np.zeros(3), 'right': np.zeros(3)},
                 bias={n: 0.0 for n in ('left_hip_pitch_joint', 'left_knee_joint',
                                        'right_hip_pitch_joint', 'right_knee_joint')})
        _log('t,v,phi,dphi,steer,dcmd,phiref,th,cad,lead,x,y,psi,ey,epsi,wcmd,csx,csz,coff,ms')

    dt = max(t - S['t_prev'], 1e-3)
    # ---- heading: integrate kinematic yaw rate; re-solve at each gate switch
    w = -K_YAW * v * math.tan(steer)
    S['psi'] = S['psi'] + w * dt
    if gi != S['gi_prev'] and gi > S['gi_prev']:
        psi_sw, res = _switch_heading(S['psi'], GATES[S['gi_prev']], S['d_prev'], S['beta_prev'],
                                      GATES[gi], dist, beta, v, w, dt)
        _log(f'# gate switch {S["gi_prev"]}->{gi} at {t:.2f}: psi {S["psi"]:.4f} -> {psi_sw:.4f} (res {res:.3f})')
        if res < 0.3:
            S['psi'] = psi_sw
    psi = S['psi']
    gx, gy = GATES[gi]
    lam = psi - beta
    x = gx - dist * math.cos(lam)
    y = gy - dist * math.sin(lam)
    S.update(t_prev=t, beta_prev=beta, d_prev=dist, gi_prev=gi)

    # ---- path tracking -> reference lean
    yp, dyp, _ = path_eval(x)
    psip = math.atan(dyp)
    ey = (y - yp) * math.cos(psip)
    epsi = wrap(psi - psip)
    xa = x + v * 0.5
    _, dya, d2ya = path_eval(xa)
    kap_p = d2ya / (1 + dya * dya) ** 1.5
    kap = kap_p - NAV_K1 * ey - NAV_K2 * epsi
    phi_ref = -math.atan(v * v * kap / G)
    phi_ref = max(-PHI_REF_MAX, min(PHI_REF_MAX, phi_ref))
    ramp = min(1.0, t / 1.0)
    phi_ref *= ramp
    # the path's curvature steps at the gates / finish; don't pass steps on to the arms
    phi_ref = max(S['phiref'] - PHIREF_RATE * dt, min(S['phiref'] + PHIREF_RATE * dt, phi_ref))
    S['phiref'] = phi_ref

    # ---- balance: steer into the lean
    sc = 3.0 / max(v, 1.5)
    kp = KP0 * sc * sc
    kd = KD0 * sc
    g_ss = G * W_EST / (max(v, 1.5) ** 2 * 0.95)
    dcmd = g_ss * phi_ref + kp * (phi - phi_ref) + kd * dphi
    dcmd = max(-STEER_MAX, min(STEER_MAX, dcmd))
    # fast bar moves make the arms pull the hands off the grips (100 N): limit the steer rate
    dcmd = max(S['dcmd'] - STEER_RATE * dt, min(S['dcmd'] + STEER_RATE * dt, dcmd))

    S['dcmd'] = dcmd

    # ---- where the bike is relative to the pelvis.  The pelvis shifts and pitches on the
    # saddle (a shove, or slumping forward with a hand off: 0.12 rad, 4 cm in attempt 20);
    # the clipped feet sit on the crank circle, so their positions give the crank centre and the
    # crank angle as seen from the pelvis.
    th = state['crank_angle']
    thu = _unwrap(th)
    feet = state['feet_clipped']
    both = feet['left'] and feet['right']
    cl, cr = clip_points(state['joints'])
    if both:
        mid = 0.5 * (cl + cr)
        d = cr - cl
        ang = math.atan2(-d[2], d[0])
        a = 0.25
        S['cshift'] = (1 - a) * S['cshift'] + a * np.clip(mid[[0, 2]] - CRANK_C, -CSHIFT_MAX, CSHIFT_MAX)
        S['coff'] = (1 - a) * S['coff'] + a * max(-COFF_MAX, min(COFF_MAX, wrap(ang - th)))
    elif feet['left'] or feet['right']:
        on = 'left' if feet['left'] else 'right'
        pc = (cl if on == 'left' else cr)[[0, 2]]
        ang = th + S['coff']
        u = np.array([math.cos(ang), -math.sin(ang)]) * (1.0 if on == 'right' else -1.0)
        centre = pc - CRANK_R * u
        S['cshift'] = 0.5 * S['cshift'] + 0.5 * np.clip(centre - CRANK_C, -CSHIFT_MAX, CSHIFT_MAX)
    pose = (S['cshift'], S['coff'])

    # ---- arms
    grips = state['grips']
    both_hands = grips['left'] and grips['right']
    # with a hand off, one arm alone lets the bar wander: push back on the steer error a bit
    d_arm = dcmd if both_hands else max(-D_MAX, min(D_MAX, dcmd + 0.3 * (dcmd - steer)))
    targets = arm_targets(d_arm)
    for side in ('left', 'right'):
        names = ARMJ[side]
        jp = arm_jpinv(d_arm, side)
        model_cmd = grip_model(d_arm, side)
        if grips[side]:
            # learn where this grip really is relative to the model; aiming the arm there keeps
            # the standing pull on the grip low (it lets go at ~100 N)
            hand = hand_fk(state['joints'], side)
            rel = hand - grip_model(steer, side)
            if S['grip_t'][side] > 0.3 or t < 0.3:
                S['hoff'][side] = np.clip(0.97 * S['hoff'][side] + 0.03 * rel, -HOFF_MAX, HOFF_MAX)
            # and follow most of any shift of the body against the bar (a shove slides the robot
            # 1-2 cm on the saddle in 0.1 s; stiff arms then tear a hand off its grip).  What is
            # not followed (15 %, and anything past FOLLOW_MAX) still holds the body up.
            fast = np.clip(rel - S['hoff'][side], -FOLLOW_MAX, FOLLOW_MAX)
            pred = fast + 0.5 * (fast - S['hfast'][side]) if S['grip_t'][side] > 0.1 else fast
            S['hfast'][side] = fast
            S['grip_t'][side] += dt
            S['loose_h'][side] = 0.0
            S['hbias'][side] *= 0.7
            goal = model_cmd + S['hoff'][side] + FOLLOW * np.clip(pred, -FOLLOW_MAX, FOLLOW_MAX)
        else:
            # loose hand: hold still a moment, rise above where the grip will be at the
            # commanded steer, then come down onto it from above.  Reaching straight for the
            # grip pushes the bar round and runs the steering away (attempts 6-8).
            S['grip_t'][side] = 0.0
            S['loose_h'][side] += dt
            lt = S['loose_h'][side]
            hand = hand_fk(state['joints'], side)
            grip = grip_expected(d_arm, side, pose) + S['hoff'][side]
            if lt < 0.15:
                goal = hand
            else:
                horiz = math.hypot(*(hand - grip)[:2])
                lift = 0.04 if (horiz > 0.012 or lt < 0.4) else 0.0
                goal = grip + np.array([0.0, 0.0, lift])
                S['hbias'][side] = np.clip(S['hbias'][side] + 0.35 * jp @ (goal - hand), -0.2, 0.2)
        corr = jp @ (goal - model_cmd) + GCOMP[side]
        for k, n in enumerate(names):
            targets[n] += S['hbias'][side][k] + corr[k]

    # ---- pedalling: a crank-angle reference advancing at the cadence that gives V_DES through
    # the chain; the legs track it, so the chain (not an on/off push) sets the speed.
    ev = V_DES - state['speed']
    if t > 3.0:
        S['vint'] = max(-0.3, min(0.3, S['vint'] + 0.1 * ev * dt))
    w_cmd = (V_DES + 0.3 * max(ev, 0.0) + S['vint']) / (2 * R_WHEEL)
    w_cmd = max(0.0, min(W_MAX, w_cmd, W_RAMP * t))
    away = None
    if both:
        S['thref'] += w_cmd * dt
        S['thref'] = max(thu - 0.05, min(thu + LAG_MAX, S['thref']))
        tgt = S['thref'] + w_cmd * T_LOOK
        S['loose_t'] = 0.0
    else:
        # a foot is loose: hold the cranks still at the angle they had when it came off (so the
        # clipped leg props the body up and the loose foot's pedal stays put), and put the loose
        # foot back on its pedal (located from the clipped foot above)
        if 'hold_th' not in S:
            S['hold_th'] = thu
        S['thref'] = S['hold_th']
        tgt = S['hold_th']
        S['loose_t'] += dt
        # if it has not clipped back in after a while, lift it clear and bring it back
        ph = (S['loose_t'] - 0.7) % 0.9 if S['loose_t'] > 0.7 else -1.0
        if 0.0 <= ph < 0.3:
            away = 0.12
    lead = tgt - thu
    off = S['coff']
    legs = leg_targets(tgt + off, tgt + off, S['cshift'], min(1.0, t / BLEND_T))
    for side in ('left', 'right'):
        names = (side + '_hip_pitch_joint', side + '_knee_joint', side + '_ankle_pitch_joint')
        if not feet[side]:
            if S['loose_t'] < 0.2:
                # just came off: keep the leg where it is so it doesn't kick the crank about
                if 'hold_leg' not in S or S['hold_leg'][0] != side:
                    S['hold_leg'] = (side, {n: state['joints'][n][0] for n in names})
                for n in names:
                    legs[n] = S['hold_leg'][1][n]
                    S['bias'][n] = 0.0
            else:
                # integral correction so a loose foot actually reaches its pedal despite its weight
                for n in names[:2]:
                    S['bias'][n] = max(-0.15, min(0.15, S['bias'][n] + 0.4 * (legs[n] - state['joints'][n][0])))
            if away is not None:
                n = side + '_hip_roll_joint'
                targets[n] = Q0[n] + (away if side == 'left' else -away)
            else:
                targets[side + '_hip_roll_joint'] = Q0[side + '_hip_roll_joint']
        else:
            for n in names[:2]:
                S['bias'][n] *= 0.8
            targets[side + '_hip_roll_joint'] = Q0[side + '_hip_roll_joint']
    if both:
        S.pop('hold_leg', None)
        S.pop('hold_th', None)
    for n in legs:
        legs[n] += S['bias'].get(n, 0.0)
    targets.update(legs)

    if TEST_HOOKS:   # practice only: knock a hand and a foot loose to exercise the recovery
        if 4.5 <= t < 4.6 and grips['left'] and 'hook_hand' not in S:
            hi = arm_targets(d_arm)
            dq = arm_jpinv(d_arm, 'left') @ np.array([0.0, 0.04, 0.0])
            for k, n in enumerate(ARMJ['left']):
                targets[n] = hi[n] + dq[k]
        if t >= 4.5 and not grips['left']:
            S['hook_hand'] = True
        if 10.0 <= t < 10.2 and feet['right'] and 'hook_off' not in S:
            targets['right_hip_yaw_joint'] = Q0['right_hip_yaw_joint'] + 0.35
        elif t >= 10.0:
            S.setdefault('hook_off', t)
            fade = max(0.0, 1.0 - (t - S['hook_off']) / 0.5)
            targets['right_hip_yaw_joint'] = Q0['right_hip_yaw_joint'] + 0.35 * fade

    ms = (time.perf_counter() - t0) * 1000
    cs = S['cshift']
    _log(f'{t:.2f},{state["speed"]:.3f},{phi:.4f},{dphi:.4f},{steer:.4f},{dcmd:.4f},{phi_ref:.4f},'
         f'{th:.3f},{cad:.3f},{lead:.3f},{x:.3f},{y:.3f},{psi:.4f},{ey:.3f},{epsi:.4f},'
         f'{w_cmd:.3f},{cs[0]:.4f},{cs[1]:.4f},{off:.4f},{ms:.2f}')
    return {'targets': targets}


def _unwrap(th):
    """Continuous crank angle from the wrapped one."""
    if 'th_last' not in S:
        S['th_last'] = th
        S['th_turns'] = 0.0
    d = th - S['th_last']
    if d < -math.pi:
        S['th_turns'] += 2 * math.pi
    elif d > math.pi:
        S['th_turns'] -= 2 * math.pi
    S['th_last'] = th
    return th + S['th_turns']


# the per-step code makes no reference cycles; keep the collector from pausing a step
gc.collect()
gc.freeze()
gc.disable()
