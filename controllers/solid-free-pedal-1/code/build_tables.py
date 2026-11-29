"""Precompute IK tables for steering (arms) and pedaling (legs). Writes tables.npz."""
import sys, os, json
import numpy as np
from scipy.optimize import least_squares, brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g1kin as K

PARAMS_FILE = os.path.join(HERE, 'geom_params.json')
DEFAULT_PARAMS = {
    "steer_tilt": 0.35,          # steering axis tilt back from vertical (rad)
    "steer_axis_dx": 0.0,        # axis offset (m) forward of grip midpoint (bar is behind axis if >0)
    "hand_offset": [0.06, 0.0, 0.0],
    "foot_fx": 0.05,             # pedal point in foot (ankle roll) frame
    "foot_fz": None,             # if None, solved so cranks are level at start
    "ankle_target": 0.03,
}


def load_params():
    p = dict(DEFAULT_PARAMS)
    if os.path.exists(PARAMS_FILE):
        p.update(json.load(open(PARAMS_FILE)))
    return p


S0 = json.load(open(os.path.join(HERE, 'state_example.json')))
Q0 = {k: v[0] for k, v in S0['joints'].items()}

ARM_J = {side: [f'{side}_shoulder_pitch_joint', f'{side}_shoulder_roll_joint', f'{side}_shoulder_yaw_joint',
                f'{side}_elbow_joint', f'{side}_wrist_roll_joint', f'{side}_wrist_pitch_joint',
                f'{side}_wrist_yaw_joint'] for side in ('left', 'right')}
LIM = {
    'shoulder_pitch': (-3.089, 2.670), 'elbow': (-1.047, 2.094), 'wrist_roll': (-1.972, 1.972),
    'wrist_pitch': (-1.614, 1.614), 'wrist_yaw': (-1.614, 1.614), 'shoulder_yaw': (-2.618, 2.618),
}


def axis_rot(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx


def steer_table(P, deltas):
    off = P['hand_offset']
    pL0, RL0 = K.hand_point('left', Q0, off)
    pR0, RR0 = K.hand_point('right', Q0, off)
    M = (pL0 + pR0) / 2 + np.array([P['steer_axis_dx'], 0, 0])
    lam = P['steer_tilt']
    a = np.array([-np.sin(lam), 0, np.cos(lam)])
    out = {}
    for side, p0, R0 in (('left', pL0, RL0), ('right', pR0, RR0)):
        names = ARM_J[side]
        x0 = np.array([Q0[n] for n in names])
        sols = {}
        # continuation from 0 outward both ways
        for direction in (1, -1):
            x = x0.copy()
            ds = [d for d in deltas if (d >= 0 if direction > 0 else d < 0)]
            ds = sorted(ds, key=abs)
            for d in ds:
                Rot = axis_rot(a, -d)   # positive steer = right = clockwise from above
                pt = M + Rot @ (p0 - M)
                Rt = Rot @ R0
                def res(x):
                    q = dict(Q0); q.update(dict(zip(names, x)))
                    p, R = K.hand_point(side, q, off)
                    r1 = (p - pt) * 100.0          # 1 cm -> 1
                    r2 = (R[:, 2] - Rt[:, 2]) * 5.0  # bar axis direction
                    r3 = (R[:, 0] - Rt[:, 0]) * 0.3  # weak: hand roll about bar
                    r4 = (x - x0) * 0.05
                    return np.concatenate([r1, r2, r3, r4])
                sol = least_squares(res, x, method='lm', xtol=1e-12, ftol=1e-12)
                x = sol.x
                q = dict(Q0); q.update(dict(zip(names, x)))
                p, R = K.hand_point(side, q, off)
                sols[d] = (x.copy(), np.linalg.norm(p - pt), np.linalg.norm(R[:, 2] - Rt[:, 2]))
        out[side] = sols
    tab = np.zeros((len(deltas), 14))
    err = np.zeros((len(deltas), 4))
    for i, d in enumerate(deltas):
        tab[i, :7] = out['left'][d][0]
        tab[i, 7:] = out['right'][d][0]
        err[i] = [out['left'][d][1], out['left'][d][2], out['right'][d][1], out['right'][d][2]]
    return tab, err


def pedal_geom(P):
    fx = P['foot_fx']
    def lvl(fz):
        pl, _ = K.foot_point('left', Q0, (fx, 0, fz)); pr, _ = K.foot_point('right', Q0, (fx, 0, fz))
        return pr[2] - pl[2]
    fz = P['foot_fz'] if P.get('foot_fz') is not None else brentq(lvl, -0.25, 0.15)
    off = (fx, 0, fz)
    pl, _ = K.foot_point('left', Q0, off); pr, _ = K.foot_point('right', Q0, off)
    if 'crank_cx' in P:
        C = np.array([P['crank_cx'], 0, P['crank_cz']]); Rc = P['crank_r']
    else:
        C = (pl + pr) / 2; Rc = np.linalg.norm((pr - pl)[[0, 2]]) / 2
    return off, C, Rc


LEG_J = {side: [f'{side}_hip_pitch_joint', f'{side}_hip_roll_joint', f'{side}_hip_yaw_joint',
                 f'{side}_knee_joint', f'{side}_ankle_roll_joint'] for side in ('left', 'right')}


def pedal_table(P, thetas):
    """6-dof leg IK: foot pedal point on the crank circle at its start lateral position, foot square
    on the pedal axle (foot y-axis along bike y), ankle pitch fixed. Columns: left 5 then right 5
    in LEG_J order."""
    off, C, Rc = pedal_geom(P)
    ank = P['ankle_target']
    tab = np.zeros((len(thetas), 10))
    err = np.zeros((len(thetas), 2))
    for j, side in enumerate(('left', 'right')):
        sgn = 1.0 if side == 'right' else -1.0
        names = LEG_J[side]
        x0 = np.array([Q0[n] for n in names])
        p0, _ = K.foot_point(side, Q0, off)
        y0 = p0[1]
        x = x0.copy()
        for i, th in enumerate(thetas):
            tgt = np.array([C[0] + sgn * Rc * np.cos(th), y0, C[2] - sgn * Rc * np.sin(th)])
            def res(x):
                q = dict(Q0); q.update(dict(zip(names, x)))
                q[f'{side}_ankle_pitch_joint'] = ank
                p, R = K.foot_point(side, q, off)
                return np.concatenate([(p - tgt) * 100.0, [R[0, 1] * 3.0, R[2, 1] * 3.0], (x - x0) * 1e-3])
            sol = least_squares(res, x, method='lm', xtol=1e-12, ftol=1e-12)
            x = sol.x
            tab[i, 5 * j:5 * j + 5] = x
            err[i, j] = np.linalg.norm(sol.fun[:5])
    return tab, err, off, C, Rc


def arm_pinv(P):
    """Per arm: 4x3 map from a small hand displacement (pelvis frame) to shoulder/elbow joint
    changes, at the start pose (wrists held)."""
    off = P['hand_offset']
    out = []
    for side in ('left', 'right'):
        names = ARM_J[side][:4]
        p0, _ = K.hand_point(side, Q0, off)
        J = np.zeros((3, 4))
        for k, n in enumerate(names):
            q = dict(Q0); q[n] += 1e-5
            p, _ = K.hand_point(side, q, off)
            J[:, k] = (p - p0) / 1e-5
        lam = 1e-4
        out.append(J.T @ np.linalg.inv(J @ J.T + lam * np.eye(3)))
    return np.stack(out)   # (2, 4, 3)


def build():
    P = load_params()
    deltas = np.round(np.arange(-0.80, 0.8001, 0.02), 4)
    stab, serr = steer_table(P, list(deltas))
    thetas = np.linspace(0, 2 * np.pi, 181)
    ptab, perr, off, C, Rc = pedal_table(P, thetas)
    np.savez(os.path.join(HERE, 'tables.npz'), deltas=deltas, steer=stab, steer_err=serr,
             thetas=thetas, pedal=ptab, pedal_err=perr, foot_off=np.array(off), crank_c=C, crank_r=Rc,
             ankle=P['ankle_target'], arm_pinv=arm_pinv(P))
    return deltas, stab, serr, thetas, ptab, perr, off, C, Rc


if __name__ == '__main__':
    import time
    t = time.time()
    deltas, stab, serr, thetas, ptab, perr, off, C, Rc = build()
    print('built in', time.time() - t)
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print('steer max pos err (m)', serr[:, [0, 2]].max(), 'max axis err', serr[:, [1, 3]].max())
    for d in [-0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6]:
        i = int(np.argmin(abs(deltas - d)))
        print(f'{deltas[i]:+.2f}', stab[i], serr[i])
    print('pedal: off', off, 'C', C, 'R', Rc, 'max err', perr.max())
    print('pedal cols:', LEG_J['left'] + LEG_J['right'])
    for th in [0, 45, 90, 135, 180, 225, 270, 315]:
        i = int(np.argmin(abs(thetas - np.radians(th))))
        print(th, ptab[i])
