"""Bike-riding controller for the G1.

- Pedalling: legs follow the crank circle (IK on the robot's own leg geometry). The commanded
  crank phase advances at the cadence that matches the wheel at the target speed, but is kept
  within [0, LEAD_MAX] ahead of the measured crank, so the drive is smooth and bounded.
- Balance: steer toward the lean (lean + lean-rate feedback), steering through the arms
  (arm IK for the grip positions of a turned bar, steering axis fitted from logs).
- Navigation: pose estimate (dead reckoning + range/bearing to the known gate) and a
  path follower that turns curvature into a desired lean.
"""
import os
import sys
import json
import time
import math

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kin  # noqa: E402
import nav  # noqa: E402

# ----------------------------------------------------------------------------- start pose
Q0 = {
    'left_hip_pitch_joint': -0.789, 'left_hip_roll_joint': -0.009, 'left_hip_yaw_joint': -0.022,
    'left_knee_joint': 1.733, 'left_ankle_pitch_joint': 0.064, 'left_ankle_roll_joint': -0.024,
    'right_hip_pitch_joint': -1.183, 'right_hip_roll_joint': 0.002, 'right_hip_yaw_joint': 0.018,
    'right_knee_joint': 1.492, 'right_ankle_pitch_joint': 0.002, 'right_ankle_roll_joint': 0.018,
    'waist_yaw_joint': 0.0, 'waist_roll_joint': 0.0, 'waist_pitch_joint': 0.25,
    'left_shoulder_pitch_joint': 0.269, 'left_shoulder_roll_joint': 0.345, 'left_shoulder_yaw_joint': 0.237,
    'left_elbow_joint': -0.675, 'left_wrist_roll_joint': 1.116, 'left_wrist_pitch_joint': -0.023,
    'left_wrist_yaw_joint': 0.053,
    'right_shoulder_pitch_joint': 0.269, 'right_shoulder_roll_joint': -0.345, 'right_shoulder_yaw_joint': -0.237,
    'right_elbow_joint': -0.675, 'right_wrist_roll_joint': -1.116, 'right_wrist_pitch_joint': -0.023,
    'right_wrist_yaw_joint': -0.053,
}
_ex = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'state_example.json')
try:
    with open(_ex) as f:
        _s = json.load(f)
    Q0 = {k: float(v[0]) for k, v in _s['joints'].items()}
except Exception:
    pass

DT = 0.05
TWO_PI = 2 * math.pi
G_ACC = 9.81


def wrap_pi(a):
    return (a + math.pi) % TWO_PI - math.pi


# ----------------------------------------------------------------------------- geometry
# fitted from ride logs (foot point on the pedal circle; grip motion vs steer)
FOOT_OFF = (0.0463, 0.0, -0.0406)    # pedal point on the foot (ankle-roll frame)
BB = np.array([0.1082, -0.5839])     # crank centre, pelvis frame (x fwd, z up)
R_CRANK = 0.1388
HAND_OFF = (0.07, 0.0, 0.0)          # grip point on the hand (wrist-yaw frame)
AXIS_X, AXIS_Z = 0.315, 0.174        # steering axis passes here (pelvis frame, y = 0)
HEAD_TILT = 0.245                    # steering axis tilt back from vertical
# grips seen from the pelvis move when the robot rolls / pitches on the saddle:
# d(grip)/d[body roll rel. bike, body pitch rel. bike]  (m/rad), fitted from ride logs
# (the pitch terms did not carry over between rides with and without a backpack: unused)
GRIP_BODY = {'left': np.array([[0.233, 0.0], [0.357, 0.0], [-0.122, 0.0]]),
             'right': np.array([[-0.219, 0.0], [0.359, 0.0], [0.135, 0.0]])}
R_WHEEL = 0.325                      # m; 1 crank turn = 2 wheel turns

# ----------------------------------------------------------------------------- leg table
# Full IK: foot point on the pedal circle at constant lateral position, foot yaw = roll = 0
# (as clipped at the start), pitch free (the pedal turns on its axle), ankle pitch held at 0.
N_LEG = 72
FOOT_Y = 0.125
_leg_q = dict(Q0)
_leg_q['left_ankle_pitch_joint'] = 0.0
_leg_q['right_ankle_pitch_joint'] = 0.0
LEG_NAMES = {s: [s + '_' + n for n in kin.LEG_IK5] for s in ('left', 'right')}
LEG_TAB = {'left': np.zeros((N_LEG + 1, 5)), 'right': np.zeros((N_LEG + 1, 5))}
for _side, _y in (('left', FOOT_Y), ('right', -FOOT_Y)):
    _qs = dict(_leg_q)
    for _i in range(N_LEG + 1):
        _ph = TWO_PI * _i / N_LEG          # this pedal's own angle (0 = forward, pi/2 = bottom)
        _tgt = (BB[0] + R_CRANK * math.cos(_ph), _y, BB[1] - R_CRANK * math.sin(_ph))
        _sol, _err = kin.leg_ik5(_side, _tgt, _qs, FOOT_OFF)
        _qs.update(_sol)
        LEG_TAB[_side][_i] = [_sol[n] for n in LEG_NAMES[_side]]


def leg_targets(side, pedal_angle):
    u = (pedal_angle % TWO_PI) / TWO_PI * N_LEG
    i = min(int(u), N_LEG - 1)
    f = u - i
    v = LEG_TAB[side][i] * (1 - f) + LEG_TAB[side][i + 1] * f
    return {n: float(a) for n, a in zip(LEG_NAMES[side], v)}


# ----------------------------------------------------------------------------- arm table
_GL = kin.hand_in_pelvis('left', Q0, HAND_OFF)[1]
_GR = kin.hand_in_pelvis('right', Q0, HAND_OFF)[1]
_A = np.array([AXIS_X, 0.0, AXIS_Z])
_S = np.array([-math.sin(HEAD_TILT), 0.0, math.cos(HEAD_TILT)])
ARM_D = np.linspace(-0.6, 0.6, 61)
ARM_NAMES = {s: [s + '_' + n for n in kin.ARM_IK_JOINTS] for s in ('left', 'right')}
ARM_TAB = {'left': np.zeros((len(ARM_D), 4)), 'right': np.zeros((len(ARM_D), 4))}
ARM_JP = {'left': np.zeros((len(ARM_D), 4, 3)), 'right': np.zeros((len(ARM_D), 4, 3))}  # pinv of hand Jacobian
for _side, _G in (('left', _GL), ('right', _GR)):
    _i0 = len(ARM_D) // 2
    for _order in (range(_i0, len(ARM_D)), range(_i0, -1, -1)):
        _qs = dict(Q0)
        for _i in _order:
            _Rm = kin.rodrigues(_S, -ARM_D[_i])
            _sol, _err = kin.arm_ik(_side, _A + _Rm @ (_G - _A), _qs, Q0, HAND_OFF)
            _qs.update(_sol)
            ARM_TAB[_side][_i] = [_sol[n] for n in ARM_NAMES[_side]]
            _p0 = kin.hand_in_pelvis(_side, _qs, HAND_OFF)[1]
            _J = np.zeros((3, 4))
            for _j, _n in enumerate(ARM_NAMES[_side]):
                _qq = dict(_qs)
                _qq[_n] += 1e-6
                _J[:, _j] = (kin.hand_in_pelvis(_side, _qq, HAND_OFF)[1] - _p0) / 1e-6
            ARM_JP[_side][_i] = _J.T @ np.linalg.inv(_J @ _J.T)


def arm_targets(delta, sides=('left', 'right'), body=None):
    """arm joint targets for bar angle delta; body = (roll, pitch) of the robot relative to
    the bike, used to shift the grips as seen from the pelvis."""
    d = min(max(delta, ARM_D[0]), ARM_D[-1])
    u = (d - ARM_D[0]) / (ARM_D[1] - ARM_D[0])
    i = min(int(u), len(ARM_D) - 2)
    f = u - i
    out = {}
    for side in sides:
        v = ARM_TAB[side][i] * (1 - f) + ARM_TAB[side][i + 1] * f
        if body is not None:
            dp = GRIP_BODY[side] @ body
            v = v + ARM_JP[side][i if f < 0.5 else i + 1] @ dp
        for n, a in zip(ARM_NAMES[side], v):
            out[n] = float(a)
    return out


# ----------------------------------------------------------------------------- tuning
V_REF = 3.0
WB = 0.9            # effective wheelbase (m)
K1, K2 = 10.0, 3.5  # lean-error stiffness / damping
E_MAX = 0.15        # rad: lean error saturation (big upsets are handled by the damping term)
PHI_REF_MAX = 0.30
DELTA_MAX = 0.6
STEER_RATE = 0.08   # rad per control step
ARM_LEAD_MAX = 0.12 # rad: arm command kept within this of the bar's (predicted) angle
PHI_FADE0, PHI_FADE1 = 0.25, 0.45   # fade navigation's lean request out between these leans
PHID_ALPHA = 0.7    # lean-rate low-pass (weight on the new sample)
LEAD_MAX = 0.5      # rad of crank angle
KI_V = 0.3
TILT_REF = 0.25
KI_TILT = 1.0
# path following
K_H = 0.55          # 1/m: curvature per rad of heading error
K_E = 0.25          # rad/m: approach angle per m of lateral error
E_ANG_MAX = 0.6     # rad: max approach angle
T_PREV = 0.5        # s: curvature preview
RAMP_T = 0.6        # s: ramp-in of navigation at the start

PATH = nav.SmoothPath(amp=2.5)
EST = nav.Estimator(tau_psi=5.0, k_pos=0.3)
_st = {'th_cmd': None, 'v_i': 0.0, 'd_cmd': 0.0, 'phid_f': 0.0, 'tilt_i': 0.0, 'n': 0}


def navigate(state, v):
    gi = state.get('gates_passed', 0)
    px, py, psi = EST.update(state['time'], v, state['steer'], state['torso_spin'][2], gi,
                             state['waypoint_distance'], state['waypoint_bearing'])
    xc, yc, th, e = PATH.nearest(px, py)
    kff = PATH.curvature(xc + max(v, 0.5) * T_PREV)
    psi_d = th - max(-E_ANG_MAX, min(E_ANG_MAX, K_E * e))
    kc = kff + K_H * nav.wrap(psi_d - psi)
    vv = max(v, 1.0)
    phi_ref = -math.atan(vv * vv * kc / G_ACC)
    phi_ref = max(-PHI_REF_MAX, min(PHI_REF_MAX, phi_ref))
    return phi_ref, (px, py, psi, xc, e, kff, kc)


_last = {'targets': None, 'errors': 0}


def control(state):
    try:
        out = _control(state)
        _last['targets'] = out['targets']
        return out
    except Exception as exc:  # keep balancing even if something unexpected happens
        _last['errors'] += 1
        try:
            if _last['errors'] <= 5:
                print('control fallback:', repr(exc))
            phi = float(state.get('lean', 0.0))
            phid = float(state.get('lean_rate', 0.0))
            v = max(float(state.get('speed', 3.0)), 1.5)
            gs = WB / (v * v * math.cos(HEAD_TILT))
            d = max(-DELTA_MAX, min(DELTA_MAX, gs * ((G_ACC + K1) * phi + K2 * phid)))
            tg = dict(_last['targets'] or {})
            tg.update(arm_targets(d))
            return {'targets': tg}
        except Exception:
            return {}


def _control(state):
    t0 = time.perf_counter()
    st = _st
    t = state['time']
    v = state['speed']
    phi = state['lean']
    phid = state['lean_rate']
    th = state['crank_angle']

    # --- navigation -> desired lean
    phi_ref, nv = navigate(state, v)
    phi_ref *= min(1.0, t / RAMP_T) if RAMP_T > 0 else 1.0
    # balance first: when already leaning hard, stop asking for more lean
    phi_ref *= max(0.0, min(1.0, (PHI_FADE1 - abs(phi)) / (PHI_FADE1 - PHI_FADE0)))

    # --- balance -> desired steer
    st['phid_f'] = PHID_ALPHA * phid + (1 - PHID_ALPHA) * st['phid_f']
    vv = max(v, 1.5)
    Gs = WB / (vv * vv * math.cos(HEAD_TILT))
    e_phi = max(-E_MAX, min(E_MAX, phi - phi_ref))
    d_des = Gs * (G_ACC * phi + K1 * e_phi + K2 * st['phid_f'])
    d_des = max(-DELTA_MAX, min(DELTA_MAX, d_des))
    grips = state.get('grips', {'left': True, 'right': True})
    if grips.get('left', True) or grips.get('right', True):
        st['d_cmd'] += max(-STEER_RATE, min(STEER_RATE, d_des - st['d_cmd']))
    else:
        st['d_cmd'] = state['steer']          # bar is loose: follow it so both hands can re-grab
    # never ask the arms to be far from where the bar actually is (bounds the pull on the grips)
    s_pred = state['steer'] + 0.5 * state.get('steer_rate', 0.0) * DT
    d_arm = max(s_pred - ARM_LEAD_MAX, min(s_pred + ARM_LEAD_MAX, st['d_cmd']))
    jn = state['joints']
    body = np.array([
        max(-0.06, min(0.06, (state.get('torso_tilt_right', phi) - phi) - jn['waist_roll_joint'][0])),
        max(-0.06, min(0.06, state.get('torso_tilt_forward', TILT_REF) - jn['waist_pitch_joint'][0])),
    ])
    targets = {}
    for side in ('left', 'right'):
        if grips.get(side, True):
            targets.update(arm_targets(d_arm, (side,), body))
        else:
            targets.update(arm_targets(state['steer'], (side,), body))   # reach for where the grip is

    # --- pedalling: phase oscillator bounded to the measured crank
    st['v_i'] = max(-0.5, min(1.0, st['v_i'] + KI_V * (V_REF - v) * DT))
    w_cmd = max(0.0, (V_REF + st['v_i']) / (2 * R_WHEEL)) * min(1.0, 0.25 + t / 0.4)
    if st['th_cmd'] is None:
        st['th_cmd'] = th
    st['th_cmd'] += w_cmd * DT
    lead = wrap_pi(st['th_cmd'] - th)
    if lead > LEAD_MAX:
        st['th_cmd'] = th + LEAD_MAX
    elif lead < 0.0:
        st['th_cmd'] = th
    lead = wrap_pi(st['th_cmd'] - th)
    ph = st['th_cmd'] + 0.5 * w_cmd * DT
    clips = state.get('feet_clipped', {'left': True, 'right': True})
    # a loose foot goes to where its pedal actually is, so it can clip back in
    ph_r = ph if clips.get('right', True) else th + 0.5 * w_cmd * DT
    ph_l = ph if clips.get('left', True) else th + 0.5 * w_cmd * DT
    targets.update(leg_targets('right', ph_r))
    targets.update(leg_targets('left', ph_l + math.pi))
    targets['right_ankle_pitch_joint'] = 0.0
    targets['left_ankle_pitch_joint'] = 0.0

    # --- torso pitch: hold the nominal tilt (takes a backpack's pull off the grips)
    tf = state.get('torso_tilt_forward', TILT_REF)
    if abs(phi) < 0.2:
        st['tilt_i'] = max(-0.15, min(0.15, st['tilt_i'] + KI_TILT * (TILT_REF - tf) * DT))
    targets['waist_pitch_joint'] = Q0['waist_pitch_joint'] + st['tilt_i']

    st['n'] += 1
    ms = (time.perf_counter() - t0) * 1000
    print(json.dumps({'t': round(t, 3), 'v': round(v, 3), 'phi': round(phi, 4), 'phid': round(phid, 4),
                      'd_des': round(d_des, 4), 'd_cmd': round(st['d_cmd'], 4), 'd_arm': round(d_arm, 4),
                      'phi_ref': round(phi_ref, 4),
                      'th': round(th, 3), 'lead': round(lead, 3), 'w_cmd': round(w_cmd, 3),
                      'tilt_i': round(st['tilt_i'], 4),
                      'px': round(nv[0], 3), 'py': round(nv[1], 3), 'psi': round(nv[2], 4),
                      'xc': round(nv[3], 2), 'e': round(nv[4], 3), 'kc': round(nv[6], 4), 'ms': round(ms, 2)}))
    return {'targets': targets}
