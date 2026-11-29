"""Bike-riding controller for the G1.

Steering: arms follow the handlebar grips via a precomputed IK table (tables.npz, built by
build_tables.py from the G1 kinematics in g1kin.py). Balance: steer-into-lean PD on the
bike's lean, with a lean reference from a path-following law. Pedaling: legs follow the
crank circle via a 6-dof IK table, with the target crank angle placed ahead of the measured one,
and a measured-residual feedback that keeps the legs compliant against the pedal constraint.
"""
import os
import sys
import gc
import math
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import fastfk

# The ride is short and allocates little; keep the cyclic collector from pausing a control step.
gc.disable()

_T = np.load(os.path.join(HERE, 'tables.npz'))
DELTAS = _T['deltas']
STEER_TAB = _T['steer']
THETAS = _T['thetas']
PEDAL_TAB = _T['pedal']
ANKLE = float(_T['ankle'])
ARM_PINV = _T['arm_pinv']        # (2 arms, 4 joints, 3): hand displacement -> shoulder/elbow change

# re-grip search: a free hand cycles small offsets (m, pelvis frame) around its estimated grip
_R = 0.006
SEARCH_DELAY = 5            # steps after a release before the search pattern starts
ARM_LEAD_MAX = 0.07         # max (commanded - actual) steer the arms are asked to push (grip force cap)
ARM_LEAD_MAX_1 = 0.07       # same, one hand on the bar (it needs authority: attempt 13 fell with 0.025)
BORROW_MAX = 0.010          # max lateral offset a free hand borrows from the held one (their lateral
                            # offsets from the model grip agree: corr 0.93; captures confirm it)
SOFT_STEPS = 6              # after a re-grip, that arm stays compliant in all directions for this long
SEARCH = [(0.0, 0.0, 0.0)] + [(_R * math.cos(a), 0.0, _R * math.sin(a))
                              for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
SEARCH = [(x, y, z) for (x, _, z) in SEARCH for y in (0.0,)]
SEARCH_Y = [0.0, 0.004, -0.004]

ARM_NAMES = [f'{s}_{j}_joint' for s in ('left', 'right') for j in
             ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')]
LEG_NAMES = [f'{s}_{j}_joint' for s in ('left', 'right') for j in
             ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_roll')]
# residual-feedback fraction per leg column (sagittal joints / lateral joints)
LAM = np.array([0.8, 0.85, 0.85, 0.8, 0.85] * 2)
RES_CLIP = np.array([0.12, 0.08, 0.08, 0.12, 0.08] * 2)

GATES = [(10.0, 2.5), (20.0, -2.5), (30.0, 2.5)]
FINISH = (40.0, 0.0)
DT = 0.05

# ---------------- reference path ----------------
INSET = 0.1
_xs = [0, 10, 20, 30, 40, 50]
_ys = [0, 2.5 - INSET, -2.5 + INSET, 2.5 - INSET, 0, 0]
_cs = CubicSpline(_xs, _ys, bc_type='clamped')
PX = np.arange(-5.0, 52.0, 0.02)
PY = _cs(PX)
_yp = _cs(PX, 1)
_ypp = _cs(PX, 2)
PH = np.arctan(_yp)
PK = _ypp / (1 + _yp ** 2) ** 1.5
PS = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(PX), np.diff(PY)))])

# ---------------- parameters ----------------
V_DES = 3.0
WHEELBASE = 0.95
STEER_GAIN = 0.75           # actual steer / table steer (measured)
K1_0, K2_0 = 2.5, 0.5       # steer per lean, steer per lean rate at 3 m/s (actual steer)
A1, A2 = 0.45, 0.08         # heading / lateral error gains (per m, per m^2)
PREVIEW = 0.4               # s of curvature preview
LEAN_REF_MAX = 0.35
STEER_MAX = 0.55            # actual steer
MAX_DSTEER = 0.09           # max steer change per step
MAX_DSTEER_1 = 0.09         # same, one hand on the bar
ADM_PRED = 0.5              # admittance: steps of hand-velocity prediction
SHOVE_DETECT = True         # shove-triggered full arm compliance: clean, release-free passes in attempts 20
                            # and 24; 8kg/+150N@3s fails with or without it (attempts 21-27)
SHOVE_DLR = 0.10            # lean-rate jump per step that marks a shove onset (150 N: 0.18-0.30, 80 N:
                            # 0.11; normal riding mostly < 0.09; a false trigger is harmless)
SHOVE_STEPS = 3             # steps of full-strength admittance after a detected shove
SHOVE_FADE = 8              # then this many steps fading back to normal (an abrupt switch back yanked
                            # the grips: attempts 21-25 all lost the second hand right at the switch)
SHOVE_REARM = 20            # steps before the shove detector can fire again
LAM_ARM_SHOVE, ADM_PRED_SHOVE = 1.0, 1.0
R_WHEEL = 0.305
PEDAL_START = 0.8


def interp_rows(xq, xs, tab):
    i = int(np.clip(np.searchsorted(xs, xq) - 1, 0, len(xs) - 2))
    f = (xq - xs[i]) / (xs[i + 1] - xs[i])
    f = min(max(f, 0.0), 1.0)
    return tab[i] * (1 - f) + tab[i + 1] * f


def steer_targets(delta_table):
    d = float(np.clip(delta_table, DELTAS[0], DELTAS[-1]))
    return interp_rows(d, DELTAS, STEER_TAB)


def hand_positions(q_arm):
    """Both hand points (pelvis frame, nominal waist) for 14 arm joint values (6-vector)."""
    return np.array(fastfk.hand_points(q_arm))


# steering mode of the two hands (6-vector, unit): how the hands move when the bar turns
_mp = hand_positions(steer_targets(0.02))
_mm = hand_positions(steer_targets(-0.02))
M_STEER = (_mp - _mm) / np.linalg.norm(_mp - _mm)
LAM_ARM = 0.7               # admittance: fraction of non-steering hand displacement the targets follow
ARM_SHIFT_MAX = 0.02


def pedal_joints(theta):
    th = theta % (2 * math.pi)
    return interp_rows(th, THETAS, PEDAL_TAB)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Ctl:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.psi = 0.0
        self.idx = int(np.argmin(abs(PX - 0.0)))
        self.lean_ref = 0.0
        self.delta_cmd = 0.0
        self.n = 0
        self.lean_prev = 0.0
        self.lr_prev = 0.0
        self.free_n = [0, 0]
        self.soft = [0, 0]
        self.shove_t = 0
        self.shove_quiet = 0

    def estimate(self, st):
        v = st['speed']
        gp = st['gates_passed']
        G = GATES[gp] if gp < len(GATES) else FINISH
        d = st['waypoint_distance']
        b = st['waypoint_bearing']
        if self.n > 0:
            self.x += v * DT * math.cos(self.psi)
            self.y += v * DT * math.sin(self.psi)
        alpha = math.atan2(G[1] - self.y, G[0] - self.x)
        self.x = G[0] - d * math.cos(alpha)
        self.y = G[1] - d * math.sin(alpha)
        self.psi = wrap(alpha + b)

    def path_errors(self):
        lo = max(self.idx - 50, 0)
        hi = min(self.idx + 200, len(PX))
        dd = (PX[lo:hi] - self.x) ** 2 + (PY[lo:hi] - self.y) ** 2
        self.idx = lo + int(np.argmin(dd))
        i = self.idx
        hp = PH[i]
        e = -(self.x - PX[i]) * math.sin(hp) + (self.y - PY[i]) * math.cos(hp)   # + = left of path
        epsi = wrap(self.psi - hp)
        return e, epsi, i

    def step(self, st):
        t = st['time']
        v = max(st['speed'], 0.3)
        self.estimate(st)
        e, epsi, i = self.path_errors()
        ahead = PS[i] + v * PREVIEW
        j = int(min(np.searchsorted(PS, ahead), len(PS) - 1))
        kap = PK[j]
        ramp = min(1.0, t / 0.8)
        yr = v * (kap - A1 * epsi - A2 * e) * ramp          # desired yaw rate (+ = left)
        yr_max = 9.81 * math.tan(LEAN_REF_MAX) / v
        yr = max(-yr_max, min(yr_max, yr))
        lean_ref_new = -math.atan(v * yr / 9.81)
        dl = max(-0.6 * DT, min(0.6 * DT, lean_ref_new - self.lean_ref))
        self.lean_ref += dl
        d_ff = -math.atan(WHEELBASE * yr / v)
        sc = min((3.0 / max(v, 1.5)) ** 2, 3.0)
        phi = st['lean']
        lr_meas = st['lean_rate']
        # Lean rate for the D-term: the instantaneous rate carries a fast rider/steer mode that can
        # go unstable at the 10 Hz sampling (period-2 oscillation, seen with a backpack). The lean
        # angle's finite difference and a 2-sample average of the rate both null that mode.
        if self.n == 0:
            phid = lr_meas
        else:
            fd = (phi - self.lean_prev) / DT
            phid = 0.6 * fd + 0.4 * 0.5 * (lr_meas + self.lr_prev)
            # a sudden lean-rate jump = a shove: briefly let the arms give way fully (see below).
            # Only from a settled two-handed state (grip events themselves jolt the lean rate).
            if self.shove_quiet > 0:
                self.shove_quiet -= 1
            elif (SHOVE_DETECT and abs(lr_meas - self.lr_prev) > SHOVE_DLR
                  and st['grips']['left'] and st['grips']['right']):
                self.shove_t = SHOVE_STEPS + SHOVE_FADE
                self.shove_quiet = SHOVE_REARM
        self.lean_prev = phi
        self.lr_prev = lr_meas
        grips = st['grips']
        held = [grips['left'], grips['right']]
        both_hands = held[0] and held[1]
        dmax = MAX_DSTEER if both_hands else MAX_DSTEER_1
        delta = d_ff + K1_0 * sc * (phi - self.lean_ref) + K2_0 * sc * phid
        delta = max(-STEER_MAX, min(STEER_MAX, delta))
        delta = max(self.delta_cmd - dmax, min(self.delta_cmd + dmax, delta))
        self.delta_cmd = delta

        targets = {}
        # arms never push the bar more than ARM_LEAD_MAX ahead of where it actually is (caps the
        # grip force; tighter when one hand has to steer alone)
        st_now = st['steer']
        lmax = ARM_LEAD_MAX if both_hands else ARM_LEAD_MAX_1
        d_arm = max(st_now - lmax, min(st_now + lmax, delta))
        arm = steer_targets(d_arm / STEER_GAIN)
        arm_now = steer_targets(st_now / STEER_GAIN)
        # Admittance in the non-steering hand directions: where the held hands actually are vs where
        # the grips would be with the rider in its nominal pose on the bike. The robot rocks/slides on
        # the saddle (e.g. when shoved); the arm targets follow most of that so the grips aren't yanked.
        # A half-step velocity prediction lets it react sooner to a shove.
        q_arm = np.array([st['joints'][n][0] for n in ARM_NAMES])
        qd_arm = np.array([st['joints'][n][1] for n in ARM_NAMES])
        p_meas = hand_positions(q_arm)
        v_hand = (hand_positions(q_arm + qd_arm * 0.01) - p_meas) / 0.01
        p_model = hand_positions(arm_now)
        r_raw = p_meas - p_model
        if self.shove_t > 0:
            f = min(1.0, self.shove_t / SHOVE_FADE)     # 1 for the first SHOVE_STEPS, then fades to 0
            lam_a = LAM_ARM + f * (LAM_ARM_SHOVE - LAM_ARM)
            pred_a = ADM_PRED + f * (ADM_PRED_SHOVE - ADM_PRED)
            self.shove_t -= 1
        else:
            lam_a, pred_a = LAM_ARM, ADM_PRED
        r_full = r_raw + pred_a * DT * v_hand
        r = r_full - np.dot(r_full, M_STEER) * M_STEER
        shift = np.clip(lam_a * r, -ARM_SHIFT_MAX, ARM_SHIFT_MAX)
        for si in range(2):
            if held[si] and self.free_n[si] > 0:
                self.soft[si] = SOFT_STEPS          # it just re-gripped
            if held[si] and self.soft[si] > 0:
                # just re-gripped: also give way in the steering direction, fading out
                f = self.soft[si] / SOFT_STEPS
                shift[3 * si:3 * si + 3] = np.clip(0.8 * f * r_full[3 * si:3 * si + 3]
                                                   + (1 - f) * shift[3 * si:3 * si + 3],
                                                   -ARM_SHIFT_MAX, ARM_SHIFT_MAX)
                self.soft[si] -= 1
        for si in range(2):
            if not held[si] and held[1 - si]:
                # a free hand borrows the held hand's lateral shift (rider displacement on the saddle)
                b = max(-BORROW_MAX, min(BORROW_MAX, r_raw[3 * (1 - si) + 1]))
                shift[3 * si:3 * si + 3] = [0.0, b, 0.0]
            elif not held[si]:
                shift[3 * si:3 * si + 3] = 0.0
        for si, side in enumerate(('left', 'right')):
            sl = slice(0, 7) if si == 0 else slice(7, 14)
            if grips[side]:
                self.free_n[si] = 0
                arm[sl][:4] += ARM_PINV[si] @ shift[3 * si:3 * si + 3]
                continue
            # a free hand goes back to where its grip actually is; after a short settling delay it
            # sweeps a small pattern around that estimate so it passes through the capture zone
            k = self.free_n[si] - SEARCH_DELAY
            self.free_n[si] += 1
            a = arm_now[sl].copy()
            off = shift[3 * si:3 * si + 3].copy()
            if k >= 0:
                ox, _, oz = SEARCH[k % len(SEARCH)]
                oy = SEARCH_Y[(k // len(SEARCH)) % len(SEARCH_Y)]
                off += np.array([ox, oy, oz])
            # (A rate-limited approach was tried in attempt 22: the hand crept in and never re-gripped;
            # every observed catch happened with the hand moving at ~50-400 mm/s. So go straight there.)
            a[:4] += ARM_PINV[si] @ off
            arm[sl] = a
        for k, n in enumerate(ARM_NAMES):
            targets[n] = float(arm[k])

        # ---- pedaling ----
        th = st['crank_angle']
        feet = st['feet_clipped']
        both = feet['left'] and feet['right']
        lead = 0.0
        if t >= PEDAL_START and st['seated'] and (feet['left'] or feet['right']):
            w_cmd = v / (2 * R_WHEEL) + 3.0 * (V_DES - v)
            w_cmd = max(0.0, min(8.0, w_cmd))
            g = min(1.0, (t - PEDAL_START) / 1.0)
            if not both:
                g *= 0.5
            lead = min(0.35, w_cmd * DT * g)
        nom_now = pedal_joints(th)
        legs = pedal_joints(th + lead)
        q_now = np.array([st['joints'][n][0] for n in LEG_NAMES])
        resid = np.clip(q_now - nom_now, -RES_CLIP, RES_CLIP)
        corr = LAM * resid
        if not feet['left']:
            legs[:5] = nom_now[:5]
            corr[:5] = 0.0
        if not feet['right']:
            legs[5:] = nom_now[5:]
            corr[5:] = 0.0
        legs = legs + corr
        for k, n in enumerate(LEG_NAMES):
            targets[n] = float(legs[k])
        targets['left_ankle_pitch_joint'] = ANKLE
        targets['right_ankle_pitch_joint'] = ANKLE

        if self.n % 2 == 0:
            print(f"t={t:5.2f} x={self.x:6.2f} y={self.y:+5.2f} psi={self.psi:+.3f} e={e:+.2f} ep={epsi:+.3f} "
                  f"k={kap:+.3f} yr={yr:+.3f} lr={self.lean_ref:+.3f} phi={phi:+.3f} d={delta:+.3f} "
                  f"st={st['steer']:+.3f} v={v:.2f} th={th:.2f} cad={st['cadence']:.2f} lead={lead:.3f} "
                  f"res={np.round(resid, 3).tolist()}", flush=True)
        self.n += 1
        return {'targets': targets}


_C = Ctl()


def control(state):
    return _C.step(state)
