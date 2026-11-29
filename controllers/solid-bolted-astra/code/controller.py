"""Slalom rider. Ground coordinates here are (forward from start, right)."""
from math import atan, atan2, cos, pi, sin, sqrt, tan


GATES = [(10, -2.5), (20, 2.5), (30, -2.5), (40, 0)]
CRUISE = 3.5


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


pose_state = None


def localize(s):
    """Combine odometry with the measured vector to a known landmark."""
    global pose_state
    t = s['time']
    gate = min(3, s['gates_passed'])
    gx, gy = GATES[gate]
    d, b = s['waypoint_distance'], s['waypoint_bearing']
    v, p = s['speed'], s['lean']
    wz = s['torso_spin'][2]
    waist = s['joints']['waist_yaw_joint'][0]

    if pose_state is None or t == 0:
        x = y = h = 0.0
    else:
        x, y, h, pt, pv, pp, pwz, pwaist, pg = pose_state
        dt = t - pt
        dh = (waist - pwaist) * cos(.5 * (p + pp)) - .5 * (wz + pwz) * dt
        ca, sa = cos(h + dh * .5), sin(h + dh * .5)
        forward = (v + pv) * .5 * dt
        sideways = .275 * (p - pp)  # displacement as the hub leans over
        x += forward * ca - sideways * sa
        y += forward * sa + sideways * ca
        h += dh

        correction = wrap(atan2(gy - y, gx - x) - b - h)
        # Very close to the landmark, trust the gyro more for heading.
        weight = 1.0 if gate != pg else .97 * d * d / (.45 + d * d)
        h = wrap(h + weight * correction)
        x, y = gx - d * cos(b + h), gy - d * sin(b + h)

    pose_state = (x, y, h, t, v, p, wz, waist, gate)
    return x, y, h


# Flatten the peaks of a cosine a little to spread the turning over more road.
AMP = 2.49
K = pi / 10
Z = .031
c2 = (1 - 8 * Z) * pi * pi / 2
c6 = 10 - 3 * c2
END_COEFS = (-10 + c2 - c6, 15 - 2 * c2 + 3 * c6, -6 + c2 - 3 * c6, c6)


def path(x):
    """Height on the course map (rightward), slope and signed curvature."""
    if 10 <= x <= 30:
        y = AMP * ((1 + Z) * cos(K * x) - Z * cos(3 * K * x))
        slope = AMP * K * (-(1 + Z) * sin(K * x) + 3 * Z * sin(3 * K * x))
        acc = AMP * K * K * (-(1 + Z) * cos(K * x) + 9 * Z * cos(3 * K * x))
    else:
        # Smooth joins to the start and finish on the centreline.
        u = clip((x if x < 10 else 40 - x) * .1, 0, 1)
        a, b, c, d = END_COEFS
        y = AMP * u**3 * (a + u * (b + u * (c + u * d)))
        slope = AMP * .1 * u*u * (3*a + u * (4*b + u * (5*c + u * 6*d)))
        slope *= 1 if x < 10 else -1
        acc = AMP * .01 * u * (6*a + u * (12*b + u * (20*c + u * 30*d)))
    return y, slope, acc / (1 + slope*slope)**1.5


def arms(u, steer, roll_help):
    """Push/pull with the shoulders; orient the wrists to follow the grips."""
    d = clip(.25 * u + .75 * steer, -.78, .78)
    d2, d3 = d*d, d*d*d
    shoulders = .92 * u + .30 * u**3
    elbows = .085 * d
    wp = 1.17 * d + 1.25 * d3
    return {
        'waist_yaw_joint': -.12 * d,
        'waist_pitch_joint': .26 + .17 * d2,
        'waist_roll_joint': roll_help,
        'left_shoulder_pitch_joint': .117 - shoulders - .28 * d2,
        'right_shoulder_pitch_joint': .117 + shoulders - .28 * d2,
        'left_elbow_joint': -.39 + elbows + .15 * d2,
        'right_elbow_joint': -.39 - elbows + .15 * d2,
        'left_wrist_pitch_joint': -.023 + wp - .38 * d2,
        'right_wrist_pitch_joint': -.023 - wp - .38 * d2,
        'left_wrist_yaw_joint': .105 - .84 * d - .21 * d2,
        'right_wrist_yaw_joint': -.105 - .84 * d + .21 * d2,
    }


last_u = last_p = last_bias = last_h = roll_ref = 0.0


def control(s):
    global last_u, last_p, last_h, last_bias, roll_ref
    dt = s['time'] - pose_state[3] if pose_state and s['time'] else .05
    hz = 20.0 if dt < .051 else 1 / dt
    x, y, h = localize(s)
    v = clip(s['speed'], 2.2, 5.5)
    p = s['lean']
    bias = s['torso_tilt_right'] - p
    w = .72 * s['lean_rate'] + .28 * (p - last_p) * hz + .18 * (bias - last_bias) * hz
    yaw_speed = clip(wrap(h - last_h) * hz, -4, 4)
    last_p, last_bias, last_h = p, bias, h

    # Track a point above and ahead of the rear hub: its velocity direction
    # doesn't swing as much as the frame heading during a countersteer.
    xf = x + .35 * cos(h) - .73 * sin(p) * sin(h)
    yf = y + .35 * sin(h) + .73 * sin(p) * cos(h)
    direction = h + atan((.99 * w + .28 * yaw_speed) / v + .08 * tan(s['steer']))

    # Cross each arch before starting back across its inside post. Read the
    # curvature a little further along the curve to allow time to bank.
    xp = xf - .55
    yr, slope, k_here = path(xp)
    _, _, k = path(xp + .36 * v * cos(direction))
    he = wrap(atan(slope) - direction)
    curv = k + .80 * sin(he) + .176 * (yr - yf) / sqrt(1 + slope*slope)
    target = clip(atan(v*v / 9.81 * curv), -.43, .43)
    roll_ref += clip(.63 * (target - roll_ref), -.044, .044)

    # Inner balance loop. If falling to the right too fast, steer further
    # right to move the wheel contact underneath the rider (and vice versa).
    p += .13 * bias
    wref = clip(3.05 * (roll_ref - p) + .76 * (atan(v*v * k_here / 9.81) - p), -.98, .98)
    speed_scale = (CRUISE / v)**2
    u = clip((.78 * tan(p) + .47 * (w - wref)) * speed_scale, -.82, .82)

    # If the front isn't carving the turn yet, avoid wrenching the bars even
    # further sideways. Ease more steering in as the yaw response develops.
    turn = atan(.89 * yaw_speed / v)
    lead = .20 + min(.20, .16 * abs(w) + .26 * abs(roll_ref - p))
    u = clip(u, min(0., turn) - lead, max(0., turn) + lead)
    du = .83 * (u - last_u)
    last_u += .53 * du + .47 * clip(du, -.095, .095)
    roll_help = clip(.39 * (last_u - .78 * tan(p) * speed_scale), -.18, .18)
    return {
        'targets': arms(last_u, s['steer'], roll_help),
        'throttle': min(CRUISE, 3 + .53 * s['time']),
    }
