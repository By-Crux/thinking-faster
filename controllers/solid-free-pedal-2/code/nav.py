"""Course geometry, pose estimate and path following (no bike dynamics here).

Course frame: x ahead, y to the LEFT (angles counter-clockwise). The state's bearing is
positive to the right: bearing = heading - line_of_sight_angle.
"""
import math

GATES = [(10.0, 2.5), (20.0, -2.5), (30.0, 2.5), (40.0, 0.0)]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Path:
    """y(x) through the gates, cosine blends between knots (zero slope at each knot)."""

    def __init__(self, cut=0.3, knots=None):
        if knots is None:
            knots = [(0.0, 0.0)]
            for gx, gy in GATES[:3]:
                knots.append((gx, gy - math.copysign(cut, gy)))
            knots.append((GATES[3][0], 0.0))
        self.k = knots

    def seg(self, x):
        k = self.k
        if x <= k[0][0]:
            return None, 0.0
        for i in range(len(k) - 1):
            if x <= k[i + 1][0]:
                return i, (x - k[i][0]) / (k[i + 1][0] - k[i][0])
        return None, 1.0

    def y(self, x):
        """returns y, dy/dx, d2y/dx2"""
        k = self.k
        i, s = self.seg(x)
        if i is None:
            yy = k[0][1] if s == 0.0 else k[-1][1]
            return yy, 0.0, 0.0
        x0, y0 = k[i]
        x1, y1 = k[i + 1]
        L = x1 - x0
        A = (y1 - y0) / 2
        w = math.pi / L
        return (y0 + A * (1 - math.cos(w * (x - x0))),
                A * w * math.sin(w * (x - x0)),
                A * w * w * math.cos(w * (x - x0)))

    def heading(self, x):
        return math.atan(self.y(x)[1])

    def curvature(self, x):
        _, d1, d2 = self.y(x)
        return d2 / (1 + d1 * d1) ** 1.5

    def nearest(self, px, py):
        x = px
        for _ in range(4):
            yy, d1, d2 = self.y(x)
            g = (x - px) + (yy - py) * d1
            h = 1 + d1 * d1 + (yy - py) * d2
            if h < 0.2:
                h = 0.2
            x -= g / h
        yy, d1, _ = self.y(x)
        th = math.atan(d1)
        e = -(px - x) * math.sin(th) + (py - yy) * math.cos(th)   # + = left of path
        return x, yy, th, e


def _quintic(L, c0, c1):
    """coefficients of y(s), s in [0, L], matching (y, y', y'') at both ends"""
    import numpy as np
    A, b = [], []
    for s, c in ((0.0, c0), (L, c1)):
        A.append([s ** k for k in range(6)]); b.append(c[0])
        A.append([k * s ** (k - 1) if k >= 1 else 0.0 for k in range(6)]); b.append(c[1])
        A.append([k * (k - 1) * s ** (k - 2) if k >= 2 else 0.0 for k in range(6)]); b.append(c[2])
    return [float(v) for v in np.linalg.solve(np.array(A, float), np.array(b, float))]


class SmoothPath(Path):
    """Curvature-continuous slalom: quintic lead-in from the start (straight, upright) to gate 1,
    a sinusoid through the three gates (zero slope at each gate), quintic lead-out to the finish."""

    def __init__(self, amp=2.5, x_in=0.0):
        self.amp = amp
        self.w = math.pi / 10.0
        kg = amp * self.w * self.w
        self.x_in = x_in
        self.qin = _quintic(10.0 - x_in, (0.0, 0.0, 0.0), (amp, 0.0, -kg))
        self.qout = _quintic(10.0, (amp, 0.0, -kg), (0.0, 0.0, 0.0))

    @staticmethod
    def _poly(c, s):
        y = d1 = d2 = 0.0
        for k, a in enumerate(c):
            y += a * s ** k
            if k >= 1:
                d1 += k * a * s ** (k - 1)
            if k >= 2:
                d2 += k * (k - 1) * a * s ** (k - 2)
        return y, d1, d2

    def y(self, x):
        if x <= self.x_in:
            return 0.0, 0.0, 0.0
        if x <= 10.0:
            return self._poly(self.qin, x - self.x_in)
        if x <= 30.0:
            u = self.w * (x - 10.0)
            return (self.amp * math.cos(u), -self.amp * self.w * math.sin(u),
                    -self.amp * self.w * self.w * math.cos(u))
        if x <= 40.0:
            return self._poly(self.qout, x - 30.0)
        return 0.0, 0.0, 0.0


class Estimator:
    """Dead reckoning (yaw rate from torso spin and steer) corrected by range/bearing to
    the known next gate."""

    def __init__(self, w_eff=0.93, tau_psi=5.0, k_pos=0.3):
        self.x = 0.0
        self.y = 0.0
        self.psi = 0.0
        self.w_eff = w_eff
        self.tau_psi = tau_psi
        self.k_pos = k_pos
        self.last_t = None

    def update(self, t, v, steer, spin_z, gate_idx, dist, bearing, dt_default=0.05):
        dt = 0.0 if self.last_t is None else max(0.0, min(0.2, t - self.last_t))
        self.last_t = t
        if dt > 0:
            r_model = -v * math.tan(max(-0.8, min(0.8, steer))) / self.w_eff
            r = 0.5 * (r_model + spin_z)
            pm = self.psi + 0.5 * r * dt
            self.x += v * dt * math.cos(pm)
            self.y += v * dt * math.sin(pm)
            self.psi += r * dt
        if 0 <= gate_idx < len(GATES) and dist is not None:
            gx, gy = GATES[gate_idx]
            if dist > 3.0:
                los = math.atan2(gy - self.y, gx - self.x)
                self.psi += (dt / self.tau_psi) * wrap(los + bearing - self.psi)
            mx = gx - dist * math.cos(self.psi - bearing)
            my = gy - dist * math.sin(self.psi - bearing)
            tau = max(0.15, self.k_pos * dist)
            a = min(1.0, dt / tau)
            self.x += a * (mx - self.x)
            self.y += a * (my - self.y)
        return self.x, self.y, self.psi
