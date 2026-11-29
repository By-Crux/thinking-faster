"""Reference path through the gates, sampled densely with heading and curvature.

World frame: x forward, y to the right; headings positive to the right.
Shape: quintic blend 0..10 m (starts straight, zero curvature), cosine 10..30 m through the
three gates, mirrored quintic 30..40 m into the finish, straight after.  Curvature is continuous.
"""
import math

GATES = [(10.0, -2.5), (20.0, 2.5), (30.0, -2.5), (40.0, 0.0)]


def _quintic_coefs(A, X=10.0):
    # y = c3 x^3 + c4 x^4 + c5 x^5 on [0, X] with y(X) = -A, y'(X) = 0, y''(X) = A k^2
    k = math.pi / 10.0
    # closed-form solve of the 3x3 system
    a = [[X ** 3, X ** 4, X ** 5], [3 * X ** 2, 4 * X ** 3, 5 * X ** 4], [6 * X, 12 * X ** 2, 20 * X ** 3]]
    r = [-A, 0.0, A * k * k]
    # Gaussian elimination
    m = [row[:] + [rv] for row, rv in zip(a, r)]
    for i in range(3):
        p = m[i][i]
        for j in range(i, 4):
            m[i][j] /= p
        for kk in range(3):
            if kk != i:
                f = m[kk][i]
                for j in range(i, 4):
                    m[kk][j] -= f * m[i][j]
    return m[0][3], m[1][3], m[2][3]


def make_path_y(A):
    c3, c4, c5 = _quintic_coefs(A)

    def yq(x):
        return c3 * x ** 3 + c4 * x ** 4 + c5 * x ** 5

    def path_y(x):
        if x < 0.0:
            return 0.0
        if x < 10.0:
            return yq(x)
        if x < 30.0:
            return -A * math.cos(math.pi * (x - 10.0) / 10.0)
        if x < 40.0:
            return yq(40.0 - x)
        return 0.0
    return path_y


class Path:
    def __init__(self, A=2.3, x0=-10.0, x1=80.0, dx=0.02):
        fy = make_path_y(A)
        self.fy = fy
        n = int(round((x1 - x0) / dx)) + 1
        xs = [x0 + dx * i for i in range(n)]
        ys = [fy(x) for x in xs]
        s = [0.0]
        th = []
        for i in range(n):
            j0, j1 = max(0, i - 1), min(n - 1, i + 1)
            th.append(math.atan2(ys[j1] - ys[j0], xs[j1] - xs[j0]))
            if i > 0:
                s.append(s[-1] + math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]))
        k = []
        for i in range(n):
            j0, j1 = max(0, i - 1), min(n - 1, i + 1)
            dth = math.atan2(math.sin(th[j1] - th[j0]), math.cos(th[j1] - th[j0]))
            ds = s[j1] - s[j0]
            k.append(dth / ds if ds > 0 else 0.0)
        self.x, self.y, self.s, self.th, self.k = xs, ys, s, th, k
        self.n = n
        self.idx = int(round((0.0 - x0) / dx))
        self.dx = dx

    def nearest(self, px, py):
        best, bd = self.idx, 1e18
        lo = max(0, self.idx - 50)
        hi = min(self.n - 1, self.idx + 400)
        for i in range(lo, hi + 1):
            ddx = self.x[i] - px
            ddy = self.y[i] - py
            d2 = ddx * ddx + ddy * ddy
            if d2 < bd:
                bd, best = d2, i
        self.idx = best
        return best

    def index_at_s(self, s_target, start):
        i = start
        while i < self.n - 1 and self.s[i] < s_target:
            i += 1
        return i

    def errors(self, px, py, psi):
        """cross-track error (positive = right of path), heading error, index."""
        i = self.nearest(px, py)
        th = self.th[i]
        nx, ny = -math.sin(th), math.cos(th)
        e = (px - self.x[i]) * nx + (py - self.y[i]) * ny
        epsi = math.atan2(math.sin(psi - th), math.cos(psi - th))
        return e, epsi, i

    def curvature_ahead(self, i, dist):
        j = self.index_at_s(self.s[i] + dist, i)
        return self.k[j]
