"""The benchmark bicycle (Meijaard, Papadopoulos, Ruina, Schwab 2007).

The reference our MuJoCo bike is checked against: its parameters, and the
linearized lean/steer equations M q'' + v C1 q' + (g K0 + v^2 K2) q = 0
with q = (lean, steer). The paper's frame is x forward, y right, z down;
lean right and steer right are positive.
"""

import numpy as np

G = 9.81

# Table 1 of the paper.
PARAMS = {
    "wheelbase": 1.02,
    "trail": 0.08,
    "steer_tilt": np.pi / 10,  # steer axis, back from vertical
    "rear_radius": 0.3,
    "rear_mass": 2.0,
    "rear_inertia": (0.0603, 0.12),  # (about a diameter, about the axle)
    "frame_mass": 85.0,  # rear frame with a rigid rider
    "frame_com": (0.3, -0.9),  # (x, z)
    "frame_inertia": (9.2, 11.0, 2.8, 2.4),  # (xx, yy, zz, xz)
    "fork_mass": 4.0,  # fork and handlebar
    "fork_com": (0.9, -0.7),
    "fork_inertia": (0.05892, 0.06, 0.00708, -0.00756),
    "front_radius": 0.35,
    "front_mass": 3.0,
    "front_inertia": (0.1405, 0.28),
}

# The linear coefficients the paper derives from PARAMS (its equations 19-21).
M = np.array([[80.81722, 2.31941332208709], [2.31941332208709, 0.29784188199686]])
C1 = np.array([[0.0, 33.86641391492494], [-0.85035641456978, 1.68540397397560]])
K0 = np.array([[-80.95, -2.59951685249872], [-2.59951685249872, -0.80329488458618]])
K2 = np.array([[0.0, 76.59734589573222], [0.0, 2.65431523794604]])


def state_matrix(v):
    """A in x' = A x, for x = (lean, steer, lean rate, steer rate) at speed v."""
    Minv = np.linalg.inv(M)
    return np.block([
        [np.zeros((2, 2)), np.eye(2)],
        [-Minv @ (G * K0 + v * v * K2), -Minv @ (v * C1)],
    ])


def eigenvalues(v):
    return np.linalg.eigvals(state_matrix(v))


def is_self_stable(v):
    return eigenvalues(v).real.max() < 0


def simulate(v, x0, duration, dt=0.001):
    """Integrate the linear model from x0; returns times and an (n, 4) state array."""
    A = state_matrix(v)
    # Exact discretization of a linear system: x[k+1] = exp(A dt) x[k].
    w, V = np.linalg.eig(A)
    step = (V @ np.diag(np.exp(w * dt)) @ np.linalg.inv(V)).real
    n = int(round(duration / dt)) + 1
    xs = np.empty((n, 4))
    xs[0] = x0
    for k in range(1, n):
        xs[k] = step @ xs[k - 1]
    return np.arange(n) * dt, xs
