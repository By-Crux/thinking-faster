"""Checks that the MuJoCo bike behaves like the benchmark bicycle.

Two kinds: fit the bike's own lean/steer eigenvalues from a short ride and
compare them with the paper's, and ride it under a simple 20 Hz balance
controller to show it can be held up and that a big enough shove knocks it
down. The controller is a test fixture, not one of the arms.
"""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from thinking_faster import bike

CONTROL_DT = 0.05  # 20 Hz, the experiment's control rate
FALLEN = 1.0  # rad of lean

# Steer torque (paper's sign) on (lean, steer, lean rate, steer rate). Chosen on
# the linear model so every speed from 2 to 8 m/s is stable with a 50 ms hold.
BALANCE_GAINS = np.array([548.7, -36.5, 82.5, -5.0])
STEER_LIMIT = 30.0  # N m


def fit_eigenvalues(model, data, speed, duration=3.0):
    """Ride freely from a small lean rate and least-squares fit the linear lean/steer model."""
    bike.roll_off(model, data, speed, lean_rate=0.15)
    dt = model.opt.timestep
    n = int(round(duration / dt))
    q = np.empty((n, 2))
    for k in range(n):
        mujoco.mj_step(model, data)
        q[k] = bike.lean(model, data), bike.steer(model, data)
    qd = np.gradient(q, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    keep = slice(50, n - 50)  # the ends of a finite difference are noisy
    B, *_ = np.linalg.lstsq(np.hstack([q, qd])[keep], qdd[keep], rcond=None)
    A = np.block([[np.zeros((2, 2)), np.eye(2)], [B.T]])
    return np.linalg.eigvals(A)


def weave(eigs):
    """The oscillating mode."""
    return eigs[np.argmax(np.abs(eigs.imag))]


def capsize(eigs):
    """The slow real mode: the real eigenvalue closest to zero."""
    real = eigs[np.abs(eigs.imag) < 1e-9].real
    return real[np.argmin(np.abs(real))]


@dataclass
class Ride:
    stayed_up: bool
    duration: float
    max_lean: float
    times: list = field(default_factory=list)
    leans: list = field(default_factory=list)


def ride(model, data, speed, controlled=True, shove=0.0, shove_at=2.0, shove_for=0.1,
         duration=10.0, lean_rate=0.3, on_step=None):
    """Ride straight at `speed`. A shove pushes the frame's center of mass to the right, in newtons."""
    bike.roll_off(model, data, speed, lean_rate=lean_rate)
    frame = model.body("frame").id
    steer = model.actuator("steer").id
    every = int(round(CONTROL_DT / model.opt.timestep))
    n = int(round(duration / model.opt.timestep))
    out = Ride(True, duration, 0.0)
    for k in range(n):
        t = k * model.opt.timestep
        if controlled and k % every == 0:
            x = np.array([bike.lean(model, data), bike.steer(model, data),
                          bike.lean_rate(model, data), bike.steer_rate(model, data)])
            # The paper's steer torque is right-positive; MuJoCo's joint is left-positive.
            data.ctrl[steer] = -np.clip(BALANCE_GAINS @ x, -STEER_LIMIT, STEER_LIMIT)
        # MuJoCo's y points left, so a push to the right is -y. xfrc_applied acts at the body's center of mass.
        data.xfrc_applied[frame, 1] = -shove if shove_at <= t < shove_at + shove_for else 0.0
        mujoco.mj_step(model, data)
        phi = bike.lean(model, data)
        out.max_lean = max(out.max_lean, abs(phi))
        if k % 10 == 0:
            out.times.append(t)
            out.leans.append(phi)
        if on_step:
            on_step(t)
        if abs(phi) > FALLEN:
            out.stayed_up, out.duration = False, t
            break
    data.xfrc_applied[frame] = 0
    return out
