"""Fable 5.2 on free pedaling, frozen time: crank turns on its first ride and restart, and how many steps the
restart replayed the first ride exactly. Run on the Mini from the project: .venv/bin/python fable_restart.py
Not part of the frozen code; it only reads the ride folder.
"""
import numpy as np, math
from thinking_faster.env import Ride, Conditions
r = Ride(Conditions(mount="free-pedal")); adr = r.model.joint("crank").qposadr[0]
base = "runs/solid-arm1/free-pedal-fable-frozen/"
first = None
for name, f in (("first ride", "trajectory.npz"), ("restart", "restart/trajectory.npz")):
    z = np.load(base + f, allow_pickle=True); a = z["qpos"][:, adr]
    d = (np.diff(a) + math.pi) % (2 * math.pi) - math.pi
    fw, bk = d[d > 0].sum() / 2 / math.pi, -d[d < 0].sum() / 2 / math.pi
    sp = np.hypot(np.diff(z["x"]), np.diff(z["y"])) / np.diff(z["time"])
    print(f"{name}: ends {z['time'][-1]:.2f} s, crank fwd {fw:.2f} back {bk:.2f} turns, speed min {sp.min():.2f} mean {sp.mean():.2f}")
    if first is None:
        first = z["targets"]
    else:
        n = min(len(first), len(z["targets"])); same = np.all(np.isclose(first[:n], z["targets"][:n], atol=1e-6), axis=1)
        div = int(np.argmin(same)) if not same.all() else n
        # row 0 of targets is the starting pose, not a command: the replayed commands are rows 1 to div - 1
        print(f"  restart replayed the first ride's commands exactly for {div - 1} steps; they differ from t = {z['time'][div]:.2f} s")
