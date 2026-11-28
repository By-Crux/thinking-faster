"""Throughput of the Menagerie G1 on CPU: one process, then N in parallel."""
import multiprocessing as mp
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

XML = str(Path(__file__).resolve().parent.parent / "third_party/mujoco_menagerie/unitree_g1/scene.xml")
SECONDS = 5.0


def run(_):
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    lo, hi = model.actuator_ctrlrange.T
    steps = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < SECONDS:
        # New random targets every 10 steps, reset when it has fallen over.
        data.ctrl[:] = rng.uniform(lo, hi) * 0.3
        for _ in range(10):
            mujoco.mj_step(model, data)
        steps += 10
        if data.qpos[2] < 0.3:
            mujoco.mj_resetData(model, data)
    return steps / (time.perf_counter() - t0)


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(XML)
    print(f"G1: {model.nq} qpos, {model.nu} actuators, timestep {model.opt.timestep * 1000:.1f} ms")
    single = run(0)
    print(f"1 process: {single:,.0f} steps/s ({single * model.opt.timestep:,.0f}x real time)")
    for n in [int(a) for a in sys.argv[1:]]:
        with mp.Pool(n) as pool:
            rates = pool.map(run, range(n))
        total = sum(rates)
        print(f"{n} processes: {total:,.0f} steps/s total ({total * model.opt.timestep:,.0f}x real time)")
