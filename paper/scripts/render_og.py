"""The project page's link-preview image: the G1 riding the slalom, re-simulated from a logged ride.

    uv run --with pillow python paper/scripts/render_og.py <ride folder> <time s> [<time s> ...]

Replays the ride's logged targets (as thinking_faster.video does) to each time and renders a clean 1200x630
frame from in front and to the side, with no telemetry, into site/assets/img/og-<time>.png. Not part of the
frozen code; it only replays a ride.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from thinking_faster.env import Ride
from thinking_faster.video import conditions_of

W, H = 1200, 630
OUT = Path(__file__).resolve().parents[2] / "site/assets/img"


def main():
    run = Path(sys.argv[1]).resolve()
    want = sorted(float(t) for t in sys.argv[2:])
    log = np.load(run / "trajectory.npz")
    ride = Ride(conditions_of(run))
    m, d = ride.model, ride.data
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H  # the in-memory model only
    rend = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    frame = m.body("frame").id

    def shoot(t):
        h = ride._heading()
        cam.lookat[:] = d.xpos[frame] + [0.35 * np.cos(h), 0.35 * np.sin(h), 0.55]
        cam.azimuth, cam.elevation, cam.distance = np.degrees(h) + 150, -7, 2.9  # ahead of the rider, to its left
        rend.update_scene(d, cam)
        Image.fromarray(rend.render()).save(OUT / f"og-{t:g}.png")
        print("wrote", OUT / f"og-{t:g}.png")

    def grab():
        while want and d.time >= want[0] - 1e-9:
            shoot(want.pop(0))

    grab()
    for i in range(1, len(log["time"])):
        if not want:
            break
        ride.step(log["targets"][i], float(log["throttle"][i]), on_physics_step=grab)


if __name__ == "__main__":
    main()
