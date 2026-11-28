"""Week 1 check: the bike alone, against the benchmark bicycle.

Prints the fitted eigenvalues next to the paper's, finds the shove that knocks
the balanced bike down, and records four clips to runs/bike_alone/.

    uv run python checks/bike_alone.py            # report and videos
    uv run python checks/bike_alone.py --no-video
"""

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from thinking_faster import bike, bike_checks, whipple

OUT = Path(__file__).resolve().parents[1] / "runs" / "bike_alone"
FPS = 30
W, H = 1280, 720


def wobble(r):
    """Whether the lean is dying out or building, over a ride that hasn't fallen yet."""
    t, phi = np.array(r.times), np.abs(np.array(r.leans))
    early, late = phi[(t >= 2) & (t < 5)].max(), phi[t >= r.duration - 3].max()
    return f"up after {r.duration:.0f} s, wobble {'dying out' if late < early else 'growing'} ({np.degrees(early):.1f} -> {np.degrees(late):.1f} deg)"


def report(model, data):
    lines = ["Eigenvalues, MuJoCo fit vs. benchmark paper (1/s)", ""]
    lines.append(f"{'speed':>6}  {'weave (sim)':>18}  {'weave (paper)':>18}  {'capsize (sim)':>13}  {'capsize (paper)':>15}")
    for v in [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 8.0]:
        e, r = bike_checks.fit_eigenvalues(model, data, v), whipple.eigenvalues(v)
        # Below 5 m/s capsize isn't the slowest mode and the fit can't see it.
        cs, cp = (f"{bike_checks.capsize(e):>13.3f}", f"{bike_checks.capsize(r):>15.3f}") if v >= 5 else (f"{'-':>13}", f"{'-':>15}")
        lines.append(f"{v:>6.1f}  {bike_checks.weave(e):>18.3f}  {bike_checks.weave(r):>18.3f}  {cs}  {cp}")

    lines += ["", "Riding with no control (stays up only inside 4.29-6.02 m/s in the paper)"]
    for v in [3.0, 4.0, 5.0, 5.5, 7.0]:
        r = bike_checks.ride(model, data, v, controlled=False)
        lines.append(f"  {v:.1f} m/s: " + (wobble(r) if r.stayed_up else f"falls after {r.duration:.1f} s"))

    lines += ["", f"Balance controller at 20 Hz, steer torque limit {bike_checks.STEER_LIMIT:.0f} N m"]
    for v in [2.0, 3.0, 5.0, 7.0]:
        r = bike_checks.ride(model, data, v)
        lines.append(f"  {v:.1f} m/s: " + (f"stays up, max lean {np.degrees(r.max_lean):.1f} deg" if r.stayed_up else "falls"))

    lo, hi = 0.0, 4000.0  # bisect the shove (N for 0.1 s) that knocks it down at 3 m/s
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bike_checks.ride(model, data, 3.0, shove=mid).stayed_up else (lo, mid)
    lines.append(f"  shove that knocks it down at 3 m/s: {hi:.0f} N for 0.1 s ({hi * 0.1:.0f} N s)")
    return "\n".join(lines)


def record(model, data, path, speed, after_fall=1.5, **ride_kw):
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = -35, -14, 4.5  # behind and to the left
    frame = model.body("frame").id
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)],
        stdin=subprocess.PIPE)
    next_frame = [0.0]

    def grab(t):
        if t >= next_frame[0]:
            cam.lookat[:] = data.xpos[frame] + [0.4, 0, 0]
            renderer.update_scene(data, cam)
            ffmpeg.stdin.write(renderer.render().tobytes())
            next_frame[0] += 1 / FPS

    r = bike_checks.ride(model, data, speed, on_step=grab, **ride_kw)
    if not r.stayed_up:  # keep filming the fall
        data.ctrl[:] = 0
        t0 = r.duration
        for k in range(int(after_fall / model.opt.timestep)):
            mujoco.mj_step(model, data)
            grab(t0 + k * model.opt.timestep)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    model, data = bike.make("benchmark")
    OUT.mkdir(parents=True, exist_ok=True)

    text = report(model, data)
    print(text)
    (OUT / "report.txt").write_text(text + "\n")
    if args.no_video:
        return

    clips = [
        ("1_no_control_5ms_stays_up.mp4", dict(speed=5.0, controlled=False, duration=8.0)),
        ("2_no_control_3ms_falls.mp4", dict(speed=3.0, controlled=False, duration=8.0)),
        ("3_balanced_3ms_shove_800N.mp4", dict(speed=3.0, shove=800, duration=8.0)),
        ("4_balanced_3ms_shove_1500N.mp4", dict(speed=3.0, shove=1500, duration=8.0)),
    ]
    for name, kw in clips:
        r = record(model, data, OUT / name, **kw)
        print(f"{name}: {'stayed up' if r.stayed_up else f'fell after {r.duration:.1f} s'}", file=sys.stderr)
    print(f"videos in {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
