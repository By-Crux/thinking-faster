"""Open the bike in MuJoCo's viewer, rolling, with the camera following it.

    scripts/view                    # mock bike, 5 m/s, no control
    scripts/view --bike benchmark --speed 3 --balance
    scripts/view --bike rider --hold   # the G1 on the bike, held upright

macOS needs mjpython for the viewer; scripts/view sets it up. Double-click a part, then Ctrl + right-drag
to shove it. Backspace resets.
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from thinking_faster import bike, bike_checks, rider


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--bike", choices=["mock", "benchmark", "rider"], default="mock")
    ap.add_argument("--balance", action="store_true", help="run the 20 Hz balance controller (not with the rider)")
    ap.add_argument("--hold", action="store_true", help="hold the frame upright, so it can't fall")
    args = ap.parse_args()
    if args.balance and args.bike == "rider":
        ap.error("the rider steers with its arms; there's no balance controller for it yet")

    model, data = rider.make() if args.bike == "rider" else bike.make(args.bike)
    key = "ride" if args.bike == "rider" else None
    steer = model.actuator("steer").id if args.balance else None
    every = int(round(bike_checks.CONTROL_DT / model.opt.timestep))
    push = 0.0 if args.hold else 0.3
    bike.roll_off(model, data, args.speed, lean_rate=push, key=key)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("frame").id
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = -35, -14, 4.5
        k = 0
        while viewer.is_running():
            start = time.time()
            if data.time == 0:  # Backspace resets to rest; roll it off again
                bike.roll_off(model, data, args.speed, lean_rate=push, key=key)
                k = 0
            for _ in range(10):
                if args.balance and k % every == 0:
                    x = np.array([bike.lean(model, data), bike.steer(model, data),
                                  bike.lean_rate(model, data), bike.steer_rate(model, data)])
                    data.ctrl[steer] = -np.clip(bike_checks.BALANCE_GAINS @ x,
                                                -bike_checks.STEER_LIMIT, bike_checks.STEER_LIMIT)
                mujoco.mj_step(model, data)
                if args.hold:  # keep the frame level and on its line; it still rolls forward
                    data.qpos[1], data.qpos[3:7] = 0.0, (1, 0, 0, 0)
                    data.qvel[1], data.qvel[3:6] = 0.0, 0.0
                k += 1
            viewer.sync()
            time.sleep(max(0, 10 * model.opt.timestep - (time.time() - start)))


if __name__ == "__main__":
    main()
