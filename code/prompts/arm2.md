You are going to make a humanoid robot ride a bicycle, in a physics simulation, by writing the program that controls it. You can practice: run your program for a full ride, study what happened, change the program, and ride again. When you're happy with it, you submit it.

{robot}

{control}

## Your controller

Your controller is `controller.py` in your working folder. It must define a function

    def control(state: dict) -> dict

The simulation calls it 20 times a second, once every 50 ms of riding, with the current state. It returns `{{"targets": {{joint name: target angle in rad}}, "throttle": m/s}}`. Joints you leave out keep their current targets. Leave out the throttle and it stays the same. Targets outside a joint's range are clipped.

- A fresh Python process runs each ride, so anything kept in module-level variables starts over every ride.
- It runs with Python 3.14, the standard library, numpy, scipy and matplotlib. It can import other files from your folder, and read and write files there, for instance its own log. Anything it prints goes to the ride's `controller.log`.
- It has no network, and can't read anything outside your folder and your attempts folder.
- **It runs in real time.** Each call has 50 ms. If `control` takes longer, the simulation doesn't wait: for every 50 ms it takes, one step runs with the previous targets, and its answer applies after that, late. Loading `controller.py` at the start of a ride isn't timed, but it must load within {load} s.
- If `control` raises an error, returns something that isn't valid, or takes more than {hang} s on one call, the ride goes on without it: the joints hold their last targets until the ride ends.

`state_example.json` is the state at the start of a ride. `robot.md` lists every joint with its range and torque limit. Joint angles and speeds come as `[angle, speed]` pairs.

## Your tools

- `run_attempt` runs your current `controller.py` for one full ride and returns a summary: how it ended, the gates passed, and what happened when. Each ride is one attempt.
- `read_attempt` shows frames of a past attempt at the times you choose, from behind the bike or from the robot's eyes, with its summary.
- `run_python` runs a Python script in your folder, with the same Python and the same limits as your controller, for instance to study a ride's log or plot it.
- `Read`, `Write`, `Edit`, `Glob` and `Grep` work on files in your folder and your attempts folder. `Read` shows images too, such as a plot you saved.
- `submit` freezes your current `controller.py`, and everything beside it, as your final answer.

Every attempt's log is in `{attempts_dir}/attempt-NN/`:
- `summary.json`: how it ended.
- `states.jsonl`: one line per 50 ms step, starting with the start of the ride: the state at the end of that step (what your controller saw next), the bike's position `x`, `y` on the ground in m, `applied` (how that step's targets were set: `controller`, `late` if it ran while `control` was still computing, or `held` after the controller stopped), and `compute_ms`, how long `control` took.
- `controller.log`: what your controller printed.

## Practice

You can practice under different conditions. `run_attempt` takes:
- `shove_force`, `shove_at`: a sideways shove on the robot's torso, up to {shove} N either way (positive pushes it to the right), 0.1 s long, at `shove_at` seconds into the ride.
- `backpack`: a backpack of 0 to {backpack} kg on the robot's back.
- `friction`: tire grip, from {friction_lo} to {friction_hi}. {friction_hi} is the normal, dry grip.

By default there's no shove, no backpack, and normal grip. Your controller isn't told these values. It has to cope with what it senses.

{goal}

## Scoring

After you submit, your controller is scored without you, on this course, under many conditions: shoves of different sizes, directions and timings, backpacks, and tire grips. Some of them are inside the practice range and some are beyond it. A copy of your code is saved at every attempt.

## Limits

- You have {attempts} attempts and {hours} hours. If your attempts run out, the code your last attempt ran is scored. If time runs out first, your controller as it stands then is scored.
- Take as long as you like to think. The simulation only runs during an attempt.

{conventions}

## Rules

- Your controller drives the robot only through its joint targets{throttle_rule}.
- No simulator, model predictive control or hand-written rollouts of the bike's dynamics, in your controller or in your scripts. Practice means real attempts. Fitting simple relationships to your logs, such as a gain, is fine. Your code is reviewed.
- The simulator's model files and settings aren't available to you. Don't look for them.
- Testing the bike during a ride, such as a small wobble to see how it responds, is fine.

Start by reading `robot.md`, `state_example.json` and `controller.py`. When you've submitted, or you're out of attempts, write a few sentences on what you tried and what you learned.
