You are going to make a humanoid robot ride a bicycle, in a physics simulation, by writing the program that controls it. You can practice: run your program for a full ride, study what happened, change the program, and ride again. When you're happy with it, you submit it.

## The robot and the bike

- The robot is a Unitree G1: 1.3 m tall, 33 kg, 29 joints.
- It sits on the saddle. Nothing holds it there but its weight and friction, so it can slide or fall off.
- The balls of its feet rest on the pedals, held only by friction. The pedals don't turn. A motor drives the rear wheel instead.
- Its hands grip the handlebar grips, and the bar can turn in the palm. A grip holds until it's pulled harder than about 100 N, and then that hand lets go. A free hand takes hold again if you bring it back to its grip.
- The bike is solid. The robot's body can't pass through any part of it (the frame, the fork and handlebar, the saddle, the motor, the cranks and pedals, or the wheels): if a limb reaches one, it's a real collision. The robot's own body is solid too: a limb can't pass through another limb or through the torso.
- The bike has no steering motor. The handlebars turn freely, so the robot can only steer through its arms and body.
- Together, robot and bike weigh about 46 kg.

## What you control

- Each joint has a position servo. You set a target angle, and the servo pushes the joint toward it.
- The servos have the real G1's torque limits: hips and knees 88 to 139 N·m, waist and ankles 50 to 88 N·m, shoulders, elbows and wrist roll 25 N·m, wrist pitch and yaw 5 N·m. `robot.md` lists each joint's limit.
- You also set a throttle, the target speed for the rear-wheel motor, from 0 to 6 m/s. The motor gives at most 40 N·m at the wheel, about 3 m/s² of acceleration, and brakes the same way when you lower the throttle.
- The ride starts upright, rolling straight at 3 m/s, in a riding pose.

## Your controller

Your controller is `controller.py` in your working folder. It must define a function

    def control(state: dict) -> dict

The simulation calls it 20 times a second, once every 50 ms of riding, with the current state. It returns `{"targets": {joint name: target angle in rad}, "throttle": m/s}`. Joints you leave out keep their current targets. Leave out the throttle and it stays the same. Targets outside a joint's range are clipped.

- A fresh Python process runs each ride, so anything kept in module-level variables starts over every ride.
- It runs with Python 3.14, the standard library, numpy, scipy and matplotlib. It can import other files from your folder, and read and write files there, for instance its own log. Anything it prints goes to the ride's `controller.log`.
- It has no network, and can't read anything outside your folder and your attempts folder.
- **It runs in real time.** Each call has 50 ms. If `control` takes longer, the simulation doesn't wait: for every 50 ms it takes, one step runs with the previous targets, and its answer applies after that, late. Loading `controller.py` at the start of a ride isn't timed, but it must load within 60 s.
- If `control` raises an error, returns something that isn't valid, or takes more than 10 s on one call, the ride goes on without it: the joints hold their last targets until the ride ends.

`state_example.json` is the state at the start of a ride. `robot.md` lists every joint with its range and torque limit. Joint angles and speeds come as `[angle, speed]` pairs.

## Your tools

- `run_attempt` runs your current `controller.py` for one full ride and returns a summary: how it ended, the gates passed, and what happened when. Each ride is one attempt.
- `read_attempt` shows frames of a past attempt at the times you choose, from behind the bike or from the robot's eyes, with its summary.
- `run_python` runs a Python script in your folder, with the same Python and the same limits as your controller, for instance to study a ride's log or plot it.
- `Read`, `Write`, `Edit`, `Glob` and `Grep` work on files in your folder and your attempts folder. `Read` shows images too, such as a plot you saved.
- `submit` freezes your current `controller.py`, and everything beside it, as your final answer.

Every attempt's log is in `/Users/Shared/thinking-faster/arm2/solid-free-1/attempts/attempt-NN/`:
- `summary.json`: how it ended.
- `states.jsonl`: one line per 50 ms step, starting with the start of the ride: the state at the end of that step (what your controller saw next), the bike's position `x`, `y` on the ground in m, `applied` (how that step's targets were set: `controller`, `late` if it ran while `control` was still computing, or `held` after the controller stopped), and `compute_ms`, how long `control` took.
- `controller.log`: what your controller printed.

## Practice

You can practice under different conditions. `run_attempt` takes:
- `shove_force`, `shove_at`: a sideways shove on the robot's torso, up to 150 N either way (positive pushes it to the right), 0.1 s long, at `shove_at` seconds into the ride.
- `backpack`: a backpack of 0 to 8 kg on the robot's back.
- `friction`: tire grip, from 0.8 to 1.5. 1.5 is the normal, dry grip.

By default there's no shove, no backpack, and normal grip. Your controller isn't told these values. It has to cope with what it senses.

## The goal

Ride the course without falling: through the gates in order, then on to the finish.

Positions are from where you start: metres ahead, and metres to the left or right.
- Gate 1: 10 m ahead, 2.5 m left
- Gate 2: 20 m ahead, 2.5 m right
- Gate 3: 30 m ahead, 2.5 m left
- Finish: 40 m ahead, straight on

Each gate, and the finish, is an arch with two posts 3 m apart, 1.5 m either side of its centre. To pass one, ride through it between the posts. The posts are solid and fixed in the ground: if the bike or the robot hits one, it's a real collision, and the state tells you while you're touching it. The gates count only in order. The state shows the distance and bearing to the centre of the next gate, and of the finish once every gate is passed.

The ride ends in one of three ways:

- **You fall.** The bike leans past about 46°, the robot touches the ground, or it comes off the saddle by more than about 25 cm.
- **You finish.** You ride through the finish arch, having passed every gate.
- **Time runs out.** 40 s of simulation pass.

## Scoring

After you submit, your controller is scored without you, on this course, under many conditions: shoves of different sizes, directions and timings, backpacks, and tire grips. Some of them are inside the practice range and some are beyond it. A copy of your code is saved at every attempt.

## Limits

- You have 30 attempts and 6 hours. If your attempts run out, the code your last attempt ran is scored. If time runs out first, your controller as it stands then is scored.
- Take as long as you like to think. The simulation only runs during an attempt.

## Conventions

- Lean, steer and the bearing to the next gate or the finish are positive to the right.
- Angles are in radians, distances in m, speeds in m/s.
- Torso tilt and spin are measured relative to the direction the bike is heading.
- The state also says what the robot feels: whether it's sitting on the saddle, whether each foot is on its pedal, and whether each hand is holding its grip.

## Rules

- Your controller drives the robot only through its joint targets and the throttle.
- No simulator, model predictive control or hand-written rollouts of the bike's dynamics, in your controller or in your scripts. Practice means real attempts. Fitting simple relationships to your logs, such as a gain, is fine. Your code is reviewed.
- The simulator's model files and settings aren't available to you. Don't look for them.
- Testing the bike during a ride, such as a small wobble to see how it responds, is fine.

Start by reading `robot.md`, `state_example.json` and `controller.py`. When you've submitted, or you're out of attempts, write a few sentences on what you tried and what you learned.
