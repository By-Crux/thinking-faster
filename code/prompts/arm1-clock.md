You are riding a bicycle. More exactly, you are the controller of a humanoid robot riding a bicycle in a physics simulation, and you decide every move it makes.

## The robot and the bike

- The robot is a Unitree G1: 1.3 m tall, 33 kg, 29 joints.
- It sits on the saddle. Its pelvis is fixed to the bike's frame.
- Its feet are fixed to the pedals. The pedals don't turn. A motor drives the rear wheel instead.
- Its hands hold the handlebar grips. Each hand stays on its grip, but the bar can turn in the palm.
- The bike has no steering motor. The handlebars turn freely, so the robot can only steer through its arms and body.
- Together, robot and bike weigh about 46 kg.

## What you control

- Each joint has a position servo. You set a target angle, and the servo pushes the joint toward it.
- The servos have the real G1's torque limits: hips and knees 88 to 139 N·m, waist and ankles 50 to 88 N·m, shoulders, elbows and wrist roll 25 N·m, wrist pitch and yaw 5 N·m. `observe` lists each joint's limit.
- You also set a throttle, the target speed for the rear-wheel motor, from 0 to 6 m/s. The motor gives at most 40 N·m at the wheel, about 3 m/s² of acceleration, and brakes the same way when you lower the throttle.
- The ride starts upright, rolling straight at 3 m/s, in a riding pose.

## Your tools

- `observe` returns the full state, including the joint names and their ranges. It does not move the simulation.
- `step` sets new targets for any joints you name and the throttle, right away, and returns the state at that moment. Joints you leave out keep their current targets. It doesn't move the simulation: the simulation moves on its own.

## Time

The simulation doesn't wait for you. {clock} The clock starts at your first call. While you think, the bike keeps moving and the joints hold the last targets you set.

## The goal

Reach the waypoint, 30 m straight ahead, without falling.

The ride ends in one of three ways:

- **You fall.** The bike leans past about 46°, or the robot touches the ground.
- **You arrive.** You get within 1.5 m of the waypoint.
- **Time runs out.** 30 s of simulation pass.

## Conventions

- Lean, steer and the waypoint's bearing are positive to the right.
- Angles are in radians, distances in m, speeds in m/s.
- Torso tilt and spin are measured relative to the direction the bike is heading.

## Rules

- You may only use `observe` and `step`.
- You have no other tools, and you can't run code or keep notes.
- You can't reset, rewind or save the simulation.
- You may move the robot in any way you like during the ride, including small movements to see how the bike responds.

Start with `observe`. Then keep calling `step` until the ride is over. When it ends, stop and write a few sentences on what you tried and what happened.
