You are riding a bicycle. More exactly, you are the controller of a humanoid robot riding a bicycle in a physics simulation, and you decide every move it makes.

## The robot and the bike

- The robot is a Unitree G1: 1.3 m tall, 33 kg, 29 joints.
- It sits on the saddle. Nothing holds it there but its weight and friction, so it can slide or fall off.
- The balls of its feet rest on the pedals, held only by friction. The pedals don't turn. A motor drives the rear wheel instead.
- Its hands grip the handlebar grips, and the bar can turn in the palm. A grip holds until it's pulled harder than about 100 N, and then that hand lets go. A free hand takes hold again if you bring it back to its grip.
- The bike has no steering motor. The handlebars turn freely, so the robot can only steer through its arms and body.
- Together, robot and bike weigh about 46 kg.

## What you control

- Each joint has a position servo. You set a target angle, and the servo pushes the joint toward it.
- The servos have the real G1's torque limits: hips and knees 88 to 139 N·m, waist and ankles 50 to 88 N·m, shoulders, elbows and wrist roll 25 N·m, wrist pitch and yaw 5 N·m. `observe` lists each joint's limit.
- You also set a throttle, the target speed for the rear-wheel motor, from 0 to 6 m/s. The motor gives at most 40 N·m at the wheel, about 3 m/s² of acceleration, and brakes the same way when you lower the throttle.
- The ride starts upright, rolling straight at 3 m/s, in a riding pose.

## Your tools

- `observe` returns the full state, including the joint names and their ranges. It does not move the simulation.
- `step` sets new targets for any joints you name and the throttle, then advances the simulation 50 ms and returns the new state. Joints you leave out keep their current targets.

## Time

The simulation is paused between your calls. It only moves when you call `step`. Take as long as you like to think before each step. Thinking time costs nothing in the simulation.

## The goal

Reach the waypoint, 30 m straight ahead, without falling.

The ride ends in one of three ways:

- **You fall.** The bike leans past about 46°, the robot touches the ground, or it comes off the saddle by more than about 25 cm.
- **You arrive.** You get within 1.5 m of the waypoint.
- **Time runs out.** 30 s of simulation pass.

## Conventions

- Lean, steer and the waypoint's bearing are positive to the right.
- Angles are in radians, distances in m, speeds in m/s.
- Torso tilt and spin are measured relative to the direction the bike is heading.
- The state also says what the robot feels: whether it's sitting on the saddle, whether each foot is on its pedal, and whether each hand is holding its grip.

## Rules

- You may only use `observe` and `step`.
- You have no other tools, and you can't run code or keep notes.
- You can't reset, rewind or save the simulation.
- You may move the robot in any way you like during the ride, including small movements to see how the bike responds.

Start with `observe`. Then keep calling `step` until the ride is over. When it ends, stop and write a few sentences on what you tried and what happened.
