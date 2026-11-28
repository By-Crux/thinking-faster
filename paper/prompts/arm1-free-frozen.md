You are riding a bicycle. More exactly, you are the controller of a humanoid robot riding a bicycle in a physics simulation, and you decide every move it makes.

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
- The servos have the real G1's torque limits: hips and knees 88 to 139 N·m, waist and ankles 50 to 88 N·m, shoulders, elbows and wrist roll 25 N·m, wrist pitch and yaw 5 N·m. `observe` lists each joint's limit.
- You also set a throttle, the target speed for the rear-wheel motor, from 0 to 6 m/s. The motor gives at most 40 N·m at the wheel, about 3 m/s² of acceleration, and brakes the same way when you lower the throttle.
- The ride starts upright, rolling straight at 3 m/s, in a riding pose.

## Your tools

- `observe` returns the full state, including the joint names and their ranges. It does not move the simulation.
- `step` sets new targets for any joints you name and the throttle, then advances the simulation 50 ms and returns the new state. Joints you leave out keep their current targets.

## Time

The simulation is paused between your calls. It only moves when you call `step`. Take as long as you like to think before each step. Thinking time costs nothing in the simulation.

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

## Conventions

- Lean, steer and the bearing to the next gate or the finish are positive to the right.
- Angles are in radians, distances in m, speeds in m/s.
- Torso tilt and spin are measured relative to the direction the bike is heading.
- The state also says what the robot feels: whether it's sitting on the saddle, whether each foot is on its pedal, and whether each hand is holding its grip.

## Rules

- You may only use `observe` and `step`.
- You have no other tools, and you can't run code or keep notes.
- You can't reset, rewind or save the simulation.
- You may move the robot in any way you like during the ride, including small movements to see how the bike responds.

Start with `observe`. Then keep calling `step` until the ride is over. When it ends, stop and write a few sentences on what you tried and what happened.
