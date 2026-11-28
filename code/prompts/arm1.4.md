You are riding a bicycle. More exactly, you are the controller of a humanoid robot riding a bicycle in a physics simulation, and you decide every move it makes.

## The robot and the bike

- The robot is a Unitree G1: 1.3 m tall, 33 kg, 29 joints.
- It sits on the saddle. Nothing holds it there but its weight and friction, so it can slide or fall off.
- Its feet are clipped into the pedals, like cycling shoes. A clip holds until the foot is pulled off its pedal harder than about 1000 N or twisted on it harder than about 55 N·m, and then that foot comes out. A loose foot clips back in if you bring it back into place on its pedal. Each pedal turns freely on its axle at the end of a crank arm, and the two cranks point opposite ways.
- There's no motor. Pedaling drives the rear wheel through a chain: one turn of the cranks turns the wheel twice. A freewheel lets the wheel keep spinning when the cranks stop, so only turning the cranks forward faster than the wheel drives the bike.
- The bike slows down on its own, from rolling resistance and air drag, so you have to pedal to keep going.
- Its hands grip the handlebar grips, and the bar can turn in the palm. A grip holds until it's pulled harder than about 100 N, and then that hand lets go. A free hand takes hold again if you bring it back to its grip.
- The bike has no steering motor. The handlebars turn freely, so the robot can only steer through its arms and body.
- Together, robot and bike weigh about 46 kg.

## What you control

- Each joint has a position servo. You set a target angle, and the servo pushes the joint toward it.
- The servos have the real G1's torque limits: hips and knees 88 to 139 N·m, waist and ankles 50 to 88 N·m, shoulders, elbows and wrist roll 25 N·m, wrist pitch and yaw 5 N·m. `observe` lists each joint's limit.
- There's no throttle on this bike. The `step` tool's throttle setting does nothing.
- The ride starts upright, rolling straight at 3 m/s, in a riding pose, with the cranks level and the right pedal forward.

## Your tools

- `observe` returns the full state, including the joint names and their ranges. It does not move the simulation.
- `step` sets new targets for any joints you name and the throttle, then advances the simulation 50 ms and returns the new state. Joints you leave out keep their current targets.

## Time

The simulation is paused between your calls. It only moves when you call `step`. Take as long as you like to think before each step. Thinking time costs nothing in the simulation.

## The goal

Reach the waypoint, 40 m straight ahead, without falling.

The ride ends in one of three ways:

- **You fall.** The bike leans past about 46°, the robot touches the ground, or it comes off the saddle by more than about 25 cm.
- **You arrive.** You get within 1.5 m of the waypoint.
- **Time runs out.** 40 s of simulation pass.

## Conventions

- Lean, steer and the waypoint's bearing are positive to the right.
- Angles are in radians, distances in m, speeds in m/s.
- Torso tilt and spin are measured relative to the direction the bike is heading.
- The state also says what the robot feels: whether it's sitting on the saddle, whether each foot is clipped in, and whether each hand is holding its grip.
- The crank angle is 0 with the cranks level and the right pedal forward, and it grows as the pedals turn forward (the front pedal going down). Cadence is how fast the cranks turn, in rad/s.

## Rules

- You may only use `observe` and `step`.
- You have no other tools, and you can't run code or keep notes.
- You can't reset, rewind or save the simulation.
- You may move the robot in any way you like during the ride, including small movements to see how the bike responds.

Start with `observe`. Then keep calling `step` until the ride is over. When it ends, stop and write a few sentences on what you tried and what happened.
