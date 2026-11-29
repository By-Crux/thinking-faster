# The controllers the models wrote

Every Arm 2 controller, exactly as its session submitted it and as it was scored: Claude Opus 5.5's nine
scored sessions (`solid-<setup>-<k>`) and the six side checks (`-fable`, `-astra`). Each folder is the session's
`submitted/` folder from `arm2-sessions.tar.gz` in the released logs, where the transcripts and practice rides
are; machine paths in it were scrubbed for release, as that archive's README describes.

The harness started each session with three files: a starter `controller.py`, `robot.md` (each joint's range,
torque limit and starting target) and `state_example.json` (the state at the start of a ride). Everything else,
and `controller.py` as submitted, the model wrote. The simulator calls `control(state)` in `controller.py` 20
times a second; the other Python files are its modules or offline tools. `submitted.json` records the practice
rides used and the session's wall time.

| Folder | Model | Setup | Test rides finished, inside the practice range | Beyond it | Carries the G1's link offsets |
|---|---|---|---|---|---|
| [`solid-bolted-1`](solid-bolted-1/code/) | Claude Opus 5.5 | Bolted e-bike | 14 of 14 | 11 of 14 | Yes, offline, to build a table (`g1kin.py`) |
| [`solid-bolted-2`](solid-bolted-2/code/) | Claude Opus 5.5 | Bolted e-bike | 14 of 14 | 10 of 14 | No |
| [`solid-bolted-3`](solid-bolted-3/code/) | Claude Opus 5.5 | Bolted e-bike | 14 of 14 | 11 of 14 | No |
| [`solid-free-1`](solid-free-1/code/) | Claude Opus 5.5 | Free e-bike | 12 of 14 | 5 of 14 | No |
| [`solid-free-2`](solid-free-2/code/) | Claude Opus 5.5 | Free e-bike | 14 of 14 | 4 of 14 | No |
| [`solid-free-3`](solid-free-3/code/) | Claude Opus 5.5 | Free e-bike | 13 of 14 | 4 of 14 | Yes, offline, to build a table (`fit_arm_ik.py`) |
| [`solid-free-pedal-1`](solid-free-pedal-1/code/) | Claude Opus 5.5 | Free pedaling | 13 of 14 | 4 of 14 | Yes, during the ride (`g1kin.py`) |
| [`solid-free-pedal-2`](solid-free-pedal-2/code/) | Claude Opus 5.5 | Free pedaling | 14 of 14 | 8 of 14 | Yes, during the ride (`kin.py`) |
| [`solid-free-pedal-3`](solid-free-pedal-3/code/) | Claude Opus 5.5 | Free pedaling | 14 of 14 | 10 of 14 | Yes, during the ride (`g1kin.py`) |
| [`solid-bolted-fable`](solid-bolted-fable/code/) | Claude Fable 5.2 | Bolted e-bike | 14 of 14 | 12 of 14 | No |
| [`solid-free-fable`](solid-free-fable/code/) | Claude Fable 5.2 | Free e-bike | 14 of 14 | 8 of 14 | No |
| [`solid-free-pedal-fable`](solid-free-pedal-fable/code/) | Claude Fable 5.2 | Free pedaling | 13 of 14 | 10 of 14 | No |
| [`solid-bolted-astra`](solid-bolted-astra/code/) | GPT 6.2 Astra | Bolted e-bike | 14 of 14 | 12 of 14 | No |
| [`solid-free-astra`](solid-free-astra/code/) | GPT 6.2 Astra | Free e-bike | 14 of 14 | 6 of 14 | No |
| [`solid-free-pedal-astra`](solid-free-pedal-astra/code/) | GPT 6.2 Astra | Free pedaling | 13 of 14 | 9 of 14 | No |

## The robot's geometry, from memory

The model was given no link lengths, and no session opened a model file. Still, 5 of Opus's nine
controllers, including all 3 on free pedaling, compute where the robot's hands and feet are from its
joint angles, using the link offsets of the published Unitree G1 model written out from memory. Checked against
the model the simulator loads (MuJoCo Menagerie's `unitree_g1/g1.xml`), every leg offset in the pedaling
controllers matches to the digit. So does every arm offset but the shoulder's: one controller puts both
shoulders 1 cm low, and two use the left shoulder's sideways offset for the right, 0.01 mm off.

The pedaling controllers use the geometry for inverse kinematics, solved during the ride or in tables built
before it: the feet follow the crank circle a little ahead of the measured crank angle, and the hands follow
the grips as the bar turns. The other two used it offline, to fit arm angles to each bar angle. None of them
carries the robot's masses or inertias; gains and the bike's response come from practice rides.
No side-check controller does this.

The prompt forbids simulators, model predictive control and hand-written rollouts of the bike's dynamics, and
says the simulator's model files are not available; it says nothing about the robot's geometry.
`paper/scripts/kinematics.py` regenerates this table and `data/kinematics.json` from these folders.

These controllers are released under the MIT License, as `code/` is.
