# The robot's joints

The 29 joints, in the order the state lists them, with each servo's target range, its torque limit, and its target at the start of a ride (the riding pose).

| joint | range (rad) | torque limit (N·m) | starting target (rad) |
|---|---|---|---|
| left_hip_pitch_joint | -2.531 to +2.880 | 88 | -0.789 |
| left_hip_roll_joint | -0.524 to +2.967 | 139 | -0.009 |
| left_hip_yaw_joint | -2.758 to +2.758 | 88 | -0.022 |
| left_knee_joint | -0.087 to +2.880 | 139 | +1.733 |
| left_ankle_pitch_joint | -0.873 to +0.524 | 50 | +0.064 |
| left_ankle_roll_joint | -0.262 to +0.262 | 50 | -0.024 |
| right_hip_pitch_joint | -2.531 to +2.880 | 88 | -1.183 |
| right_hip_roll_joint | -2.967 to +0.524 | 139 | +0.002 |
| right_hip_yaw_joint | -2.758 to +2.758 | 88 | +0.018 |
| right_knee_joint | -0.087 to +2.880 | 139 | +1.492 |
| right_ankle_pitch_joint | -0.873 to +0.524 | 50 | +0.002 |
| right_ankle_roll_joint | -0.262 to +0.262 | 50 | +0.018 |
| waist_yaw_joint | -2.618 to +2.618 | 88 | -0.000 |
| waist_roll_joint | -0.520 to +0.520 | 50 | +0.000 |
| waist_pitch_joint | -0.520 to +0.520 | 50 | +0.250 |
| left_shoulder_pitch_joint | -3.089 to +2.670 | 25 | +0.269 |
| left_shoulder_roll_joint | -1.588 to +2.252 | 25 | +0.345 |
| left_shoulder_yaw_joint | -2.618 to +2.618 | 25 | +0.237 |
| left_elbow_joint | -1.047 to +2.094 | 25 | -0.675 |
| left_wrist_roll_joint | -1.972 to +1.972 | 25 | +1.116 |
| left_wrist_pitch_joint | -1.614 to +1.614 | 5 | -0.023 |
| left_wrist_yaw_joint | -1.614 to +1.614 | 5 | +0.053 |
| right_shoulder_pitch_joint | -3.089 to +2.670 | 25 | +0.269 |
| right_shoulder_roll_joint | -2.252 to +1.588 | 25 | -0.345 |
| right_shoulder_yaw_joint | -2.618 to +2.618 | 25 | -0.237 |
| right_elbow_joint | -1.047 to +2.094 | 25 | -0.675 |
| right_wrist_roll_joint | -1.972 to +1.972 | 25 | -1.116 |
| right_wrist_pitch_joint | -1.614 to +1.614 | 5 | -0.023 |
| right_wrist_yaw_joint | -1.614 to +1.614 | 5 | -0.053 |
