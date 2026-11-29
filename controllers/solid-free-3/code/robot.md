# The robot's joints

The 29 joints, in the order the state lists them, with each servo's target range, its torque limit, and its target at the start of a ride (the riding pose).

| joint | range (rad) | torque limit (N·m) | starting target (rad) |
|---|---|---|---|
| left_hip_pitch_joint | -2.531 to +2.880 | 88 | -0.740 |
| left_hip_roll_joint | -0.524 to +2.967 | 139 | -0.007 |
| left_hip_yaw_joint | -2.758 to +2.758 | 88 | -0.021 |
| left_knee_joint | -0.087 to +2.880 | 139 | +1.622 |
| left_ankle_pitch_joint | -0.873 to +0.524 | 50 | +0.106 |
| left_ankle_roll_joint | -0.262 to +0.262 | 50 | -0.022 |
| right_hip_pitch_joint | -2.531 to +2.880 | 88 | -0.985 |
| right_hip_roll_joint | -2.967 to +0.524 | 139 | -0.001 |
| right_hip_yaw_joint | -2.758 to +2.758 | 88 | +0.016 |
| right_knee_joint | -0.087 to +2.880 | 139 | +1.241 |
| right_ankle_pitch_joint | -0.873 to +0.524 | 50 | +0.109 |
| right_ankle_roll_joint | -0.262 to +0.262 | 50 | +0.016 |
| waist_yaw_joint | -2.618 to +2.618 | 88 | +0.000 |
| waist_roll_joint | -0.520 to +0.520 | 50 | -0.000 |
| waist_pitch_joint | -0.520 to +0.520 | 50 | +0.250 |
| left_shoulder_pitch_joint | -3.089 to +2.670 | 25 | +0.092 |
| left_shoulder_roll_joint | -1.588 to +2.252 | 25 | +0.346 |
| left_shoulder_yaw_joint | -2.618 to +2.618 | 25 | +0.088 |
| left_elbow_joint | -1.047 to +2.094 | 25 | -0.206 |
| left_wrist_roll_joint | -1.972 to +1.972 | 25 | +1.210 |
| left_wrist_pitch_joint | -1.614 to +1.614 | 5 | -0.037 |
| left_wrist_yaw_joint | -1.614 to +1.614 | 5 | +0.168 |
| right_shoulder_pitch_joint | -3.089 to +2.670 | 25 | +0.092 |
| right_shoulder_roll_joint | -2.252 to +1.588 | 25 | -0.346 |
| right_shoulder_yaw_joint | -2.618 to +2.618 | 25 | -0.088 |
| right_elbow_joint | -1.047 to +2.094 | 25 | -0.206 |
| right_wrist_roll_joint | -1.972 to +1.972 | 25 | -1.210 |
| right_wrist_pitch_joint | -1.614 to +1.614 | 5 | -0.037 |
| right_wrist_yaw_joint | -1.614 to +1.614 | 5 | -0.168 |
