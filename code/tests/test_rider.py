import mujoco
import numpy as np
import pytest

from thinking_faster import bike, env, rider


@pytest.fixture(scope="module")
def sim():
    return rider.make()


def test_pose_reaches_grips_and_pedals():
    pose, residual = rider.solve_pose()
    assert residual < 1e-3
    assert abs(pose["waist_yaw_joint"]) < 0.01 and abs(pose["waist_roll_joint"]) < 0.01


def test_pose_is_comfortable(sim):
    # No joint pinned at its limit, and wrists near straight apart from turning the palm down.
    m, _ = sim
    pose, _ = rider.solve_pose()
    for name, q in pose.items():
        lo, hi = m.jnt_range[m.joint(name).id]
        assert min(q - lo, hi - q) > 0.05, name
    for side in rider.SIDES:
        assert abs(pose[f"{side}_wrist_pitch_joint"]) < 0.3 and abs(pose[f"{side}_wrist_yaw_joint"]) < 0.3


def test_holds_are_exact_at_the_ride_pose(sim):
    m, d = sim
    mujoco.mj_resetDataKeyframe(m, d, m.key("ride").id)
    mujoco.mj_forward(m, d)
    eq = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    assert eq.sum() == 2 * 3 + 2 * 6  # hands pinned (position), feet welded (position and orientation)
    assert np.abs(d.efc_pos[eq]).max() < 1e-6


def test_the_arms_can_turn_the_bars():
    # Holding the bike upright, push one shoulder forward and pull the other back.
    ride = env.Ride()
    m, d = ride.model, ride.data
    ride.targets[ride.joints.index("left_shoulder_pitch_joint")] += 0.3
    ride.targets[ride.joints.index("right_shoulder_pitch_joint")] -= 0.3
    ride._apply()
    for _ in range(250):
        mujoco.mj_step(m, d)
        d.qpos[1], d.qpos[3:7] = 0.0, (1, 0, 0, 0)
        d.qvel[1], d.qvel[3:6] = 0.0, 0.0
    assert bike.steer(m, d) < np.radians(-5)  # left hand back, right forward: the bars turn left


def test_controls_are_the_g1_joints_and_the_drive(sim):
    m, _ = sim
    names = [m.actuator(i).name for i in range(m.nu)]
    assert names[0] == "drive" and len(names) == 30 and "steer" not in names


def test_weight(sim):
    m, _ = sim
    assert 44 < m.body_mass.sum() < 47  # ~12 kg bike + 33 kg G1


def test_a_frozen_rider_falls(sim):
    # Arms locked on the bars lock the steering, so nothing keeps it up.
    m, d = sim
    bike.roll_off(m, d, 4.0, lean_rate=0.1, key="ride")
    for _ in range(4000):
        mujoco.mj_step(m, d)
    assert abs(bike.lean(m, d)) > 1.0
