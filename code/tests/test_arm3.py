import json

import numpy as np
import pytest

from thinking_faster import policy_io
from thinking_faster.arm2_server import conditions_for
from thinking_faster.env import Ride

SETUPS = ("bolted", "free", "pedal", "free-pedal")


COURSE = [(10, 2.5), (20, -2.5), (30, 2.5), (40, 0)]


def ride_for(setup):
    ride = Ride(conditions_for(setup))
    return ride, np.array([ride.pose[n] for n in ride.joints])


def features(state, ride, pose):
    return policy_io.features(state, ride.joints, pose, policy_io.Tracker(COURSE).update(state))


@pytest.mark.parametrize("setup", SETUPS)
def test_features_are_a_fixed_finite_vector_for_every_mount(setup):
    ride, pose = ride_for(setup)
    state = ride.step()
    x = features(state, ride, pose)
    assert x.shape == (policy_io.FEATURES,) and x.dtype == np.float32 and np.all(np.isfinite(x))


def test_features_read_the_same_after_a_json_round_trip():
    ride, pose = ride_for("free-pedal")
    state = ride.step()
    direct = features(state, ride, pose)
    assert np.array_equal(direct, features(json.loads(json.dumps(state)), ride, pose))


def test_the_riding_pose_reads_as_zero_offsets():
    ride, pose = ride_for("bolted")
    x = features(ride.observe(), ride, pose)
    assert np.allclose(x[-policy_io.JOINTS:], 0.0, atol=1e-6)  # targets minus pose, right after reset


def test_a_zero_action_holds_the_pose_at_start_speed():
    ride, pose = ride_for("bolted")
    reply = policy_io.command(np.zeros(policy_io.ACTIONS), ride.joints, pose, pedaling=False, state=ride.observe())
    assert reply["throttle"] == 3.0
    assert [reply["targets"][n] for n in ride.joints] == pytest.approx(list(pose))


def test_actions_are_clipped_smoothed_and_pedaling_has_no_throttle():
    ride, pose = ride_for("pedal")
    reply = policy_io.command(np.full(policy_io.ACTIONS, 5.0), ride.joints, pose, pedaling=True, state=ride.observe())
    assert reply["throttle"] is None
    step = policy_io.FOLLOW * policy_io.scales(ride.joints, True)  # from the pose, FOLLOW of the way to the clipped ask
    assert [reply["targets"][n] for n in ride.joints] == pytest.approx(list(pose + step))
    targets = pose.copy()
    for _ in range(40):  # held, the targets get there
        targets = policy_io.joint_targets(np.ones(policy_io.ACTIONS), pose, targets)
    assert targets == pytest.approx(pose + policy_io.ACTION_SCALE, abs=1e-5)


PITCH = ("hip_pitch", "knee", "ankle_pitch")


@pytest.mark.parametrize("setup", ("pedal", "free-pedal"))
def test_a_pedaling_policy_is_handed_no_stroke(setup):
    ride, pose = ride_for(setup)
    state = ride.step()
    still = policy_io.command(np.zeros(policy_io.ACTIONS), ride.joints, pose, True, state)
    assert still["throttle"] is None
    np.testing.assert_allclose([still["targets"][n] for n in ride.joints], pose, atol=1e-9)
    lead = np.zeros(policy_io.ACTIONS)
    lead[policy_io.JOINTS] = 1.0  # v1's lead: now it does nothing
    assert policy_io.command(lead, ride.joints, pose, True, state) == still


@pytest.mark.parametrize("setup", ("pedal", "free-pedal"))
def test_pedaling_legs_can_be_commanded_round_the_whole_stroke(setup):
    from thinking_faster import rider
    ride, pose = ride_for(setup)
    scale = policy_io.scales(ride.joints, True)
    _, poses = rider.pedal_cycle(mount=ride.mount)
    for name in poses[0]:
        i = ride.joints.index(name)
        swing = max(abs(p[name] - pose[i]) for p in poses)
        assert swing <= 0.75 * scale[i] + 0.02, name  # 0.75: what smoothing leaves of a swing at riding cadence
        assert scale[i] == (policy_io.PEDAL_LEG_SCALE if any(k in name for k in PITCH) else policy_io.ACTION_SCALE)


def test_only_pedaling_widens_the_legs():
    ride, _ = ride_for("free")
    assert np.all(policy_io.scales(ride.joints, False) == policy_io.ACTION_SCALE)
    widened = [n for n, s in zip(ride.joints, policy_io.scales(ride.joints, True)) if s > policy_io.ACTION_SCALE]
    assert len(widened) == 6 and all(n.startswith(("left_", "right_")) for n in widened)


@pytest.mark.parametrize("setup", ["free", "free-pedal"])
def test_the_free_rider_keeps_hold_through_the_starting_noise(setup):
    env = arm3.RideEnv(setup, seed=0, randomize=False)
    rng = np.random.default_rng(0)
    std = float(np.exp(arm3.LOG_STD_INIT[setup]))
    kept = 0
    for _ in range(5):
        env.reset()
        for _ in range(10):  # half a second of the untrained policy's jitter
            _, _, done, _, _ = env.step(std * rng.standard_normal(policy_io.ACTIONS))
            if done:
                break
        kept += all(arm3.holding(env.ride.observe()))
    assert kept >= 4
    assert policy_io.throttle(np.full(policy_io.ACTIONS, -5.0), pedaling=False) == 0.0


from thinking_faster import arm3
from thinking_faster.arm2 import BACKPACK, FRICTION, SHOVE


def test_practice_conditions_stay_inside_arm2s_practice_range():
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = arm3.practice_conditions("free", rng)
        assert c.mount == "free" and c.solid_gates and len(c.gates) == 3
        assert abs(c.shove.force) <= SHOVE and arm3.SHOVE_WINDOW[0] <= c.shove.at <= arm3.SHOVE_WINDOW[1]
        assert 0 <= c.backpack <= BACKPACK and FRICTION[0] <= c.friction <= FRICTION[1]


def test_the_env_passes_stable_baselines_checks():
    from stable_baselines3.common.env_checker import check_env
    check_env(arm3.RideEnv("bolted", seed=0))


def test_rolling_toward_the_gate_pays_and_falling_ends_the_ride_with_a_penalty():
    env = arm3.RideEnv("bolted", seed=0, randomize=False)
    obs, _ = env.reset()
    assert obs.shape == (policy_io.FEATURES,)
    obs, r, terminated, truncated, info = env.step(np.zeros(policy_io.ACTIONS))
    assert r > 0 and not terminated  # 3 m/s toward gate 1 for 50 ms: about 0.15 m of progress
    total = r
    while not (terminated or truncated):  # holding the pose locks the steering: it falls within seconds
        obs, r, terminated, truncated, info = env.step(np.zeros(policy_io.ACTIONS))
        total += r
    assert terminated and info["fallen"] and not info["reached"] and r < arm3.FALL / 2


def test_reward_counts_gates_the_finish_posts_jerky_actions_and_time():
    a, still = np.zeros(policy_io.ACTIONS), np.zeros(policy_io.ACTIONS)
    plain = {"gates_passed": 0, "waypoint_distance": 9.0, "touching": [],
             "outcome": {"reached": False, "fallen": False}}
    assert arm3.reward(plain, 0, 1.0, a, still) == pytest.approx(arm3.PROGRESS * 1.0 + arm3.TIME)
    through = {**plain, "gates_passed": 1, "waypoint_distance": 10.0}
    assert arm3.reward(through, 0, -9.5, a, still) == pytest.approx(arm3.GATE + arm3.TIME)
    finish = {**plain, "gates_passed": 3, "outcome": {"reached": True, "fallen": False}}
    assert arm3.reward(finish, 3, 0.5, a, still) == pytest.approx(arm3.FINISH + arm3.TIME)
    post = {**plain, "touching": ["gate1 left post"]}
    assert arm3.reward(post, 0, 0.0, a, still) == pytest.approx(arm3.POST + arm3.TIME)
    jerk = np.ones(policy_io.ACTIONS)
    assert arm3.reward(plain, 0, 0.0, jerk, still) == pytest.approx(-arm3.SMOOTH * policy_io.ACTIONS + arm3.TIME)
    assert 800 * -arm3.TIME < -arm3.FALL  # running out of time costs less than falling
    fell = {**plain, "outcome": {"reached": False, "fallen": True}}
    assert arm3.reward(fell, 0, 0.8, a, still) == pytest.approx(arm3.FALL + arm3.TIME)  # no progress for falling forward
    assert arm3.reward(plain, 0, 0.0, a, still, let_go=2) == pytest.approx(2 * arm3.LET_GO + arm3.TIME)


def test_to_go_goes_round_to_the_front_of_a_gate():
    gate, facing = np.array([20.0, 0.0]), np.array([1.0, 0.0])
    assert arm3.to_go([10, 0], gate, facing) == pytest.approx(10.0)  # on the line: straight there
    assert arm3.to_go([18.5, 0.5], gate, facing) == pytest.approx(np.hypot(1.5, 0.5))  # in the lane
    beside = arm3.to_go([20, 3], gate, facing)  # level with the post, outside it
    assert beside == pytest.approx(np.hypot(3, 3) + arm3.APPROACH) and beside > 3
    assert arm3.to_go([21, 0], gate, facing) == pytest.approx(4 + arm3.APPROACH)  # past it: back round


def test_the_tracker_follows_a_ride_it_only_sees_through_the_state():
    ride, pose = ride_for("bolted")
    tracker = policy_io.Tracker(arm3.course(ride.conditions))
    state = ride.observe()
    for _ in range(40):  # 2 s holding the pose: it rolls, leans and drifts off line
        tracker.update(state)
        xy, gate, facing = ride.course_position()
        assert np.linalg.norm(tracker.xy - xy) < 0.05
        state = ride.step()


def test_the_tracker_places_the_bike_in_each_gates_frame():
    t = policy_io.Tracker([(10, 0), (20, 0), (30, 0), (40, 0)])
    start = {"gates_passed": 0, "waypoint_distance": 10.0, "waypoint_bearing": 0.0, "time": 0.0, "speed": 0.0}
    assert t.update(start) == pytest.approx([-10, 0, 0, 1, -20, 0])  # 10 m short, square on, gate 2 20 m on
    # 1 s later at 2 m/s, gate 1 is 8 m off and 45 degrees to the right: still on the line, turned left
    later = {**start, "waypoint_distance": 8.0, "waypoint_bearing": np.pi / 4, "time": 1.0, "speed": 2.0}
    assert t.update(later) == pytest.approx([-8, 0, np.sin(np.pi / 4), np.cos(np.pi / 4), -18, 0])


def test_training_saves_checkpoints_and_resumes_where_it_stopped(tmp_path):
    small = dict(n_envs=2, n_steps=128, batch_size=256, subproc=False)
    arm3.train("bolted", tmp_path, total=512, checkpoints=(256,), **small)
    for folder in ("ckpt-0.000256M", "final", "latest"):
        for name in ("model.zip", "vecnormalize.pkl", "meta.json"):
            assert (tmp_path / folder / name).exists()
    first = json.loads((tmp_path / "latest" / "meta.json").read_text())
    assert first["decisions"] == 512 and first["rides"] > 0
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["setup"] == "bolted" and config["reward"]["GATE"] == arm3.GATE and config["code_sha"]
    with pytest.raises(FileExistsError):
        arm3.train("bolted", tmp_path, total=512, **small)
    model = arm3.train("bolted", tmp_path, total=1024, resume=True, **small)
    assert model.num_timesteps == 1024
    again = json.loads((tmp_path / "latest" / "meta.json").read_text())
    assert again["decisions"] == 1024 and again["rides"] > first["rides"]
    assert len(list(tmp_path.glob("part-*.monitor.csv"))) == 2


import importlib.util
import pickle
import shutil

from thinking_faster import arm3_export
from thinking_faster.arm2_server import Sandbox, ride_controller


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("arm3")
    model = arm3.train("bolted", out, total=256, checkpoints=(), n_envs=2, n_steps=128, batch_size=256, subproc=False)
    return out, model


def load_controller(folder):
    spec = importlib.util.spec_from_file_location("exported_controller", folder / "controller.py")
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(folder))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
    return module


def test_the_exported_controller_acts_exactly_like_the_trained_policy(trained):
    out, model = trained
    folder = arm3_export.export(out / "final", "bolted")
    assert {p.name for p in folder.iterdir()} >= {"controller.py", "policy_io.py", "policy.npz"}
    controller = load_controller(folder)
    with open(out / "final" / "vecnormalize.pkl", "rb") as f:
        norm = pickle.load(f)
    env = arm3.RideEnv("bolted", seed=3)
    obs, _ = env.reset()
    for _ in range(5):
        want, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        assert controller.act(obs) == pytest.approx(want, abs=1e-4)
        obs, *_ = env.step(want)


def test_the_exported_pedal_controller_acts_exactly_as_it_trained(tmp_path):
    model = arm3.train("free-pedal", tmp_path, total=256, checkpoints=(), n_envs=2, n_steps=128, batch_size=256,
                       subproc=False)
    controller = load_controller(arm3_export.export(tmp_path / "final", "free-pedal"))
    env = arm3.RideEnv("free-pedal", seed=3)
    env.reset()
    for _ in range(5):
        state = json.loads(json.dumps(env._state))  # what control() gets
        reply = controller.control(state)
        a = controller.act(policy_io.features(state, env.joints, env.pose, env.tracker.place(
            min(int(state["gates_passed"]), len(env.tracker.course) - 1))))
        want = policy_io.joint_targets(a, env.pose, env.ride.targets, env.scale)
        assert [reply["targets"][n] for n in env.joints] == pytest.approx(list(want), abs=1e-9)
        env.step(a)


def test_the_exported_controller_rides_the_arm2_harness_on_time(trained, tmp_path):
    out, _ = trained
    folder = arm3_export.export(out / "final", "bolted")
    workspace, shared, ride_out = tmp_path / "ws", tmp_path / "shared", tmp_path / "ride"
    shutil.copytree(folder, workspace)
    shared.mkdir()
    ride_out.mkdir()
    done = ride_controller(Sandbox(workspace, shared, local=True), conditions_for("bolted"), ride_out)
    assert "load_error" not in done and done["error"] is None and done["late"] == 0
    assert done["ride"].outcome.done


from thinking_faster import evaluate


def test_evaluate_takes_the_setup_when_there_is_no_arm2_session():
    assert evaluate.session_setup("arm3-free", "free") == "free"
    with pytest.raises(FileNotFoundError):
        evaluate.session_setup("no-such-session")


SMALL = dict(n_envs=2, n_steps=128, batch_size=256, subproc=False)


def test_resume_refuses_a_different_setup(tmp_path):
    arm3.train("bolted", tmp_path, total=256, **SMALL)
    with pytest.raises(ValueError, match="setup"):
        arm3.train("free", tmp_path, total=512, resume=True, **SMALL)


def test_saves_leave_no_temp_folders_and_record_each_part(tmp_path):
    arm3.train("bolted", tmp_path, total=256, checkpoints=(), **SMALL)
    arm3.train("bolted", tmp_path, total=512, checkpoints=(), resume=True, **SMALL)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]
    assert json.loads((tmp_path / "part-1.start.json").read_text())["decisions"] == 0
    assert json.loads((tmp_path / "part-2.start.json").read_text())["decisions"] == 256
    assert "torch" in json.loads((tmp_path / "config.json").read_text())["versions"]


def test_export_records_its_checkpoint(tmp_path):
    arm3.train("bolted", tmp_path, total=256, checkpoints=(), **SMALL)
    source = json.loads((arm3_export.export(tmp_path / "final", "bolted") / "source.json").read_text())
    assert source["decisions"] == 256 and len(source["model_sha256"]) == 64


def test_export_refuses_a_run_trained_with_other_code(tmp_path):
    arm3.train("bolted", tmp_path, total=256, checkpoints=(), **SMALL)
    config = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**config, "code_sha": "000000000000"}))
    with pytest.raises(ValueError, match="trained with code"):
        arm3_export.export(tmp_path / "final", "bolted")


def first_layer(model):
    return model.policy.mlp_extractor.policy_net[0].weight.detach().numpy().copy()


def test_a_seed_gives_its_own_policy_and_is_recorded(tmp_path):
    one = arm3.train("bolted", tmp_path / "s1", total=256, checkpoints=(), seed=1, **SMALL)
    two = arm3.train("bolted", tmp_path / "s2", total=256, checkpoints=(), seed=2, **SMALL)
    assert not np.allclose(first_layer(one), first_layer(two))
    assert json.loads((tmp_path / "s1" / "config.json").read_text())["seed"] == 1


def test_resume_refuses_a_different_seed(tmp_path):
    arm3.train("bolted", tmp_path, total=256, checkpoints=(), seed=1, **SMALL)
    with pytest.raises(ValueError, match="seed"):
        arm3.train("bolted", tmp_path, total=512, checkpoints=(), seed=2, resume=True, **SMALL)


def test_the_reference_pays_for_leg_targets_ahead_of_the_crank():
    env = arm3.RideEnv("free-pedal", seed=0, randomize=False, pedal_help="reference")
    legs, table = env.cycle
    on = arm3.reference(env.cycle, 1.0)
    assert arm3.imitation(on, on) == pytest.approx(arm3.IMITATE)
    assert arm3.imitation(on + 0.5, on) < 0.5 * arm3.IMITATE
    np.testing.assert_allclose(arm3.reference(env.cycle, 0.0), table[0])
    np.testing.assert_allclose(arm3.reference(env.cycle, 2 * np.pi), table[0], atol=1e-9)


def test_plain_training_rides_are_paid_nothing_for_the_reference():
    plain = arm3.RideEnv("free-pedal", seed=0, randomize=False)
    helped = arm3.RideEnv("free-pedal", seed=0, randomize=False, pedal_help="reference")
    plain.reset()
    helped.reset()
    zero = np.zeros(policy_io.ACTIONS)
    _, r_plain, *_ = plain.step(zero)
    _, r_helped, *_ = helped.step(zero)
    assert plain.cycle is None
    assert 0 < r_helped - r_plain <= arm3.IMITATE


def test_the_reference_is_only_for_pedal_setups():
    with pytest.raises(ValueError, match="pedal"):
        arm3.RideEnv("bolted", pedal_help="reference")
    with pytest.raises(ValueError, match="pedal_help"):
        arm3.RideEnv("free-pedal", pedal_help="stroke")


def test_resume_refuses_a_different_pedal_help(tmp_path):
    arm3.train("free-pedal", tmp_path, total=256, checkpoints=(), **SMALL)
    with pytest.raises(ValueError, match="pedal_help"):
        arm3.train("free-pedal", tmp_path, total=512, checkpoints=(), resume=True, pedal_help="reference", **SMALL)
