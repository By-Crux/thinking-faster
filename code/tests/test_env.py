import dataclasses
import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

from thinking_faster import rider, video
from thinking_faster.env import Conditions, Ride, Shove


def test_a_ride_starts_rolling_upright_toward_the_waypoint():
    o = Ride().observe()
    assert abs(o["speed"] - 3.0) < 1e-6 and o["lean"] == 0.0
    assert abs(o["waypoint_distance"] - 30.0) < 1e-6 and abs(o["waypoint_bearing"]) < 1e-9
    assert len(o["joints"]) == 29 and not o["outcome"]["done"]


def test_each_step_is_50_ms_and_unset_targets_hold():
    ride = Ride()
    before = ride.targets.copy()
    o = ride.step({"waist_yaw_joint": 0.1}, throttle=2.5)
    assert abs(o["time"] - 0.05) < 1e-9 and o["throttle"] == 2.5
    changed = np.flatnonzero(ride.targets != before)
    assert [ride.joints[i] for i in changed] == ["waist_yaw_joint"]


def test_holding_the_pose_ends_in_a_fall():
    ride = Ride()
    while not ride.outcome.done:
        ride.step()
    assert ride.outcome.fallen and ride.data.time < 5


def test_hidden_conditions_are_applied():
    ride = Ride(Conditions(backpack=6.0, friction=0.8))
    m = ride.model
    assert abs(m.body_mass[m.body("backpack").id] - 6.0) < 1e-9
    assert m.geom_friction[m.geom("rear_tire").id, 0] == 0.8
    assert "backpack" not in str(ride.observe()) and "friction" not in str(ride.observe())


def test_a_shove_pushes_the_rider_over():
    calm, shoved = Ride(), Ride(Conditions(shove=Shove(at=0.2, force=400)))
    for _ in range(10):
        calm.step(); shoved.step()
    assert shoved.observe()["lean"] > calm.observe()["lean"] + 0.02  # pushed right, leans right


def test_course_gates_count_only_in_order():
    # Gate 1 is right at the start and the finish is close, but gate 2 is 20 m off:
    # passing gate 1 and sitting by the finish isn't finishing.
    ride = Ride(Conditions(gates=((1.0, 0.0), (20.0, 0.0)), waypoint=(2.0, 0.0)))
    o = ride.step()
    assert o["gates_passed"] == 1 and o["gates_total"] == 2
    assert abs(o["waypoint_distance"] - 20.0) < 1.0 and not ride.outcome.reached


def test_full_throttle_keeps_the_front_wheel_down():
    from thinking_faster import bike

    ride = Ride()
    m, d = ride.model, ride.data
    lift = 0.0
    for _ in range(20):
        ride.step(throttle=6.0)
        lift = max(lift, d.xpos[m.body("front_wheel").id][2] - bike.wheel_radii(m)[1])
    assert lift < 0.005 and ride.observe()["speed"] > 5.0


SOLID = dict(gates=((4.0, 0.0),), waypoint=(20.0, 0.0), solid_gates=True)  # reached before it falls


def test_solid_gates_count_when_crossed_between_the_posts():
    ride = Ride(Conditions(**SOLID))
    while ride.observe()["gates_passed"] == 0 and not ride.outcome.done:
        ride.step()
    assert ride.observe()["gates_passed"] == 1 and not ride.outcome.hit_post


def test_a_post_is_solid_and_the_ride_goes_on():
    # The gate's left post stands right in the bike's path: it hits it, the ride
    # doesn't end there, and the rider is told while it's touching.
    ride = Ride(Conditions(**{**SOLID, "gates": ((5.0, -1.5),)}))
    seen = []
    while not ride.outcome.done:
        seen += ride.step()["touching"]
    assert ride.outcome.hit_post and "gate1 left post" in seen
    assert ride.data.xpos[ride._frame][0] < 5.5  # stopped by the post, not through it
    assert ride.outcome.fallen  # and the fall comes from the physics


def test_free_rider_sits_on_the_bike_and_falls_off_with_it():
    ride = Ride(Conditions(mount="free"))
    o = ride.step()
    assert o["seated"] and all(o["feet_on_pedals"].values()) and all(o["grips"].values())
    while not ride.outcome.done:  # holding the pose, the bike tips over and takes the rider with it
        o = ride.step()
    assert ride.outcome.fallen


def test_a_grip_lets_go_when_pulled_too_hard():
    ride = Ride(Conditions(mount="free"))
    ride.step()
    for _ in range(6):  # throw the torso back hard: more than a grip holds
        ride.step({"waist_pitch_joint": -0.5})
    assert not all(ride.observe()["grips"].values())


def test_the_throttle_is_on_the_right_grip():
    ride = Ride(Conditions(mount="free"))
    ride.step(throttle=6.0)
    drive = ride.model.actuator("drive").id
    assert ride.data.actuator_force[drive] > 1.0  # held: the motor drives toward 6 m/s
    ride.data.eq_active[ride._grip_eq["right"]] = 0  # the right hand lets go, and stays off
    ride.step(throttle=6.0)
    assert abs(ride.data.actuator_force[drive]) < 1e-6  # no drive and no brake: it coasts
    ride.data.eq_active[ride._grip_eq["right"]] = 1
    ride.step(throttle=6.0)
    assert ride.data.actuator_force[drive] > 1.0


def test_a_free_rider_tipped_over_on_the_saddle_has_come_off():
    import mujoco
    ride = Ride(Conditions(mount="free"))
    ride.step()
    assert not ride.outcome.done
    m, d = ride.model, ride.data
    adr = m.joint("floating_base_joint").qposadr[0]
    pitch = np.radians(80)  # head down over the bars, hips where they were
    d.qpos[adr + 3:adr + 7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
    mujoco.mj_forward(m, d)
    ride._check_outcome()
    assert ride.outcome.off_bike and ride.outcome.fallen


PEDAL = dict(mount="pedal", motor_torque=0.0, resistance=True, waypoint=(40.0, 0.0), max_time=40.0)


def test_without_pedaling_the_bike_slows_and_the_cranks_stay_put():
    ride = Ride(Conditions(**PEDAL))
    for _ in range(40):  # 2 s, legs holding the pose
        o = ride.step()
    assert o["speed"] < 2.7 and abs(o["cadence"]) < 0.5  # resistance slows it; the freewheel lets the wheel run


def test_turning_the_cranks_forward_drives_the_wheel():
    ride = Ride(Conditions(**PEDAL))
    d, m = ride.data, ride.model
    d.qvel[m.joint("crank").dofadr[0]] = 10.0  # cranks spinning faster than the wheel needs (3 m/s ~ 5.4 rad/s)
    ride._drive_chain()
    assert d.qfrc_applied[m.joint("rear_wheel").dofadr[0]] > 0
    d.qvel[m.joint("crank").dofadr[0]] = -10.0  # backward: the freewheel
    ride._drive_chain()
    assert d.qfrc_applied[m.joint("rear_wheel").dofadr[0]] == 0


def test_the_chain_passes_on_no_more_than_a_real_one_could():
    ride = Ride(Conditions(**PEDAL))
    d, m = ride.data, ride.model
    d.qvel[m.joint("crank").dofadr[0]] = 50.0  # cranks flung far ahead of the wheel
    ride._drive_chain()
    assert d.qfrc_applied[m.joint("rear_wheel").dofadr[0]] == ride.conditions.chain_cap


FREE_PEDAL = dict(PEDAL, mount="free-pedal")


def test_free_pedal_rider_sits_clipped_in_and_holding_on():
    ride = Ride(Conditions(**FREE_PEDAL))
    for _ in range(10):
        o = ride.step()
    assert o["seated"] and all(o["feet_clipped"].values()) and all(o["grips"].values())


def test_a_clip_lets_go_when_the_foot_is_yanked_and_clips_back_in_place():
    ride = Ride(Conditions(**FREE_PEDAL))
    foot = ride.model.body("left_ankle_roll_link").id
    ride.data.xfrc_applied[foot, 2] = 4000.0  # a yank up off the pedal, more than a clip holds
    assert not ride.step()["feet_clipped"]["left"]
    ride = Ride(Conditions(**FREE_PEDAL))
    ride.data.eq_active[ride._clip_eq["right"]] = 0  # out, but the foot still in its place:
    assert not ride.step()["feet_clipped"]["right"]  # it has to come away first, then back
    ride._came_away.add(("clip", "right"))
    assert ride.step()["feet_clipped"]["right"]


MOUNTS = ["bolted", "free", "pedal", "free-pedal"]


def robot_bike_contacts(ride):
    """(robot body, bike geom or body, depth in m) for every active contact between the two."""
    m, d = ride.model, ride.data
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = c.geom1, c.geom2
        if g2 in ride._g1_geoms:
            g1, g2 = g2, g1
        if g1 in ride._g1_geoms and g2 in ride._bike_geoms:
            out.append((m.body(m.geom_bodyid[g1]).name, m.geom(g2).name or m.body(m.geom_bodyid[g2]).name, -c.dist))
    return out


@pytest.mark.parametrize("mount", MOUNTS)
def test_a_bike_that_is_not_solid_touches_the_robot_nowhere(mount):
    def touching(ride):
        m = ride.model
        return [m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in ride._bike_geoms
                if any(m.geom_conaffinity[g] & m.geom_contype[s] for s in ride._g1_geoms)]
    assert touching(Ride(Conditions(mount=mount))) == []
    ride = Ride(Conditions(mount=mount, solid_bike=True))
    ride.reset(Conditions(mount=mount))  # turning it off undoes it
    assert touching(ride) == []


@pytest.mark.parametrize("mount", MOUNTS)
def test_on_a_solid_bike_the_riding_pose_touches_nothing_it_should_not(mount):
    ride = Ride(Conditions(mount=mount, solid_bike=True))
    assert [c for c in robot_bike_contacts(ride) if c[2] > 0.001] == []


@pytest.mark.parametrize("mount", ["bolted", "free", "free-pedal"])
def test_a_knee_cannot_go_through_the_frame_of_a_solid_bike(mount):
    def deepest(solid):
        ride = Ride(Conditions(mount=mount, solid_bike=solid))
        targets = dict(ride.pose)
        targets["right_hip_roll_joint"] = ride.pose["right_hip_roll_joint"] + 0.6  # swing the knee inward
        worst, fromto = 0.0, np.zeros(6)
        # Not right_hip_pitch_link: on the bolted mounts MuJoCo never collides it with the frame (its
        # parent, the pelvis, is welded to the frame), and mj_geomDistance ignores that filter.
        legs = [g for g in ride._g1_geoms if ride.model.body(ride.model.geom_bodyid[g]).name
                in ("right_hip_roll_link", "right_hip_yaw_link", "right_knee_link")]
        frame = [g for g in ride._bike_geoms if ride.model.body(ride.model.geom_bodyid[g]).name == "frame"]
        for _ in range(20):
            ride.step(targets)
            for a in legs:
                for b in frame:
                    worst = min(worst, mujoco.mj_geomDistance(ride.model, ride.data, a, b, 0.0, fromto))
        return -worst
    assert deepest(False) > 0.03
    assert deepest(True) < 0.015  # soft contact: measured 7 mm when the plan was reviewed; 6.6 mm on the free mounts


def in_collision_tree(m, g):
    """MuJoCo only tests the geoms in a body's midphase tree, built when the model compiles, against
    another body with a tree. True if geom g is in its body's tree, or its body has none (then MuJoCo
    tests all its geoms)."""
    body = m.geom_bodyid[g]
    adr, num = m.body_bvhadr[body], m.body_bvhnum[body]
    return num == 0 or g in {int(m.bvh_nodeid[k]) for k in range(adr, adr + num)}


@pytest.mark.parametrize("mount", MOUNTS)
def test_every_part_of_a_solid_bike_is_in_its_bodys_collision_tree(mount):
    ride = Ride(Conditions(mount=mount))
    m = ride.model
    assert [m.geom(g).name or m.body(m.geom_bodyid[g]).name
            for g in ride._bike_geoms if not in_collision_tree(m, g)] == []


@pytest.mark.parametrize("mount", MOUNTS)
def test_every_robot_shape_is_in_its_bodys_collision_tree(mount):
    # So turning self_collision on at reset, after the model compiled, takes effect.
    ride = Ride(Conditions(mount=mount))
    m = ride.model
    assert [m.body(m.geom_bodyid[g]).name for g in ride._g1_geoms if not in_collision_tree(m, g)] == []


@pytest.mark.parametrize("mount", MOUNTS)
def test_the_bit_that_puts_them_in_the_tree_collides_with_nothing(mount):
    ride = Ride(Conditions(mount=mount))
    m = ride.model
    # Exactly the parts of a solid bike compile with it: rider and env choose them the same way.
    assert {g for g in range(m.ngeom) if m.geom_conaffinity[g] & rider.SOLID_LATER} == set(ride._bike_geoms)
    contypes = np.bitwise_or.reduce(m.geom_contype)
    assert not contypes & rider.SOLID_LATER
    for g in ride._bike_geoms:  # with solid_bike off, nothing meets them; the tires still roll on the floor
        tire = 1 if m.geom(g).name in rider.TIRES else 0
        assert not (m.geom_conaffinity[g] & ~tire) & contypes, m.geom(g).name


@pytest.mark.parametrize("mount", MOUNTS)
def test_until_the_robot_touches_the_bike_a_solid_bike_rides_the_same(mount):
    a, b = Ride(Conditions(mount=mount)), Ride(Conditions(mount=mount, solid_bike=True))
    for _ in range(20):  # 1 s holding the riding pose
        a.step({}), b.step({})
        if robot_bike_contacts(b):
            break
        np.testing.assert_allclose(a.data.qpos, b.data.qpos, rtol=0, atol=1e-9)


def shapes_on(ride, bodies):
    """The contype of every G1 collision shape on the named bodies."""
    m = ride.model
    return [int(m.geom_contype[g]) for g in ride._g1_geoms if m.body(m.geom_bodyid[g]).name in bodies]


def both_sides(*links):
    return [f"{side}_{link}" for side in rider.SIDES for link in links]


def solid_bike_lets_through_only(ride, geoms, exempt, stopped):
    """The bike parts `geoms` share no collision bit with any shape on `exempt` bodies and
    share one with every shape on `stopped` bodies."""
    m = ride.model
    assert geoms
    for body in exempt + stopped:
        assert shapes_on(ride, [body]), f"{body} has no collision shape"
    for g in geoms:
        affinity = int(m.geom_conaffinity[g])
        assert not [c for c in shapes_on(ride, exempt) if c & affinity], m.geom(g).name
        assert all(c & affinity for c in shapes_on(ride, stopped)), m.geom(g).name


@pytest.mark.parametrize("mount", MOUNTS)
def test_a_solid_bike_lets_through_only_the_part_meant_to_be_there(mount):
    ride = Ride(Conditions(mount=mount, solid_bike=True))
    named = lambda prefix: [g for g in ride._bike_geoms if (ride.model.geom(g).name or "").startswith(prefix)]
    bars, pedals = named(rider.BAR_GEOMS), named(rider.FOOT_GEOMS)
    solid_bike_lets_through_only(ride, bars, exempt=list(rider.HAND_BODIES),
                                 stopped=both_sides("wrist_pitch_link", "elbow_link"))
    solid_bike_lets_through_only(ride, pedals, exempt=list(rider.FOOT_BODIES),
                                 stopped=both_sides("knee_link"))
    if ride.free:
        saddle = named(rider.SADDLE_GEOMS)
        assert len(saddle) == 1
        solid_bike_lets_through_only(ride, saddle, exempt=["pelvis"], stopped=both_sides("hip_roll_link"))


# Rides recorded on tag confirm-freeze: today's code replays them to their logs exactly
# (the v1 rides drift, 0.35-0.9 in qpos, even with the bike as it was).
FROZEN_RUNS = Path(__file__).resolve().parents[1] / "runs" / "confirm-arm1"
FROZEN = ["bolted-astra-frozen", "free-astra-frozen", "free-pedal-astra-frozen"]


def frozen_ride(name):
    run = FROZEN_RUNS / name
    if not (run / "trajectory.npz").exists():
        pytest.skip(f"{run} is not here")
    return np.load(run / "trajectory.npz"), video.conditions_of(run)


@pytest.mark.parametrize("name", FROZEN)
def test_a_ride_recorded_on_this_code_replays_exactly_on_a_bike_that_is_not_solid(name):
    log, conditions = frozen_ride(name)
    assert not conditions.solid_bike and not conditions.self_collision  # recorded before they were conditions
    ride = Ride(conditions)
    d = ride.data
    np.testing.assert_allclose(d.qpos, log["qpos"][0], rtol=0, atol=1e-9)
    for i in range(1, len(log["time"])):
        ride.step(log["targets"][i], float(log["throttle"][i]))
        np.testing.assert_allclose(d.qpos, log["qpos"][i], rtol=0, atol=1e-9, err_msg=f"step {i}, {d.time:.3f} s")
        if ride.outcome.done:
            break
    assert ride.outcome.done and i == len(log["time"]) - 1  # and it ends where the recording ended


@pytest.mark.parametrize("name", FROZEN)
def test_the_same_rides_on_a_solid_bike_match_until_the_robot_first_touches_it(name):
    log, conditions = frozen_ride(name)
    ride = Ride(dataclasses.replace(conditions, solid_bike=True))
    d = ride.data
    first = []  # (sim time, contacts) at the first 1 ms physics step with the robot touching the bike

    def look():
        if not first and (touching := robot_bike_contacts(ride)):
            first.append((d.time, touching))

    def said(touching):
        return "; ".join(f"{robot} on {part} {1000 * depth:.2f} mm deep" for robot, part, depth in touching)

    for i in range(1, len(log["time"])):
        ride.step(log["targets"][i], float(log["throttle"][i]), on_physics_step=look)
        if first:  # it diverges from here on, and how it rides after is not this test's business
            t, touching = first[0]
            print(f"\n{name}: first touches the bike in step {i}, at {t:.3f} s: {said(touching)}"
                  f"\n  at the end of the step ({d.time:.3f} s): {said(robot_bike_contacts(ride)) or 'nothing'}")
            break
        np.testing.assert_allclose(d.qpos, log["qpos"][i], rtol=0, atol=1e-9, err_msg=f"step {i}, {d.time:.3f} s")
        if ride.outcome.done:
            break
    if not first:
        print(f"\n{name}: never touches the bike ({i} steps, the whole ride)")


def robot_robot_contacts(ride):
    """(robot body, robot body, depth in m) for every active contact between two of the robot's shapes."""
    m, d = ride.model, ride.data
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 in ride._g1_geoms and c.geom2 in ride._g1_geoms:
            out.append((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name, -c.dist))
    return out


def on_robot(m, body):
    pelvis = m.body("pelvis").id
    while body:
        if body == pelvis:
            return True
        body = m.body_parentid[body]
    return False


def mujoco_collides(m, b1, b2):
    """MuJoCo's own filter on a pair of bodies: never the same weld body, nor a weld parent and child."""
    w1, w2 = m.body_weldid[b1], m.body_weldid[b2]
    parent = lambda w: m.body_weldid[m.body_parentid[w]]
    return w1 != w2 and not (w1 and w2 and (w1 == parent(w2) or w2 == parent(w1)))


def overlap_check():
    spec = importlib.util.spec_from_file_location("overlap_check", Path(__file__).resolve().parents[1] / "scripts" / "overlap_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mount", MOUNTS)
def test_the_overlap_check_measures_the_shapes_the_physics_collides(mount):
    check, ride = overlap_check(), Ride(Conditions(mount=mount))
    m = ride.model
    robot, bike = check.parts(m)
    assert set(robot) == ride._g1_geoms and set(ride._bike_geoms) <= set(bike)  # by bit; tires included
    exempt = {frozenset(pair) for pair in rider.SELF_TOUCHING}
    bodies = sorted({int(m.geom_bodyid[g]) for g in robot})
    collided = {frozenset((b1, b2)) for k, b1 in enumerate(bodies) for b2 in bodies[k + 1:]
                if mujoco_collides(m, b1, b2) and frozenset((m.body(b1).name, m.body(b2).name)) not in exempt}
    assert {frozenset((int(m.geom_bodyid[a]), int(m.geom_bodyid[b]))) for a, b in check.self_pairs(m, robot)} == collided


@pytest.mark.parametrize("mount", MOUNTS)
def test_without_self_collision_no_robot_shape_meets_another(mount):
    ride = Ride(Conditions(mount=mount))
    m = ride.model
    assert [m.body(m.geom_bodyid[g]).name for g in ride._g1_geoms if m.geom_conaffinity[g]] == []
    ride = Ride(Conditions(mount=mount, self_collision=True))
    ride.reset(Conditions(mount=mount))  # turning it off undoes it
    m = ride.model
    assert [m.body(m.geom_bodyid[g]).name for g in ride._g1_geoms if m.geom_conaffinity[g]] == []


@pytest.mark.parametrize("mount", MOUNTS)
def test_self_collision_adds_only_pairs_of_robot_shapes(mount):
    off, on = Ride(Conditions(mount=mount)), Ride(Conditions(mount=mount, self_collision=True))
    m = on.model
    # Only the robot's shapes have its bit in their contype, so giving them that bit in their conaffinity
    # too makes them meet each other and nothing else.
    assert [g for g in range(m.ngeom) if m.geom_contype[g] & rider.G1_CONTYPE and not on_robot(m, m.geom_bodyid[g])] == []
    assert np.array_equal(m.geom_contype, off.model.geom_contype)
    changed = {g for g in range(m.ngeom) if m.geom_conaffinity[g] != off.model.geom_conaffinity[g]}
    assert changed == on._g1_geoms and all(m.geom_conaffinity[g] == rider.G1_CONTYPE for g in changed)


def test_the_robot_parts_that_touch_in_a_riding_pose_are_exactly_the_exempt_ones():
    near = set()
    for mount in MOUNTS:
        ride = Ride(Conditions(mount=mount))
        m, d = ride.model, ride.data
        shapes = {}
        for g in ride._g1_geoms:
            shapes.setdefault(int(m.geom_bodyid[g]), []).append(g)
        bodies, fromto = sorted(shapes), np.zeros(6)
        for k, b1 in enumerate(bodies):
            for b2 in bodies[k + 1:]:
                if mujoco_collides(m, b1, b2) and min(mujoco.mj_geomDistance(m, d, a, b, 0.01, fromto)
                                                      for a in shapes[b1] for b in shapes[b2]) < 0.002:
                    near.add(frozenset((m.body(b1).name, m.body(b2).name)))
    assert near == {frozenset(pair) for pair in rider.SELF_TOUCHING}


def test_the_exempt_pairs_compile_as_excludes(monkeypatch):
    m, _ = rider.make()
    assert m.nexclude == len(rider.SELF_TOUCHING)
    monkeypatch.setattr(rider, "SELF_TOUCHING", (("right_hip_roll_link", "pelvis"),))
    m, _ = rider.make()
    a, b = sorted((m.body("pelvis").id, m.body("right_hip_roll_link").id))
    assert list(m.exclude_signature) == [(a << 16) + b]


@pytest.mark.parametrize("mount", MOUNTS)
def test_with_self_collision_the_riding_pose_has_the_robot_touching_itself_nowhere(mount):
    ride = Ride(Conditions(mount=mount, self_collision=True))
    assert [c for c in robot_robot_contacts(ride) if c[2] > 0.001] == []


@pytest.mark.parametrize("mount", MOUNTS)
def test_until_the_robot_touches_itself_self_collision_rides_the_same(mount):
    a, b = Ride(Conditions(mount=mount)), Ride(Conditions(mount=mount, self_collision=True))
    for _ in range(20):  # 1 s holding the riding pose
        a.step({}), b.step({})
        if robot_robot_contacts(b):
            break
        np.testing.assert_allclose(a.data.qpos, b.data.qpos, rtol=0, atol=1e-9)


# The right arm's links MuJoCo collides with the torso: all but the shoulder pitch link, the torso's child.
RIGHT_ARM = [f"right_{link}_link" for link in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


@pytest.mark.parametrize("mount", MOUNTS)
def test_an_arm_swung_across_the_chest_cannot_go_through_the_torso(mount):
    def deepest(on):
        ride = Ride(Conditions(mount=mount, self_collision=on))
        m = ride.model
        targets = dict(ride.pose)
        targets["right_shoulder_roll_joint"] = ride.pose["right_shoulder_roll_joint"] + 1.2  # the upper arm in
        targets["right_elbow_joint"] = ride.pose["right_elbow_joint"] + 1.2  # and the forearm folded across
        arm = [g for g in ride._g1_geoms if m.body(m.geom_bodyid[g]).name in RIGHT_ARM]
        torso = [g for g in ride._g1_geoms if m.body(m.geom_bodyid[g]).name == "torso_link"]
        worst, fromto = 0.0, np.zeros(6)
        for _ in range(20):
            if ride.outcome.done:
                break
            ride.step(targets)
            for a in arm:
                for b in torso:
                    worst = min(worst, mujoco.mj_geomDistance(m, ride.data, a, b, 0.0, fromto))
        return -worst
    assert deepest(False) > 0.03
    assert deepest(True) < 0.015  # soft contact
