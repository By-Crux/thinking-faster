"""The G1 on the mock bike, in a riding pose found by inverse kinematics.

The mounts:
  bolted  the pelvis is fixed to the frame at the saddle, the feet welded to
          the pedals, the hands pinned to the grips (Arm 1, 1.1).
  free    the G1 has its own free joint: it sits on the saddle and rests the
          balls of its feet on the pedals, held there by gravity and friction
          only. The hands still pin to the grips; env lets a grip go when it's
          pulled harder than a hand can hold (Arm 1.2).
  pedal   bolted at the pelvis and hands, but the bike has a turning crank and
          the feet are clipped to pedals that turn on their axles: the legs
          drive the rear wheel (Arm 1.3; env adds the chain and freewheel).
  free-pedal  the pedal bike with the free rider: it sits on the saddle by contact,
          its feet are clipped to the turning pedals and its hands pinned to the
          grips, and env lets a clip or a grip go when it's pulled too hard.

The bike's steer motor is removed: the G1 steers with its arms. What's left
to drive is the G1's 29 joint servos and the rear-wheel motor ("drive").

    model, data = rider.make()
    bike.roll_off(model, data, 4.0, key="ride")
"""

from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from thinking_faster import bike

G1_XML = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie" / "unitree_g1" / "g1.xml"

# Pelvis origin relative to the saddle site: sitting on it, a little forward.
# Free, it has to rest on the saddle's top rather than overlap it.
PELVIS_ON_SADDLE = {"bolted": np.array([0.02, 0.0, 0.11]), "free": np.array([0.02, 0.0, 0.153])}
PELVIS_ON_SADDLE["pedal"] = PELVIS_ON_SADDLE["bolted"]
PELVIS_ON_SADDLE["free-pedal"] = PELVIS_ON_SADDLE["free"]
FREE = ("free", "free-pedal")  # the G1 has its own free joint
PEDALING = ("pedal", "free-pedal")  # the pedal bike: no motor, turning cranks, feet clipped in
# Where the bar sits in each hand, in its wrist yaw link: just off the palm, in
# the curl of the fingers. The rubber hand points along x, is ~10 cm wide along
# z and ~3 cm thick along y; the left palm faces -y, the right +y.
GRIP_IN_HAND = {"left": np.array([0.095, -0.03, 0.008]), "right": np.array([0.095, 0.03, 0.008])}
PALM_SIGN = {"left": -1.0, "right": 1.0}  # palm normal = PALM_SIGN * the link's y axis
# Preferred, not required: the palm faces down onto the bar, tipped a little
# forward, and the wrist stays near straight.
PALM_FACING = np.array([0.35, 0.0, -1.0]) / np.linalg.norm([0.35, 0.0, -1.0])
WRISTS_NEUTRAL = ("wrist_pitch_joint", "wrist_yaw_joint")
FOOT_ON_PEDAL = {  # (point on the foot, where it goes relative to the pedal site on the pedal's top)
    "bolted": ("foot", np.array([-0.06, 0.0, 0.036])),  # the ankle; welded there, so roughly centred
    "free": ("toe", np.array([0.02, 0.0, 0.0])),  # the ball of the foot, resting on the pedal
}
# Pedal mount: the ball of the foot on the pedal, over its axle, wherever the foot points
# (the pedal turns freely, so it lies under the sole); flat where the ankle allows.
FOOT_ON_PEDAL["pedal"] = FOOT_ON_PEDAL["free-pedal"] = ("ball", None)
PEDAL_TOP = 0.012  # m from the pedal axle to its top face (box half height 0.01, plus 2 mm)
BALL = np.array([0.05, 0.0, -0.035])  # in the ankle roll link: the sole is 3.5 cm down, heel -6.6 cm, toe +14.2
# The free rider's pelvis rests on the seat, higher than the bolted one: lower the saddle by as
# much again, so its legs reach the pedals the same as the bolted rider's.
FREE_PEDAL_SADDLE_DROP = bike.PEDAL_SADDLE_DROP + (
    (PELVIS_ON_SADDLE["free"][2] - PELVIS_ON_SADDLE["bolted"][2]) / np.sin(np.radians(bike.LAYOUT["mock"]["seat_angle"])))
BIKE_JOINTS = ("rear_wheel", "front_wheel", "steer", "crank", "pedal_left", "pedal_right")
# Pedal mount: the clip holding each foot to its pedal, stiff like the tire contact.
CLIP_SOLREF, CLIP_SOLIMP = [0.002, 1.0], [0.99, 0.999, 0.001, 0.5, 2.0]
TOE = np.array([0.12, 0.0, -0.035])  # the bottom of the foot's front contacts, in the ankle roll link
# Pedal mount: prefer flat feet for this share of the solve, then let contact alone finish it,
# so the solve ends on the flattest foot that still sits on its pedal.
FLAT_UNTIL = 0.6
# Free mount: what the G1 rests on. Platform pedals the ball of the foot stands on,
# and the saddle's top, as contact-only shapes over the bike's visual ones.
PEDAL_HALF = [0.055, 0.05, 0.01]
SADDLE_HALF = [0.11, 0.06, 0.012]
SEAT_FRICTION, PEDAL_FRICTION = 0.8, 1.0

# The backpack: behind the chest, in the torso link's frame.
BACKPACK_POS = np.array([-0.14, 0.0, 0.2])
BACKPACK_HALF = np.array([0.05, 0.11, 0.13])
BACKPACK_MIN_MASS = 1e-3

# The rider's-eye camera, on the torso (the G1 has no neck) just in front of the
# face, looking ahead along the torso and a little down at the bars and road.
POV_POS = np.array([0.1, 0.0, 0.42])
POV_DOWN = np.radians(22)

# Arches at the finish and at each course gate. No collisions or mass in the
# physics; with Conditions.solid_gates, env ends the ride if anything touches a
# post. The rider can't see them. env.Ride.reset places them for each ride;
# unused ones wait underground.
MAX_GATES = 5
GATE_HALF_WIDTH = 1.5  # m from an arch's centre to each post
ARCH_PARKED = -50.0
ARCH_FONT = {  # 3x5 block letters, top row first
    "G": ["###", "#..", "#.#", "#.#", "###"],
    "O": ["###", "#.#", "#.#", "#.#", "###"],
    "A": ["###", "#.#", "###", "#.#", "#.#"],
    "L": ["#..", "#..", "#..", "#..", "###"],
    "1": [".#.", "##.", ".#.", ".#.", "###"],
    "2": ["###", "..#", "###", "#..", "###"],
    "3": ["###", "..#", "###", "..#", "###"],
    "4": ["#.#", "#.#", "###", "..#", "..#"],
    "5": ["###", "#..", "###", "..#", "###"],
}

# Collision bits. Every G1 collision shape has G1_CONTYPE, so the floor, solid posts and the
# free mounts' contact boxes meet all of them. The three NOT_ bits let a part of a solid bike
# (env.Conditions.solid_bike) stop every G1 shape except the one meant to be there: a hand
# around the bar, a foot on its pedal and crank, the pelvis on the saddle.
G1_CONTYPE, FLOOR_AFFINITY = 2, 3
NOT_HAND, NOT_FOOT, NOT_PELVIS = 8, 16, 32
HAND_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")  # the links the grip points are on
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
BAR_GEOMS, FOOT_GEOMS, SADDLE_GEOMS = "bar_", ("pedal_look_", "crank_look_"), "saddle_look"  # name prefixes in bike.py (the saddle's is its full name)
TIRES = ("rear_tire", "front_tire")
# A conaffinity bit no geom has in its contype, so it collides with nothing. The parts of a solid bike
# compile with it: MuJoCo builds each body's collision tree when the model compiles, from the geoms that
# can collide then, and a geom left out of it never collides with another body that has a tree (on the
# free mounts the frame has one, for its contact boxes). env.Ride.reset adds the G1 bits on top.
SOLID_LATER = 64
# With env.Conditions.self_collision the G1's shapes collide with each other. MuJoCo already skips two
# shapes on the same body, or on a parent and its child. Pairs of G1 bodies whose shapes touch in a riding
# pose (closer than 2 mm) would collide from the start, so they compile with an <exclude>: this list.
# Measured empty (runs/solid-check/task7/self_touch.py): in no mount's riding pose are two G1 bodies that
# MuJoCo collides closer than 2 mm. The closest pairs: pelvis / right_hip_roll_link 9.4 mm (bolted),
# 9.9 (free), 6.0 (pedal), 6.1 (free-pedal); elbow / wrist_pitch 9.5 mm and wrist_roll / wrist_yaw
# 10.0 mm on every mount, each side.
SELF_TOUCHING = ()  # (body, body) pairs

SIDES = ("left", "right")


def solid_bike_bit(name, body, group):
    """For a geom on the bike (the frame and everything on it but the G1 and its backpack), named `name`,
    on the body named `body`, in `group`: the G1 bit it stops when the bike is solid
    (env.Conditions.solid_bike), or None if it isn't part of a solid bike.

    A solid bike is its drawn frame, fork, motor and cranks, and the two tires standing in for the
    wheels. The spokes, rims and hubs stay scenery, and the free mounts' contact boxes (group 3) are
    solid already. Each part stops every G1 shape but the one meant to be there (see NOT_HAND).
    """
    if name in TIRES:
        return G1_CONTYPE
    if body in ("rear_wheel", "front_wheel") or group != 0:
        return None
    if name.startswith(BAR_GEOMS):
        return NOT_HAND
    if name.startswith(FOOT_GEOMS):
        return NOT_FOOT
    if name == SADDLE_GEOMS:
        return NOT_PELVIS
    return G1_CONTYPE


def _g1_spec(free=False):
    g = mujoco.MjSpec.from_file(str(G1_XML))
    meshdir = G1_XML.parent / g.meshdir
    for mesh in g.meshes:  # absolute paths, so they survive being attached elsewhere
        mesh.file = str(meshdir / mesh.file)
    g.meshdir = ""
    if not free:
        g.delete(g.joint("floating_base_joint"))
    g.body("pelvis").pos = [0, 0, 0]  # it stands at 0.793 m in its own file; the mount places it
    for key in list(g.keys):
        g.delete(key)
    for light in list(g.worldbody.lights):
        g.delete(light)
    for geom in g.geoms:
        if geom.contype or geom.conaffinity:
            body = geom.parent.name
            geom.contype = (G1_CONTYPE | (0 if body in HAND_BODIES else NOT_HAND)
                            | (0 if body in FOOT_BODIES else NOT_FOOT) | (0 if body == "pelvis" else NOT_PELVIS))
            geom.conaffinity = 0
    for side in SIDES:
        g.body(f"{side}_wrist_yaw_link").add_site(name=f"{side}_grip", pos=GRIP_IN_HAND[side], size=[0.012] * 3, group=5)
        g.body(f"{side}_ankle_roll_link").add_site(name=f"{side}_toe", pos=TOE, size=[0.008] * 3, group=5)
        g.body(f"{side}_ankle_roll_link").add_site(name=f"{side}_ball", pos=BALL, size=[0.008] * 3, group=5)
    right, up = [0, -1, 0], [np.sin(POV_DOWN), 0, np.cos(POV_DOWN)]  # a camera looks along its -z
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([right, up, np.cross(right, up)]).ravel())
    g.body("torso_link").add_camera(name="pov", pos=POV_POS, quat=quat, fovy=90)
    return g


def _spec(pose=None, hands="pin", mount="bolted", pinned=False):
    """Bike plus G1. With `pose` (G1 joint angles by name), add the welds and a 'ride' keyframe.

    hands="pin" holds each hand's grip point on the bar but lets the bar turn in the palm;
    hands="weld" also locks the hand's orientation to the bar. mount: see the module doc;
    pinned fixes the pelvis where that mount sits it (for solving the pose).
    """
    s = mujoco.MjSpec.from_string(bike.build_xml(
        "mock", crank=mount in PEDALING, saddle_drop=FREE_PEDAL_SADDLE_DROP if mount == "free-pedal" else None))
    s.delete(s.actuator("steer"))
    s.geom("floor").conaffinity = FLOOR_AFFINITY
    saddle = s.site("saddle").pos
    if mount in ("bolted", "pedal") or pinned:
        s.body("frame").add_frame(pos=saddle + PELVIS_ON_SADDLE[mount]).attach_body(
            _g1_spec().body("pelvis"), "", "")
    else:
        # Where the bolted pelvis would be with the bike at its reset pose (frame level, axle at rr).
        frame = np.array([*s.body("frame").pos[:2], bike.LAYOUT["mock"]["rear_radius"]])
        s.worldbody.add_frame(pos=frame + saddle + PELVIS_ON_SADDLE[mount]).attach_body(
            _g1_spec(free=True).body("pelvis"), "", "")
        _add_rests(s, pedals=mount == "free")
    if mount == "free-pedal":
        _add_pedal_tops(s)
    for side in SIDES:
        s.body(f"{side}_ankle_roll_link")  # check the G1 landed with its own names
    for a, b in SELF_TOUCHING:
        s.add_exclude(bodyname1=a, bodyname2=b)
    # A backpack on the torso whose mass each ride sets (see env.Conditions). Empty by default.
    pack = s.body("torso_link").add_body(name="backpack", pos=BACKPACK_POS)
    pack.explicitinertial = True
    pack.mass, pack.inertia = BACKPACK_MIN_MASS, [1e-6] * 3
    pack.add_geom(name="backpack", type=mujoco.mjtGeom.mjGEOM_BOX, size=BACKPACK_HALF,
                  contype=0, conaffinity=0, group=2, rgba=[0.55, 0.27, 0.12, 1], density=0)
    _mark_solid_bike(s)
    _add_arches(s)
    # The arches 30 m off would make the scene's extent ~60 m, and the camera clipping
    # and shadows scale with it (the POV lost its own hands). Keep the bike-sized one.
    s.stat.extent = 1.5
    if pose is not None:
        _add_welds_and_key(s, pose, hands, mount)
    return s


def _mark_solid_bike(s):
    """Give the parts of a solid bike SOLID_LATER, so they're in their bodies' collision trees."""
    g1 = s.body("pelvis").find_all(mujoco.mjtObj.mjOBJ_GEOM)  # the backpack hangs on the G1's torso
    for geom in s.body("frame").find_all(mujoco.mjtObj.mjOBJ_GEOM):
        if geom not in g1 and solid_bike_bit(geom.name, geom.parent.name, geom.group) is not None:
            geom.conaffinity |= SOLID_LATER


REST = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=G1_CONTYPE, density=0, group=3,
            condim=3, rgba=[0.9, 0.5, 0.1, 0.4])


def _add_rests(s, pedals=True):
    """Contact-only saddle top and platform pedals for the free mounts. They touch the G1 only."""
    rest = REST
    frame = s.body("frame")
    top = s.site("saddle").pos - [0, 0, SADDLE_HALF[2]]
    frame.add_geom(name="seat", size=SADDLE_HALF, pos=top, friction=[SEAT_FRICTION, 0.005, 0.0001], **rest)
    for side in SIDES if pedals else ():
        pedal = s.site(f"pedal_{side}").pos - [0, 0, 0.002 + PEDAL_HALF[2]]
        frame.add_geom(name=f"rest_pedal_{side}", size=PEDAL_HALF, pos=pedal,
                       friction=[PEDAL_FRICTION, 0.005, 0.0001], **rest)


def _add_pedal_tops(s):
    """Contact-only tops on the turning pedals, so an unclipped foot can stand on one."""
    for side in SIDES:
        s.body(f"pedal_{side}").add_geom(name=f"rest_pedal_{side}", size=PEDAL_HALF,
                                         friction=[PEDAL_FRICTION, 0.005, 0.0001], **REST)


def _add_arches(s):
    """The finish ('goal') and up to MAX_GATES numbered course gates ('gate1'...)."""
    _add_arch(s, "goal", "GOAL", [0.85, 0.12, 0.1, 1])
    for k in range(1, MAX_GATES + 1):
        _add_arch(s, f"gate{k}", str(k), [0.12, 0.35, 0.85, 1])


def _add_arch(s, name, word, banner, half_width=GATE_HALF_WIDTH, height=2.9, px=0.12):
    arch = s.worldbody.add_body(name=name, mocap=True, pos=[0, 0, ARCH_PARKED])
    show = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0, density=0, group=0)
    white = [0.95, 0.95, 0.95, 1]
    for side, y in (("left", half_width), ("right", -half_width)):  # env checks these for a crash
        arch.add_geom(name=f"{name}_post_{side}", size=[0.06, 0.06, height / 2], pos=[0, y, height / 2],
                      rgba=white, **show)
    arch.add_geom(size=[0.03, half_width, 0.45], pos=[0, 0, height - 0.45], rgba=banner, **show)
    arch.add_geom(size=[0.15, half_width, 0.002], pos=[0, 0, 0.002], rgba=white, **show)  # the line
    cols = 4 * len(word) - 1  # 3 columns a letter, 1 between
    for k, letter in enumerate(word):  # facing the rider, who arrives along +x: left is +y
        for row, line in enumerate(ARCH_FONT[letter]):
            for c, on in enumerate(line):
                if on == "#":
                    col = 4 * k + c
                    arch.add_geom(size=[0.01, px / 2, px / 2], rgba=white, **show,
                                  pos=[-0.04, (cols / 2 - col - 0.5) * px, height - 0.15 - (row + 0.5) * px])


def _add_welds_and_key(s, pose, hands, mount="bolted"):
    m = s.compile()
    d = mujoco.MjData(m)
    _set_pose(m, d, pose)
    mujoco.mj_kinematics(m, d)
    if mount in PEDALING:  # turn each pedal on its axle to lie flat under the sole, then clip in
        for side in SIDES:
            sole_normal = d.xmat[m.body(f"{side}_ankle_roll_link").id].reshape(3, 3)[:, 2]
            d.qpos[m.joint(f"pedal_{side}").qposadr[0]] = np.arctan2(sole_normal[0], sole_normal[2])
        mujoco.mj_kinematics(m, d)
    for side in SIDES:
        if hands == "pin":  # the hand's grip point stays on the bar's grip point
            s.add_equality(name=f"hold_{side}_hand", type=mujoco.mjtEq.mjEQ_CONNECT,
                           objtype=mujoco.mjtObj.mjOBJ_SITE, name1=f"{side}_grip", name2=f"grip_{side}")
        held = {"bolted": [(f"{side}_ankle_roll_link", "frame")],
                "pedal": [(f"{side}_ankle_roll_link", f"pedal_{side}")],
                "free-pedal": [(f"{side}_ankle_roll_link", f"pedal_{side}")]}.get(mount, [])
        if hands == "weld":
            held.insert(0, (f"{side}_wrist_yaw_link", "fork"))
        for child, parent in held:
            relpos, relquat = _relpose(d, m.body(parent).id, m.body(child).id)
            weld = s.add_equality(name=f"weld_{child}", type=mujoco.mjtEq.mjEQ_WELD,
                                  objtype=mujoco.mjtObj.mjOBJ_BODY, name1=child, name2=parent,
                                  data=np.r_[np.zeros(3), relpos, relquat, 1.0])
            if mount in PEDALING:  # pedaling legs push ~1300 N through the clip: at the default
                weld.solref, weld.solimp = CLIP_SOLREF, CLIP_SOLIMP  # softness the foot pulled 2.5 cm off
    key = s.add_key(name="ride", qpos=d.qpos.copy())
    ctrl = np.zeros(m.nu)
    for i in range(m.nu):
        a = m.actuator(i)
        if a.trntype == mujoco.mjtTrn.mjTRN_JOINT and m.joint(a.trnid[0]).name in pose:
            ctrl[i] = pose[m.joint(a.trnid[0]).name]
    key.ctrl = ctrl


def _relpose(d, parent, child):
    """Pose of `parent` in `child`'s frame: MuJoCo's weld relpose for body1=child, body2=parent."""
    rc, rp = d.xmat[child].reshape(3, 3), d.xmat[parent].reshape(3, 3)
    relpos = rc.T @ (d.xpos[parent] - d.xpos[child])
    relquat = np.zeros(4)
    mujoco.mju_mat2Quat(relquat, (rc.T @ rp).ravel())
    return relpos, relquat


def g1_joints(m):
    return [m.joint(i).name for i in range(m.njnt)
            if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE and m.joint(i).name not in BIKE_JOINTS]


def _set_pose(m, d, pose):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = bike.wheel_radii(m)[0]
    for name, q in pose.items():
        d.qpos[m.joint(name).qposadr[0]] = q


# Waist posture the solver holds (rad): square to the bike, leaning a little forward.
# The arms and legs adapt around it.
POSTURE = {"waist_pitch_joint": 0.25, "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0}

# A seated starting guess for the solver: hips and knees bent, arms forward.
GUESS = {
    **POSTURE,
    "left_hip_pitch_joint": -1.2, "right_hip_pitch_joint": -1.2,
    "left_knee_joint": 1.4, "right_knee_joint": 1.4,
    "left_shoulder_pitch_joint": -0.6, "right_shoulder_pitch_joint": -0.6,
    "left_elbow_joint": 0.6, "right_elbow_joint": 0.6,
}


def _bar_direction(side):
    """Along the grip toward the stem, with the bike level and straight: the grips run sideways."""
    return np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])


def _align(axis, target, jr):
    """Rows and error that turn `axis` toward `target`, leaving the spin about `axis` free."""
    return (np.eye(3) - np.outer(axis, axis)) @ jr, np.cross(axis, target)


# The arm can reach the bar more than one way (the wrist can roll either way
# round), and the solver settles on whichever it starts nearest. Try a few.
ARM_STARTS = [
    {"shoulder_pitch_joint": sp, "elbow_joint": el, "wrist_roll_joint": wr}
    for sp in (-0.4, -0.9) for el in (0.0, 0.6) for wr in (-1.4, 0.0, 1.4)
]


@lru_cache(maxsize=4)
def solve_pose(iters=800, mount="bolted"):
    """Joint angles that put the palms on the grips and the feet flat on the pedals.

    Returns the pose and its worst miss on what must hold (m or rad).
    """
    best = None
    for arm in ARM_STARTS:
        guess = dict(GUESS)
        for joint, v in arm.items():  # mirror the roll for the right arm
            guess[f"left_{joint}"] = v
            guess[f"right_{joint}"] = -v if joint == "wrist_roll_joint" else v
        pose, miss, soft = _solve(guess, iters, mount)
        if best is None or (round(miss, 3), soft) < (round(best[1], 3), best[2]):
            best = (pose, miss, soft)
    return best[0], best[1]


def _solve(guess, iters, mount, crank=None):
    m = _spec(mount=mount, pinned=True).compile()
    foot_point, foot_on_pedal = FOOT_ON_PEDAL[mount]
    d = mujoco.MjData(m)
    names = g1_joints(m)
    qadr = np.array([m.joint(n).qposadr[0] for n in names])
    vadr = np.array([m.joint(n).dofadr[0] for n in names])
    lo, hi = m.jnt_range[[m.joint(n).id for n in names]].T
    q = np.array([guess.get(n, 0.0) for n in names])
    q0 = q.copy()
    _set_pose(m, d, {})
    if crank is not None:  # the pedals somewhere round the circle, held level on their axles
        d.qpos[m.joint("crank").qposadr[0]] = crank
        for side in SIDES:
            d.qpos[m.joint(f"pedal_{side}").qposadr[0]] = -crank
    frame_rot = np.eye(3)  # the frame sits level at the reset pose
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for it in range(iters):
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        rows, errs = [], []  # must hold
        soft_rows, soft_errs = [], []  # preferred, where the rest allows
        for side in SIDES:
            # The bar in the hand, running across the palm (along the hand's width).
            hand = m.site(f"{side}_grip").id
            mujoco.mj_jacSite(m, d, jp, jr, hand)
            rows.append(jp[:, vadr]); errs.append(d.site(f"grip_{side}").xpos - d.site_xpos[hand])
            R = d.site_xmat[hand].reshape(3, 3)
            J_, e_ = _align(R[:, 2], _bar_direction(side), jr[:, vadr])
            rows.append(J_); errs.append(e_)
            # Palm down onto it.
            J_, e_ = _align(PALM_SIGN[side] * R[:, 1], PALM_FACING, jr[:, vadr])
            soft_rows.append(J_); soft_errs.append(e_)
            for joint in WRISTS_NEUTRAL:
                i = names.index(f"{side}_{joint}")
                soft_rows.append(np.eye(len(q))[i][None]); soft_errs.append([-q[i]])
            # Ankle over the pedal, foot square to the bike. Its pitch is free: the heel can drop.
            foot = m.site(f"{side}_{foot_point}").id
            mujoco.mj_jacSite(m, d, jp, jr, foot)
            if mount in PEDALING:  # on the pedal's top face, which turns to lie under the sole
                sole_normal = d.site_xmat[foot].reshape(3, 3)[:, 2]
                target = d.xpos[m.body(f"pedal_{side}").id] + PEDAL_TOP * sole_normal
            else:
                target = d.site(f"pedal_{side}").xpos + foot_on_pedal
            rows.append(jp[:, vadr]); errs.append(target - d.site_xpos[foot])
            foot_y = d.site_xmat[foot].reshape(3, 3)[:, 1]
            across = np.eye(3) - np.outer(foot_y, foot_y)  # rotations that move the foot's y axis
            rows.append(across @ jr[:, vadr]); errs.append(np.cross(foot_y, frame_rot[:, 1]))
            if mount in PEDALING and it < FLAT_UNTIL * iters:  # the foot flat, where the ankle allows
                foot_z = d.site_xmat[foot].reshape(3, 3)[:, 2]
                J_, e_ = _align(foot_z, frame_rot[:, 2], jr[:, vadr])
                soft_rows.append(J_); soft_errs.append(e_)
        for name, target in POSTURE.items():
            i = names.index(name)
            rows.append(np.eye(len(q))[i][None]); errs.append([target - q[i]])
        J, e = np.vstack(rows), np.concatenate(errs)
        # Damped least squares on what must hold; the preferences, then a gentle pull
        # back toward the starting guess, only in the motions that leave it alone.
        lam = 1e-3
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(len(e)), e)
        null = np.eye(len(q)) - np.linalg.pinv(J) @ J
        Js, es = np.vstack(soft_rows) @ null, np.concatenate(soft_errs)
        dq += 0.5 * np.linalg.pinv(Js, rcond=1e-3) @ es
        dq += null @ (0.02 * (q0 - q))
        q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
    return {n: float(v) for n, v in zip(names, q)}, float(np.abs(e).max()), float(np.abs(es).sum())


LEGS = [f"{side}_{j}_joint" for side in SIDES for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]


@lru_cache(maxsize=2)
def pedal_cycle(n=36, iters=300, mount="pedal"):
    """Leg joint angles with the feet on the pedals at n crank angles round the circle, from the
    riding pose: what a scripted pedaling check plays back. Returns (angles, poses)."""
    pose, _ = solve_pose(mount=mount)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    poses, guess = [], dict(pose)
    for a in angles:
        guess, miss, _ = _solve(guess, iters, mount, crank=a)
        if miss > 0.01:
            raise RuntimeError(f"the legs can't follow the pedals at {np.degrees(a):.0f} deg (miss {miss:.3f} m)")
        poses.append({j: guess[j] for j in LEGS})
    return angles, poses


@lru_cache(maxsize=1)
def build_xml():
    pose, residual = solve_pose()
    if residual > 0.01:
        raise RuntimeError(f"the G1 can't reach the grips and pedals (worst miss {residual:.3f} m)")
    return _spec(pose).to_xml()


def make(hands="pin", mount="bolted"):
    pose, _ = solve_pose(mount=mount)
    m = _spec(pose, hands, mount).compile()
    return m, mujoco.MjData(m)
