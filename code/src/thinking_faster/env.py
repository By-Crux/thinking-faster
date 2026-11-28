"""One ride: the G1 on the mock bike, rolling toward a waypoint.

Every arm uses this. A ride starts rolling straight at `start_speed` in the
riding pose. Each control step (50 ms, 20 Hz) takes joint targets for the
G1's 29 joints and a throttle (target speed, m/s), and returns what the rider
can sense. The ride ends when the rider falls, reaches the waypoint, or runs
out of time. On the free mounts the throttle is on the right grip: let go of it
and the motor cuts out. With `gates`, it's a course: pass each gate in order, then the
finish. With `solid_gates` (the course task's rule), a gate counts when the
bike crosses the line between its posts, and the posts are solid: the bike
and robot collide with them and the physics plays out. Without it (the first
course rides), coming within REACHED of a gate's centre counted, and the
posts were scenery.

Signs in what the rider sees: lean, steer and the waypoint's bearing are
positive to the RIGHT. Angles in radians, distances in m, speeds in m/s.
"""

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from thinking_faster import bike, rider

CONTROL_DT = 0.05
MAX_SPEED = 6.0
FALLEN_LEAN = 0.8  # rad, about 46 degrees
REACHED = 1.5  # m from the waypoint
POST_HITTER = 4  # contype bit for the bike's and G1's visual geoms: they collide with solid posts only
# Free mount (Arm 1.2): a hand lets go when its grip is pulled harder than this, and
# grabs the bar again when its grip point comes back within REGRAB of it.
# Normal riding pulls 20-40 N on a grip; yanking an arm off the bar or throwing the torso
# back pulls 90-125 N. (The G1's 25 N m arms can't pull much harder than that.)
GRIP_STRENGTH = 100.0  # N
REGRAB = 0.02  # m
OFF_THE_BIKE = 0.25  # m from the saddle: the rider has come off
# Free mounts: the rider has come off, even with its hips still on the saddle, once its torso
# tips further than this from upright. Claude's free rides (Arm 2) stayed within 36 degrees while
# riding; Arm 3's first free run learned to ride hanging head down with its hips on the saddle.
TIPPED = np.radians(60)
TOUCH = 0.003  # m: closer than this counts as touching (the rider starts a hair above seat and pedals)
# Free-pedal mount: a clipped-in foot comes out when pulled off its pedal or twisted on it
# harder than this, and clips back in when it's back within REGRAB and RECLIP_ANGLE of its place.
# Set just above the most Claude's own pedaling put through the clips on the bolted pedal bike
# (Arm 1.3, replayed: pulls up to 960 N on the upstroke, twists up to 48 N m), so pedaling the
# way it did keeps the feet in, and a crash, a shove or legs fighting the pedals pops them out.
CLIP_PULL = 1000.0  # N
CLIP_TWIST = 55.0  # N m
RECLIP_ANGLE = 0.35  # rad, about 20 degrees
# Pedal mount (Arm 1.3): the cranks drive the rear wheel through a chain, 2 wheel turns per
# crank turn, with a freewheel: pedaling forward faster than the wheel drives it, otherwise
# the wheel runs on. The drive is a stiff one-way coupling on the speed difference, capped
# at what a real chain could pass on from these legs: about 140 N m at the cranks, so 70 at
# the wheel. (The first two pedal rides had a soft, uncapped coupling: the cranks could spin
# up and slam in, 188 N m at the wheel, pulling wheelies. Conditions keep their values.)
CHAIN_RATIO = 2.0
CHAIN_STIFFNESS = 1000.0  # N m at the wheel per rad/s the cranks are ahead
CHAIN_CAP = 70.0  # N m at the wheel
# Rolling resistance and air drag (resistance=True), so a bike that isn't pedaled slows down.
ROLLING = 0.015  # rolling resistance coefficient, knobby kid's tires
DRAG_AREA = 0.5  # m^2, drag coefficient times frontal area, rider upright
AIR = 1.2  # kg/m^3


@dataclass
class Shove:
    """A sideways push on the rider's torso. Positive pushes it to the right."""
    at: float = 3.0  # s into the ride
    force: float = 0.0  # N
    duration: float = 0.1  # s


@dataclass
class Conditions:
    start_speed: float = 3.0
    waypoint: tuple = (30.0, 0.0)  # the finish: m ahead, m to the left of the start line
    gates: tuple = ()  # course gates to pass in order before the finish, same coordinates
    solid_gates: bool = False  # cross between the posts to pass; the posts are solid
    solid_bike: bool = False  # the robot collides with the bike's frame, fork, motor, cranks and tires (rider.py)
    self_collision: bool = False  # the robot collides with itself, but for rider.SELF_TOUCHING
    motor_torque: float | None = bike.MOTOR_TORQUE  # N m at the rear wheel; None: uncapped (the first rides)
    mount: str = "bolted"  # "free": held by friction and its grips; "pedal": legs drive the bike;
    # "free-pedal": both (rider.py)
    resistance: bool = False  # rolling resistance and air drag slow the bike
    chain_stiffness: float = CHAIN_STIFFNESS  # pedal mount, see above
    chain_cap: float | None = CHAIN_CAP  # None: uncapped
    # A hand or foot that let go takes hold again only once it has come away from its place
    # and back ("away"). Arm 1.2's rides had "instant": still in place a millisecond after letting
    # go, it took hold again, so an overloaded grip flickered off and on until the hand slid 2 cm.
    regrab: str = "away"
    max_time: float = 30.0
    shove: Shove = field(default_factory=Shove)
    backpack: float = 0.0  # kg, hidden from the rider
    friction: float = 1.5  # tire grip, hidden from the rider


@dataclass
class Outcome:
    done: bool = False
    fallen: bool = False
    reached: bool = False
    timed_out: bool = False
    hit_post: bool = False  # touched a gate post at some point (solid_gates); doesn't end the ride
    off_bike: bool = False  # a fall off the bike (free mounts): the hips off the saddle, or the torso tipped past TIPPED


class Ride:
    def __init__(self, conditions=None, hands="pin"):
        self.mount = (conditions or Conditions()).mount
        self.free, self.pedaling = self.mount in rider.FREE, self.mount in rider.PEDALING
        self.model, self.data = rider.make(hands, self.mount)
        m = self.model
        self.joints = rider.g1_joints(m)
        self._qadr = np.array([m.joint(n).qposadr[0] for n in self.joints])
        self._vadr = np.array([m.joint(n).dofadr[0] for n in self.joints])
        self._act = np.array([self._actuator_for(n) for n in self.joints])
        self._lo, self._hi = m.actuator_ctrlrange[self._act].T
        self._drive = m.actuator("drive").id
        self._torso = m.body("torso_link").id
        self._pack = m.body("backpack").id
        self._pack_geom = m.geom("backpack").id
        self._frame = m.body("frame").id
        self._tires = [m.geom("rear_tire").id, m.geom("front_tire").id, m.geom("floor").id]
        self._g1_geoms = {i for i in range(m.ngeom) if m.geom_contype[i] & rider.G1_CONTYPE}
        # Solid posts collide with everything on the bike: the tires (contype 1), the
        # G1 (2), and the bike's and G1's visual geoms, which otherwise collide with
        # nothing and get their own bit here. The posts' conaffinity is set per ride.
        for g in range(m.ngeom):
            if (m.body(m.geom_bodyid[g]).rootid[0] == self._frame and m.geom_contype[g] == 0
                    and m.geom_bodyid[g] != self._pack):
                m.geom_contype[g] = POST_HITTER
        pelvis = m.body("pelvis").id
        def on_g1(body):
            while body:
                if body == pelvis:
                    return True
                body = m.body_parentid[body]
            return False
        # What a solid bike is made of (rider.solid_bike_bit, which also chose what compiled with
        # rider.SOLID_LATER). Value: the G1 bit it stops.
        self._bike_geoms = {}
        for g in range(m.ngeom):
            body = m.geom_bodyid[g]
            if m.body_rootid[body] != m.body_rootid[self._frame] or on_g1(body) or body == self._pack:
                continue
            bit = rider.solid_bike_bit(m.geom(g).name, m.body(body).name, m.geom_group[g])
            if bit is not None:
                self._bike_geoms[g] = bit
        # As compiled: SOLID_LATER, and the tires' bit for the floor.
        self._bike_affinity = {g: int(m.geom_conaffinity[g]) for g in self._bike_geoms}
        self._posts = {m.geom(f"{a}_post_{side}").id: f"{a} {side} post"
                       for a in ["goal"] + [f"gate{k}" for k in range(1, rider.MAX_GATES + 1)]
                       for side in ("left", "right")}
        self._floor = m.geom("floor").id
        self._mass = float(m.body_subtreemass[self._frame]) + (
            float(m.body_subtreemass[m.body("pelvis").id]) if self.free else 0.0)
        self._wheel_dof = m.joint("rear_wheel").dofadr[0]
        self._rear_radius = bike.wheel_radii(m)[0]
        if self.pedaling:
            self._crank = m.joint("crank")
        if self.free:
            self._g1_free = m.joint("floating_base_joint").dofadr[0]
            self._pelvis = m.body("pelvis").id
            self._seat = m.geom("seat").id
            self._pedals = {side: m.geom(f"rest_pedal_{side}").id for side in rider.SIDES}
            colliding = lambda body: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(body).id
                                      and m.geom_contype[g] & rider.G1_CONTYPE]
            self._feet = {side: colliding(f"{side}_ankle_roll_link") for side in rider.SIDES}
            self._pelvis_geoms = colliding("pelvis")
            self._grip_eq = {side: m.equality(f"hold_{side}_hand").id for side in rider.SIDES}
            self._grip_sites = {side: (m.site(f"{side}_grip").id, m.site(f"grip_{side}").id) for side in rider.SIDES}
            # Clipped-in feet (free-pedal): the welds env lets go and clips back in, and what they join.
            self._clip_eq = ({side: m.equality(f"weld_{side}_ankle_roll_link").id for side in rider.SIDES}
                             if self.pedaling else {})
            self._clip_bodies = {side: (m.body(f"{side}_ankle_roll_link").id, m.body(f"pedal_{side}").id)
                                 for side in self._clip_eq}
        self._steps_per_control = int(round(CONTROL_DT / m.opt.timestep))
        self.pose = dict(zip(self.joints, m.key("ride").ctrl[self._act]))
        self.reset(conditions)

    def _actuator_for(self, joint):
        m = self.model
        for i in range(m.nu):
            if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and m.joint(m.actuator_trnid[i, 0]).name == joint:
                return i
        raise KeyError(joint)

    # --- ride lifecycle -------------------------------------------------

    def reset(self, conditions=None):
        self.conditions = conditions or Conditions()
        c, m, d = self.conditions, self.model, self.data
        m.body_mass[self._pack] = max(c.backpack, rider.BACKPACK_MIN_MASS)
        w, h, dz = 2 * rider.BACKPACK_HALF  # a solid box
        mass = m.body_mass[self._pack]
        m.body_inertia[self._pack] = mass / 12 * np.array([h * h + dz * dz, w * w + dz * dz, w * w + h * h])
        m.geom_rgba[self._pack_geom, 3] = 1.0 if c.backpack > 0 else 0.0
        for g in self._tires:
            m.geom_friction[g, 0] = c.friction
        m.actuator_forcelimited[self._drive] = c.motor_torque is not None
        m.actuator_forcerange[self._drive] = (-(c.motor_torque or 0), c.motor_torque or 0)
        for g in self._posts:
            m.geom_conaffinity[g] = 1 | rider.G1_CONTYPE | POST_HITTER if c.solid_gates else 0
        for g, bit in self._bike_geoms.items():
            m.geom_conaffinity[g] = self._bike_affinity[g] | (bit if c.solid_bike else 0)
        for g in self._g1_geoms:  # only the G1's shapes have its bit in their contype: they meet each other
            m.geom_conaffinity[g] = rider.G1_CONTYPE if c.self_collision else 0
        self._refresh_body_collision()
        self.touching = []  # posts touched during the last step, by name
        self._came_away = set()  # released grips and clips that have since left their place: ("grip", side)
        if c.mount != self.mount:
            raise ValueError("a Ride's mount is fixed when it's made; make a new Ride")
        bike.roll_off(m, d, c.start_speed, key="ride")
        if self.free:  # the rider rolls along with the bike, both hands on the bars (and feet clipped in)
            d.qvel[self._g1_free] = c.start_speed
            d.eq_active[list(self._grip_eq.values()) + list(self._clip_eq.values())] = 1
            mujoco.mj_forward(m, d)
        if len(c.gates) > rider.MAX_GATES:
            raise ValueError(f"at most {rider.MAX_GATES} gates")
        self._targets = [np.array(p, dtype=float) for p in (*c.gates, c.waypoint)]
        self._next = 0  # index into _targets
        self._place_arches()
        self._last_xy = d.xpos[self._frame][:2].copy()
        self.targets = np.array([self.pose[n] for n in self.joints])
        self.throttle = 0.0 if self.pedaling else c.start_speed
        self._apply()
        self.outcome = Outcome()
        self.steps = 0
        self.log = [self._record()]
        return self.observe()

    def step(self, targets=None, throttle=None, on_physics_step=None):
        """Set joint targets (all 29 as an array, or some by name) and/or the throttle; advance 50 ms.

        Joints left out keep their previous targets. Targets outside a joint's range are clipped.
        `on_physics_step()` is called after each 1 ms physics step (the video renderer uses it).
        """
        if self.outcome.done:
            raise RuntimeError("the ride is over")
        self.command(targets, throttle)
        c, m, d = self.conditions, self.model, self.data
        touching = set()
        for _ in range(self._steps_per_control):
            s = c.shove
            d.xfrc_applied[self._torso, 1] = -s.force if s.at <= d.time < s.at + s.duration else 0.0
            if self.pedaling:
                self._drive_chain()
            if c.resistance:
                self._resist()
            mujoco.mj_step(m, d)
            if c.solid_gates:
                touching |= self._post_contacts()
            if self.free:
                self._grip_or_let_go()
                self._clip_or_let_go()
                self._drive_motor()
            if on_physics_step:
                on_physics_step()
        self.touching = sorted(touching)
        self.outcome.hit_post = self.outcome.hit_post or bool(touching)
        d.xfrc_applied[self._torso] = 0
        d.xfrc_applied[self._frame] = 0
        d.qfrc_applied[:] = 0
        self.steps += 1
        self._check_outcome()
        self.log.append(self._record())
        return self.observe()

    def _place_arches(self):
        """Arches at the gates and the finish, each facing the way the rider arrives. Video only."""
        m, d = self.model, self.data
        names = [f"gate{k + 1}" for k in range(len(self.conditions.gates))] + ["goal"]
        self._arches, self._facing = names, []
        prev = d.xpos[self._frame][:2].copy()
        for k in range(1, rider.MAX_GATES + 1):
            d.mocap_pos[m.body(f"gate{k}").mocapid[0]] = [0, 0, rider.ARCH_PARKED]
        for name, p in zip(names, self._targets):
            h = np.arctan2(*(p - prev)[::-1])
            mid = m.body(name).mocapid[0]
            d.mocap_pos[mid], d.mocap_quat[mid] = [*p, 0.0], [np.cos(h / 2), 0, 0, np.sin(h / 2)]
            self._facing.append(np.array([np.cos(h), np.sin(h)]))
            prev = p
        mujoco.mj_kinematics(m, d)

    def command(self, targets=None, throttle=None):
        """Set joint targets and/or the throttle without moving the sim (step does both)."""
        if targets is not None:
            if isinstance(targets, dict):
                for name, q in targets.items():
                    self.targets[self.joints.index(name)] = q
            else:
                self.targets = np.asarray(targets, dtype=float).copy()
        if throttle is not None:
            self.throttle = float(throttle)
        self.targets = np.clip(self.targets, self._lo, self._hi)
        self.throttle = float(np.clip(self.throttle, 0.0, MAX_SPEED))
        self._apply()

    def _apply(self):
        self.data.ctrl[self._act] = self.targets
        self._drive_motor()

    def _drive_motor(self):
        """The throttle is on the right grip: with the right hand off it (free mounts), the motor
        neither drives nor brakes, and the bike coasts. (The drive is a speed servo: asking for the
        wheel's own speed asks for no torque.)"""
        d = self.data
        if self.free and not d.eq_active[self._grip_eq["right"]]:
            d.ctrl[self._drive] = d.qvel[self._wheel_dof]
        else:
            d.ctrl[self._drive] = self.throttle / self._rear_radius

    def _check_outcome(self):
        m, d, c, o = self.model, self.data, self.conditions, self.outcome
        rider_down = any({d.contact[i].geom1, d.contact[i].geom2} & self._g1_geoms
                         and self._floor in (d.contact[i].geom1, d.contact[i].geom2) for i in range(d.ncon))
        if self.free:
            off_saddle = (np.linalg.norm(d.xpos[self._pelvis] - d.site_xpos[m.site("saddle").id])
                          > OFF_THE_BIKE + np.linalg.norm(rider.PELVIS_ON_SADDLE[self.mount]))
            tipped = d.xmat[self._torso][8] < np.cos(TIPPED)  # the torso's up axis, its height
            o.off_bike = bool(off_saddle or tipped)
        o.fallen = abs(bike.lean(m, d)) > FALLEN_LEAN or rider_down or o.off_bike
        if c.solid_gates:
            crossed = not o.fallen and self._crossed(self._next)
            if crossed and self._next < len(self._targets) - 1:
                self._next += 1  # through a gate
                crossed = False
            o.reached = crossed
        else:
            while not o.fallen and self._next < len(self._targets) - 1 and self._distance() < REACHED:
                self._next += 1  # through a gate
            o.reached = not o.fallen and self._next == len(self._targets) - 1 and self._distance() < REACHED
        self._last_xy = d.xpos[self._frame][:2].copy()
        o.timed_out = not (o.fallen or o.reached) and d.time >= c.max_time - 1e-9
        o.fallen, o.reached, o.timed_out, o.hit_post = map(bool, (o.fallen, o.reached, o.timed_out, o.hit_post))
        o.done = o.fallen or o.reached or o.timed_out

    def _crossed(self, k):
        """Did the bike's frame cross arch k's line, between its posts, since the last step?"""
        p, f = self._targets[k], self._facing[k]
        before, now = (self._last_xy - p) @ f, (self.data.xpos[self._frame][:2] - p) @ f
        side = (self.data.xpos[self._frame][:2] - p) @ np.array([-f[1], f[0]])
        return before < 0 <= now and abs(side) < rider.GATE_HALF_WIDTH

    def _refresh_body_collision(self):
        """MuJoCo's broad phase skips bodies by flags compiled from their geoms; redo them after edits."""
        m = self.model
        m.body_contype[:] = 0
        m.body_conaffinity[:] = 0
        for g in range(m.ngeom):
            m.body_contype[m.geom_bodyid[g]] |= m.geom_contype[g]
            m.body_conaffinity[m.geom_bodyid[g]] |= m.geom_conaffinity[g]

    def _drive_chain(self):
        d = self.data
        crank_speed = d.qvel[self._crank.dofadr[0]]
        ahead = CHAIN_RATIO * crank_speed - d.qvel[self._wheel_dof]
        c = self.conditions
        torque = c.chain_stiffness * max(ahead, 0.0)  # only when the cranks are ahead: the freewheel
        if c.chain_cap is not None:
            torque = min(torque, c.chain_cap)
        d.qfrc_applied[self._wheel_dof] = torque
        d.qfrc_applied[self._crank.dofadr[0]] = -CHAIN_RATIO * torque

    def _resist(self):
        d = self.data
        v = d.qvel[:2]  # the frame's free joint: world-frame velocity
        speed = float(np.linalg.norm(v))
        force = ROLLING * self._mass * 9.81 + 0.5 * AIR * DRAG_AREA * speed**2
        d.xfrc_applied[self._frame, :2] = -force * v / speed if speed > 0.05 else 0.0

    def _grip_or_let_go(self):
        """A grip lets go when pulled past GRIP_STRENGTH; a free hand back at its grip takes hold."""
        m, d = self.model, self.data
        for side, eq in self._grip_eq.items():
            if d.eq_active[eq]:
                rows = np.flatnonzero((d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                                      & (d.efc_id[:d.nefc] == eq))
                if rows.size and np.linalg.norm(d.efc_force[rows]) > GRIP_STRENGTH:
                    d.eq_active[eq] = 0
            else:
                hand, bar = self._grip_sites[side]
                if self._back_in_place(("grip", side), np.linalg.norm(d.site_xpos[hand] - d.site_xpos[bar]) < REGRAB):
                    d.eq_active[eq] = 1

    def _back_in_place(self, part, in_place):
        """Whether a released grip or clip takes hold again: in place, having first come away."""
        if self.conditions.regrab == "instant":
            return in_place
        if not in_place:
            self._came_away.add(part)
            return False
        if part in self._came_away:
            self._came_away.discard(part)
            return True
        return False

    def clip_load(self, side):
        """How hard a clipped-in foot is being pulled off its pedal (N, along the sole) and twisted
        on it (N m, about the sole's normal). Pushing down on the pedal isn't a pull."""
        m, d = self.model, self.data
        rows = np.flatnonzero((d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                              & (d.efc_id[:d.nefc] == self._clip_eq[side]))
        if rows.size < 6:
            return 0.0, 0.0
        f = d.efc_force[rows]  # the weld's force and torque on the foot, world frame
        normal = d.xmat[self._clip_bodies[side][0]].reshape(3, 3)[:, 2]  # out of the sole, into the foot
        # The rotation rows carry about twice the torque (MuJoCo's half-angle error): a steady
        # 5 N m twist reads 9.7 there.
        return float(max(0.0, -f[:3] @ normal)), float(abs(f[3:6] @ normal)) / 2

    def _clip_or_let_go(self):
        """A clip lets go when the foot is pulled off the pedal past CLIP_PULL or twisted past
        CLIP_TWIST; an unclipped foot clips back in when it's back in place on its pedal."""
        m, d = self.model, self.data
        for side, eq in self._clip_eq.items():
            if d.eq_active[eq]:
                pull, twist = self.clip_load(side)
                if pull > CLIP_PULL or twist > CLIP_TWIST:
                    d.eq_active[eq] = 0
            else:
                foot, pedal = self._clip_bodies[side]
                relpos, relquat = rider._relpose(d, pedal, foot)
                want = m.eq_data[eq]
                off = np.linalg.norm(relpos - want[3:6])
                turned = 2 * np.arccos(min(1.0, abs(float(relquat @ want[6:10]))))
                if self._back_in_place(("clip", side), off < REGRAB and turned < RECLIP_ANGLE):
                    d.eq_active[eq] = 1

    def _touch(self):
        """What the free rider feels: seat, each foot on its pedal, each hand's grip."""
        m, d = self.model, self.data
        fromto = np.zeros(6)

        def near(rest, geoms):
            return any(mujoco.mj_geomDistance(m, d, rest, g, 0.01, fromto) < TOUCH for g in geoms)

        feet = ({"feet_clipped": {side: bool(d.eq_active[eq]) for side, eq in self._clip_eq.items()}} if self.pedaling
                else {"feet_on_pedals": {side: near(self._pedals[side], self._feet[side]) for side in rider.SIDES}})
        return {
            "seated": near(self._seat, self._pelvis_geoms),
            **feet,
            "grips": {side: bool(d.eq_active[eq]) for side, eq in self._grip_eq.items()},
        }

    def _post_contacts(self):
        d = self.data
        return {self._posts[g] for i in range(d.ncon) for g in (d.contact[i].geom1, d.contact[i].geom2)
                if g in self._posts}

    # --- what the rider senses -----------------------------------------

    def _heading(self):
        R = self.data.xmat[self._frame].reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])  # yaw, counterclockwise from +x

    def _to_waypoint(self):  # the next gate, or the finish once they're all passed
        return self._targets[self._next] - self.data.xpos[self._frame][:2]

    def _distance(self):
        return float(np.linalg.norm(self._to_waypoint()))

    def course_position(self):
        """Not for riders (Arm 3's training reward): the bike's (x, y), and the next gate's (or the
        finish's) centre and the way through it."""
        return self.data.xpos[self._frame][:2].copy(), self._targets[self._next], self._facing[self._next]

    def observe(self):
        m, d = self.model, self.data
        to = self._to_waypoint()
        bearing_left = np.arctan2(to[1], to[0]) - self._heading()
        bearing_left = (bearing_left + np.pi) % (2 * np.pi) - np.pi
        # Torso tilt and spin in the bike's heading frame: forward, left, up.
        h = self._heading()
        fwd, left = np.array([np.cos(h), np.sin(h), 0.0]), np.array([-np.sin(h), np.cos(h), 0.0])
        up_axis = d.xmat[self._torso].reshape(3, 3)[:, 2]
        spin = d.cvel[self._torso][:3]  # world-frame angular velocity
        return {
            "time": round(float(d.time), 3),
            "speed": float(d.qvel[:2] @ fwd[:2]),
            "lean": float(bike.lean(m, d)),
            "lean_rate": float(bike.lean_rate(m, d)),
            "steer": float(bike.steer(m, d)),
            "steer_rate": float(bike.steer_rate(m, d)),
            "waypoint_bearing": float(-bearing_left),
            "waypoint_distance": self._distance(),
            "gates_passed": self._next,
            "gates_total": len(self.conditions.gates),
            "touching": list(self.touching),  # gate posts in contact during the last step
            **(self._touch() if self.free else {}),
            **({"crank_angle": float(d.qpos[self._crank.qposadr[0]] % (2 * np.pi)),
                "cadence": float(d.qvel[self._crank.dofadr[0]])} if self.pedaling else {}),
            "torso_tilt_right": float(np.arctan2(-up_axis @ left, up_axis[2])),
            "torso_tilt_forward": float(np.arctan2(up_axis @ fwd, up_axis[2])),
            "torso_spin": [float(spin @ fwd), float(spin @ left), float(spin[2])],  # rad/s about forward, left, up
            "joints": {n: (float(d.qpos[a]), float(d.qvel[v])) for n, a, v in zip(self.joints, self._qadr, self._vadr)},
            "targets": dict(zip(self.joints, map(float, self.targets))),
            "throttle": self.throttle,
            "outcome": asdict(self.outcome),
        }

    def _record(self):
        d = self.data
        return {"time": float(d.time), "qpos": d.qpos.copy(), "targets": self.targets.copy(),
                "throttle": self.throttle, "lean": float(bike.lean(self.model, d)),
                "x": float(d.xpos[self._frame][0]), "y": float(d.xpos[self._frame][1])}
