"""The bike in MuJoCo, in two versions.

- "benchmark": the benchmark bicycle exactly (Meijaard et al. 2007): its
  geometry, bodies and masses, including its 85 kg rigid rider. This is the
  physics reference the checks compare against.
- "mock": a ~12 kg e-bike sized for the G1 (1.3 m tall), with no rider. Its
  mass comes from its parts (aluminum tubes, fork, bar, saddle, a motor box
  at the bottom bracket, cranks and pedals held level), so MuJoCo works out
  the frame's and fork's mass, center of mass and inertia from the shapes.

MuJoCo's frame is x forward, y left, z up, so the paper's y and z flip:
heights become positive and xz products of inertia change sign. The frame
body's origin sits at the rear axle; the bike rolls along +x.

Wheels are thin ellipsoids, which touch the ground at the rim like the
paper's knife-edge wheels as the bike leans. Nothing you see collides; only
those ellipsoids (hidden in geom group 3) touch the ground. In the benchmark
version the parts' masses are ignored, since explicit inertials override
them. Sites mark where a rider attaches: grips, pedals, saddle.
"""

import mujoco
import numpy as np

from thinking_faster.whipple import PARAMS

TIRE_HALF_WIDTH = 0.01
# Stiff tire contact. MuJoCo's default lets the tires sink in, which shifts the
# weave by ~15%; at these settings the fitted eigenvalues match the paper's.
CONTACT = 'solref="0.002 1" solimp="0.99 0.999 0.001"'
# The rear hub motor's torque limit (N m). A small e-bike hub motor gives about
# 40: brisk acceleration, never a wheelie. Uncapped, a 1 m/s throttle step
# lifted the front wheel.
MOTOR_TORQUE = 40.0
# The pedal bike's saddle, lower than the e-bike's, so the G1's leg is at most 89% straight at
# the bottom of the stroke instead of fully stretched (m along the seat tube).
PEDAL_SADDLE_DROP = 0.05

FRAME_RGBA = "0.11 0.38 0.47 1"
METAL_RGBA = "0.78 0.79 0.82 1"
BLACK_RGBA = "0.07 0.07 0.08 1"

# Where the parts go. Lengths in m; bb is the bottom bracket relative to the
# rear axle; head, crown and steerer_top are distances up the steer axis from
# the fork's origin (level with the front axle); stem is (forward, up) from the
# steerer top; bar is (inner half-width, outer half-width, sweep back, rise):
# the middle section rises and sweeps back to the inner points, then the grips
# run straight out sideways to the outer points.
LAYOUT = {
    "benchmark": dict(
        wheelbase=PARAMS["wheelbase"], trail=PARAMS["trail"], steer_tilt=PARAMS["steer_tilt"],
        rear_radius=PARAMS["rear_radius"], front_radius=PARAMS["front_radius"],
        bb=(0.40, -0.03), crank=0.17, chainring=0.1,
        seat_angle=73, seat_tube=0.52, seatpost=0.17,
        crown=0.42, head=(0.42, 0.60), steerer_top=0.64, stem=(0.09, 0.025),
        bar=(0.11, 0.32, 0.035, 0.012),
    ),
    # A kid's 22" city bike: low saddle, short reach, a tall stem and swept riser
    # bars, so the G1's short arms reach the grips with elbows bent.
    "mock": dict(
        wheelbase=0.88, trail=0.07, steer_tilt=0.33,
        rear_radius=0.28, front_radius=0.28,
        bb=(0.36, -0.03), crank=0.14, chainring=0.08,
        seat_angle=72, seat_tube=0.36, seatpost=0.15,
        crown=0.34, head=(0.34, 0.50), steerer_top=0.58, stem=(-0.03, 0.12),
        bar=(0.10, 0.25, 0.12, 0.04),
    ),
}

# Mock e-bike wheels (tire, rim, spokes, hub): most of the mass sits at the rim.
MOCK_WHEELS = {"rear_mass": 1.7, "front_mass": 1.5}


def _v(*xs):
    return " ".join(f"{x:.6g}" for x in np.ravel(xs))


def _wheel_inertia(mass, radius):
    """(about a diameter, about the axle), for a wheel with ~75% of its mass at the rim."""
    axle = 0.75 * mass * radius**2
    return axle / 2, axle


def _tube(a, b, r, rgba=FRAME_RGBA, mass=0.0, name=None):
    m = f' mass="{mass:.4g}"' if mass else ""
    n = f' name="{name}"' if name else ""
    return f'<geom{n} type="capsule" fromto="{_v(a, b)}" size="{r:.4g}" rgba="{rgba}"{m}/>'


def _ring(radius, tube, n, rgba):
    """A torus of n capsules in the wheel's x-z plane."""
    th = np.linspace(0, 2 * np.pi, n + 1)
    pts = radius * np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], 1)
    return "\n".join(_tube(pts[i], pts[i + 1], tube, rgba) for i in range(n))


def _wheel_look(radius):
    hub, rim = 0.025, radius - 0.03
    parts = [
        _ring(radius - 0.018, 0.018, 40, BLACK_RGBA),  # tire
        _ring(rim, 0.008, 40, METAL_RGBA),  # rim
        f'<geom type="cylinder" size="{hub} 0.045" zaxis="0 1 0" rgba="{METAL_RGBA}"/>',
    ]
    for i in range(24):  # spokes, laced to alternate flanges
        th = 2 * np.pi * i / 24
        a = (hub * np.cos(th), 0.035 if i % 2 else -0.035, hub * np.sin(th))
        b = (rim * np.cos(th + 0.25), 0.0, rim * np.sin(th + 0.25))
        parts.append(_tube(a, b, 0.0018, METAL_RGBA))
    return "\n".join(parts)


def _frame_look(L, fork_pos, axis, crank=False, saddle_drop=0.0):
    """Diamond frame, saddle, motor box and cranks, in the frame body (origin at the rear axle).

    With `crank` (the pedal bike), the chainring, cranks and pedals go in a turning crank body
    instead (_crank_body) and there's no motor box. The saddle sits `saddle_drop` lower (m along
    the seat tube).
    """
    bb = np.array([L["bb"][0], 0.0, L["bb"][1]])
    a = np.radians(L["seat_angle"])
    seat_dir = np.array([-np.cos(a), 0.0, np.sin(a)])
    st = bb + L["seat_tube"] * seat_dir  # top of the seat tube
    h0, h1 = fork_pos + L["head"][0] * axis, fork_pos + L["head"][1] * axis  # head tube
    post = st + (L["seatpost"] - saddle_drop) * seat_dir
    down_tube_pitch = -np.degrees(np.arctan2(h0[2] - bb[2], h0[0] - bb[0]))
    parts = [
        _tube(bb, st, 0.017, mass=0.3), _tube(st, h1, 0.016, mass=0.3),
        _tube(bb, h0, 0.02, mass=0.45), _tube(h0, h1, 0.024, mass=0.2),
        _tube(post - 0.2 * seat_dir, post, 0.0135, METAL_RGBA, mass=0.3),
        f'<geom name="saddle_look" type="ellipsoid" pos="{_v(post + [0.0, 0, 0.022])}" size="0.12 0.06 0.022" rgba="{BLACK_RGBA}" mass="0.35"/>',
        f'<site name="saddle" pos="{_v(post + [0.0, 0, 0.045])}"/>',
    ]
    if not crank:  # motor and battery in one box along the down tube, driving the rear wheel by chain
        parts.append(f'<geom name="motor" type="box" pos="{_v(bb + [0.07, 0, 0.0])}" size="0.1 0.05 0.065" '
                     f'euler="0 {down_tube_pitch:.4g} 0" rgba="0.16 0.17 0.19 1" mass="4"/>')
    for side in (1, -1):
        drop = np.array([0.0, side * 0.065, 0.0])
        parts += [_tube(bb + [0, side * 0.02, 0], drop, 0.011, mass=0.15),
                  _tube(st - 0.03 * seat_dir, drop, 0.009, mass=0.12)]
    if crank:
        return "\n".join(parts)
    # Chainring on the right (-y), cranks level, pedals.
    parts.append(f'<geom type="cylinder" pos="{_v(bb + [0, -0.06, 0])}" size="{L["chainring"]} 0.003" '
                 f'zaxis="0 1 0" rgba="{METAL_RGBA}" mass="0.2"/>')
    for side, dx, name in ((-1, 1, "right"), (1, -1, "left")):
        a = bb + [0, side * 0.075, 0]
        b = bb + [dx * L["crank"], side * 0.075, 0]
        pedal = b + [0, side * 0.05, 0]
        parts += [
            _tube(a, b, 0.012, METAL_RGBA, mass=0.2, name=f"crank_look_{name}"),
            f'<geom name="pedal_look_{name}" type="box" pos="{_v(pedal)}" size="0.045 0.045 0.01" rgba="{BLACK_RGBA}" mass="0.2"/>',
            f'<site name="pedal_{name}" pos="{_v(pedal + [0, 0, 0.012])}"/>',
        ]
    return "\n".join(parts)


def _fork_look(L, axis, front_offset):
    """Fork, stem and handlebar, in the fork body (origin on the steer axis)."""
    crown = L["crown"] * axis
    top = L["steerer_top"] * axis
    stem = top + [L["stem"][0], 0, L["stem"][1]]
    inner_w, outer_w, sweep, rise = L["bar"]
    parts = [
        _tube(crown, top, 0.014, METAL_RGBA, mass=0.15),  # steerer, mostly hidden in the head tube
        _tube(top - 0.035 * axis, top + 0.01 * axis, 0.02, BLACK_RGBA),  # stem clamp
        _tube(top, stem, 0.017, BLACK_RGBA, mass=0.15),
        _tube(crown + [0, -0.055, 0], crown + [0, 0.055, 0], 0.02, mass=0.2),  # crown
    ]
    for side in (1, -1):
        parts.append(_tube(crown + [0, side * 0.05, 0], (front_offset, side * 0.05, 0), 0.013, mass=0.3))
    # Bar, grips and brake levers.
    centre = stem + [0, 0, 0.005]
    for side, name in ((1, "left"), (-1, "right")):
        inner = centre + [-sweep, side * inner_w, rise]
        outer = inner + [0, side * (outer_w - inner_w), 0]
        along = lambda f: inner + f * (outer - inner)
        parts += [
            _tube(centre, inner, 0.0159, BLACK_RGBA, mass=0.07, name=f"bar_{name}_0"),
            _tube(inner, outer, 0.0111, METAL_RGBA, mass=0.08, name=f"bar_{name}_1"),
            _tube(along(0.5), along(1.0), 0.017, BLACK_RGBA, mass=0.06, name=f"bar_{name}_2"),  # grip
            _tube(along(0.36), along(0.44), 0.014, BLACK_RGBA, name=f"bar_{name}_3"),  # lever clamp
            _tube(along(0.4) + [0.02, 0, -0.005], along(0.78) + [0.045, 0, -0.02], 0.005, METAL_RGBA, mass=0.05, name=f"bar_{name}_4"),  # lever
            f'<site name="grip_{name}" pos="{_v(along(0.75))}"/>',
        ]
    return "\n".join(parts)


def _crank_body(L):
    """The chainring, cranks and pedals as a body turning at the bottom bracket (joint "crank"),
    each pedal on its own axle (joints "pedal_left", "pedal_right"). Same shapes and masses as the
    fixed ones in _frame_look. At angle 0 the cranks are level, the right pedal forward; the angle
    grows as the pedals turn forward (the front pedal going down)."""
    bb = np.array([L["bb"][0], 0.0, L["bb"][1]])
    parts = [f'<body name="crank" pos="{_v(bb)}">',
             '<joint name="crank" type="hinge" axis="0 1 0"/>',
             f'<geom type="cylinder" pos="0 -0.06 0" size="{L["chainring"]} 0.003" zaxis="0 1 0" '
             f'rgba="{METAL_RGBA}" mass="0.2"/>']
    for side, dx, name in ((-1, 1, "right"), (1, -1, "left")):
        a, b = np.array([0, side * 0.075, 0.0]), np.array([dx * L["crank"], side * 0.075, 0.0])
        pedal = b + [0, side * 0.05, 0]
        parts += [_tube(a, b, 0.012, METAL_RGBA, mass=0.2, name=f"crank_look_{name}"),
                  f'<body name="pedal_{name}" pos="{_v(pedal)}">',
                  f'<joint name="pedal_{name}" type="hinge" axis="0 1 0"/>',
                  f'<geom name="pedal_look_{name}" type="box" size="0.045 0.045 0.01" rgba="{BLACK_RGBA}" mass="0.2"/>',
                  f'<site name="pedal_{name}" pos="0 0 0.012"/>',
                  '</body>']
    parts.append('</body>')
    return "\n".join(parts)


def build_xml(kind="mock", timestep=0.001, friction=1.5, crank=False, saddle_drop=None):
    """saddle_drop: how much lower the saddle sits (m along the seat tube); by default
    PEDAL_SADDLE_DROP on the pedal bike and none on the e-bike."""
    if kind not in LAYOUT:
        raise ValueError(f"unknown bike {kind!r}")
    L = LAYOUT[kind]
    w, c, tilt = L["wheelbase"], L["trail"], L["steer_tilt"]
    rr, rf = L["rear_radius"], L["front_radius"]

    # The steer axis meets the ground at x = w + c and tilts back by `tilt`.
    # Put the fork's origin on that axis, level with the front axle.
    fork_x = w + c - rf * np.tan(tilt)
    fork_pos = np.array([fork_x, 0.0, rf - rr])  # relative to the rear axle
    axis = np.array([-np.sin(tilt), 0.0, np.cos(tilt)])
    front_offset = w - fork_x  # front axle, ahead of the fork origin

    if kind == "benchmark":
        p = PARAMS
        bx, bz = p["frame_com"]
        hx, hz = p["fork_com"]
        bxx, byy, bzz, bxz = p["frame_inertia"]
        hxx, hyy, hzz, hxz = p["fork_inertia"]
        rear_mass, front_mass = p["rear_mass"], p["front_mass"]
        ra, rp = p["rear_inertia"]
        fa, fp = p["front_inertia"]
        frame_inertial = f'<inertial pos="{_v(bx, 0, -bz - rr)}" mass="{p["frame_mass"]}" fullinertia="{_v(bxx, byy, bzz, 0, -bxz, 0)}"/>'
        fork_inertial = f'<inertial pos="{_v(hx - fork_x, 0, -hz - rf)}" mass="{p["fork_mass"]}" fullinertia="{_v(hxx, hyy, hzz, 0, -hxz, 0)}"/>'
    else:  # the parts' masses define the frame and fork
        rear_mass, front_mass = MOCK_WHEELS["rear_mass"], MOCK_WHEELS["front_mass"]
        ra, rp = _wheel_inertia(rear_mass, rr)
        fa, fp = _wheel_inertia(front_mass, rf)
        frame_inertial = fork_inertial = ""

    return f"""
<mujoco model="bike_{kind}">
  <option timestep="{timestep}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.55 0.55 0.55"/>
    <quality shadowsize="4096"/>
  </visual>
  <default>
    <geom contype="0" conaffinity="0" mass="0" rgba="{METAL_RGBA}"/>
    <site size="0.012" rgba="1 0.3 0.1 0.9" group="4"/>
    <default class="tire">
      <geom contype="1" conaffinity="1" condim="3" friction="{friction}" {CONTACT} group="3" rgba="{BLACK_RGBA}"/>
    </default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.62 0.75 0.88" rgb2="0.95 0.97 1" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.82 0.84 0.86" rgb2="0.72 0.74 0.77"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true"/>
  </asset>
  <worldbody>
    <light pos="2 2 6" dir="-0.3 -0.3 -1" directional="true" castshadow="true"/>
    <geom name="floor" type="plane" size="0 0 1" material="grid" contype="1" conaffinity="1" condim="3" friction="{friction}" {CONTACT}/>
    <body name="frame" pos="0 0 {rr}">
      <freejoint name="root"/>
      {frame_inertial}
      {_frame_look(L, fork_pos, axis, crank, (PEDAL_SADDLE_DROP if crank else 0.0) if saddle_drop is None else saddle_drop)}
      {_crank_body(L) if crank else ""}
      <body name="rear_wheel">
        <joint name="rear_wheel" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="{rear_mass}" diaginertia="{_v(ra, rp, ra)}"/>
        <geom name="rear_tire" class="tire" type="ellipsoid" size="{_v(rr, TIRE_HALF_WIDTH, rr)}"/>
        {_wheel_look(rr)}
      </body>
      <body name="fork" pos="{_v(fork_pos)}">
        <joint name="steer" type="hinge" axis="{_v(axis)}"/>
        {fork_inertial}
        {_fork_look(L, axis, front_offset)}
        <body name="front_wheel" pos="{_v(front_offset, 0, 0)}">
          <joint name="front_wheel" type="hinge" axis="0 1 0"/>
          <inertial pos="0 0 0" mass="{front_mass}" diaginertia="{_v(fa, fp, fa)}"/>
          <geom name="front_tire" class="tire" type="ellipsoid" size="{_v(rf, TIRE_HALF_WIDTH, rf)}"/>
          {_wheel_look(rf)}
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="drive" joint="rear_wheel" kv="400" forcelimited="true" forcerange="{-MOTOR_TORQUE} {MOTOR_TORQUE}"/>
    <motor name="steer" joint="steer" ctrlrange="-30 30"/>
  </actuator>
</mujoco>
"""


def make(kind="mock", **kw):
    model = mujoco.MjModel.from_xml_string(build_xml(kind, **kw))
    return model, mujoco.MjData(model)


def wheel_radii(model):
    return model.geom("rear_tire").size[0], model.geom("front_tire").size[0]


def lean(model, data):
    """Lean of the frame, positive to the right (the paper's sign)."""
    w, x, y, z = data.qpos[3:7]
    return np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))


def steer(model, data):
    """Steer angle, positive to the right (the paper's sign)."""
    return -data.qpos[model.joint("steer").qposadr[0]]


def lean_rate(model, data):
    return data.qvel[3]  # the free joint's angular velocity is in the body frame


def steer_rate(model, data):
    return -data.qvel[model.joint("steer").dofadr[0]]


def roll_off(model, data, speed, lean_rate=0.0, key=None):
    """Reset to upright, rolling straight at `speed`, with an optional lean rate.

    `key` resets to a keyframe first (e.g. the rider's pose) instead of the model's defaults.
    """
    if key is None:
        mujoco.mj_resetData(model, data)
    else:
        mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
    rr, rf = wheel_radii(model)
    data.qvel[:] = 0
    data.qvel[0] = speed
    # Tip about the line where the tires touch the ground, so they don't skid.
    data.qvel[1] = -lean_rate * rr
    data.qvel[3] = lean_rate
    data.qvel[model.joint("rear_wheel").dofadr[0]] = speed / rr
    data.qvel[model.joint("front_wheel").dofadr[0]] = speed / rf
    data.ctrl[model.actuator("drive").id] = speed / rr
    mujoco.mj_forward(model, data)
