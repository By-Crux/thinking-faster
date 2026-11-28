"""Side-on pictures of the robot on the bike in each setup, at the start of a ride.

    uv run python paper/scripts/render_setups.py      # writes site/assets/img/setup-<mount>.png

Builds each setup with the frozen environment (env.Ride) and renders it, with what holds the robot
marked in orange: the grips (every setup), the pelvis and feet (bolted e-bike), and the clipped-in
pedals (free pedaling). Not part of the frozen code; it only builds and renders.
"""

from pathlib import Path

import mujoco
import numpy as np

from thinking_faster.env import Conditions, Ride

OUT = Path(__file__).resolve().parents[2] / "site/assets/img"
W, H = 1200, 900
ORANGE = np.array([0.95, 0.45, 0.1, 0.9], dtype=np.float32)


def mark(scene, pos, r=0.045):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), np.asarray(pos, float), np.eye(3).ravel(), ORANGE)
    scene.ngeom += 1


def render(mount):
    ride = Ride(Conditions(mount=mount, solid_bike=True, self_collision=True))
    ride.reset(Conditions(mount=mount, solid_bike=True, self_collision=True))
    m, d = ride.model, ride.data
    mujoco.mj_forward(m, d)
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H  # the in-memory model only
    rend = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 90, -4, 2.1  # from the robot's left side, close in
    cam.lookat[:] = d.xpos[m.body("frame").id] + [0.44, 0, 0.47]
    rend.update_scene(d, cam)
    sc = rend.scene
    site = lambda n: d.site_xpos[m.site(n).id]
    body = lambda n: d.xpos[m.body(n).id]
    for side in ("left", "right"):  # every mount holds the hands to the grips
        mark(sc, site(f"{side}_grip"))
    if mount == "bolted":  # and the bolted one fixes the pelvis and the feet as well
        mark(sc, body("pelvis"), 0.06)
        for side in ("left", "right"):
            mark(sc, body(f"{side}_ankle_roll_link"))
    if mount == "free-pedal":  # feet clipped to the turning pedals
        for side in ("left", "right"):
            mark(sc, site(f"pedal_{side}"))
    img = rend.render()
    # Pixel positions of the parts the callouts point at, projected through the free camera.
    fwd = -np.array([np.cos(np.radians(cam.elevation)) * np.cos(np.radians(cam.azimuth)),
                     np.cos(np.radians(cam.elevation)) * np.sin(np.radians(cam.azimuth)),
                     np.sin(np.radians(cam.elevation))])
    eye = cam.lookat - fwd * cam.distance
    right = np.cross([0, 0, 1.0], fwd); right /= np.linalg.norm(right)  # screen right
    up = np.cross(fwd, right)
    t = np.tan(np.radians(m.vis.global_.fovy) / 2)

    def px(p):
        v = np.asarray(p) - eye
        z = v @ fwd
        return [round(W / 2 + (v @ right) / z / (t * W / H) * W / 2, 1), round(H / 2 - (v @ up) / z / t * H / 2, 1)]

    near = lambda name: min((f"left_{name}", f"right_{name}"), key=lambda n: (np.asarray(n_pos[n]) - eye) @ fwd)
    n_pos = {f"{sd}_grip": site(f"{sd}_grip") for sd in ("left", "right")}
    n_pos |= {f"{sd}_foot": body(f"{sd}_ankle_roll_link") for sd in ("left", "right")}
    n_pos |= {f"{sd}_pedal": site(f"pedal_{sd}") for sd in ("left", "right")}
    front = lambda name: max((px(n_pos[f"{sd}_{name}"]) for sd in ("left", "right")), key=lambda q: q[0])  # the forward one
    anchors = {"grip": px(n_pos[near("grip")]), "pelvis": px(body("pelvis")), "saddle": px(site("saddle")),
               "foot": front("foot"), "pedal": front("pedal")}
    if mount == "free-pedal":
        anchors["crank"] = px(body("crank"))
    else:
        anchors["motor"] = px(d.geom_xpos[m.geom("motor").id])
    MARKS[mount] = {"size": [W, H], "anchors": anchors,
                    "callouts": [{"at": anchors[k], "lines": lines, "box": box} for k, lines, box in CALLOUTS[mount]]}
    path = OUT / f"setup-{mount}.png"
    import PIL.Image
    PIL.Image.fromarray(img).save(path)
    print("wrote", path)


MARKS = {}
# Callouts drawn over each picture by the page and the paper figure: (anchor, label lines, label box top-left
# in image pixels). The wording follows rider.py's description of each mount.
CALLOUTS = {
    "bolted": [("grip", ["Hands pinned", "to the grips"], [800, 110]),
               ("pelvis", ["Pelvis fixed", "to the frame"], [40, 250]),
               ("foot", ["Feet welded", "to the pedals"], [800, 430]),
               ("motor", ["Motor and", "battery"], [40, 480])],
    "free": [("grip", ["Hands on the grips:", "let go above ~100 N"], [790, 110]),
             ("saddle", ["Sits on the saddle:", "weight and friction"], [30, 250]),
             ("foot", ["Feet resting on", "the pedals"], [800, 430]),
             ("motor", ["Motor and", "battery"], [40, 480])],
    "free-pedal": [("grip", ["Hands on the grips:", "let go above ~100 N"], [790, 110]),
                   ("saddle", ["Sits on the saddle:", "weight and friction"], [30, 250]),
                   ("pedal", ["Feet clipped in: out", "above 1,000 N of pull"], [790, 430]),
                   ("crank", ["Legs turn the cranks;", "chain and freewheel"], [30, 480])],
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for mount in ("bolted", "free", "free-pedal"):
        render(mount)
    import json
    (OUT.parents[1] / "data/setup-marks.json").write_text(json.dumps(MARKS, indent=1))
    print("wrote setup-marks.json")
