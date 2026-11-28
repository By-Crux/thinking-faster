"""Arm 3: a policy trained with PPO rides.

RideEnv wraps env.Ride for stable-baselines3: the same physics, course and mount as the other
arms, with each training ride's shove, backpack and tire grip drawn from Arm 2's practice range.
The policy sees policy_io.features and acts through policy_io.command, as its exported
controller does in evaluation (arm3_export, then evaluate --setup).

    uv run python -m thinking_faster.arm3 bolted                             # train, TOTAL decisions, on the Mini
    uv run python -m thinking_faster.arm3 bolted --resume                    # carry on from runs/arm3/bolted/latest
    uv run python -m thinking_faster.arm3 free-pedal --pedal-help reference  # the fallback: paid to follow the solved stroke

Saves runs/arm3/<setup>/: config.json (everything that defines the run), part-<k>.monitor.csv
(one row per training ride), ckpt-<n>/ at each of CHECKPOINTS decisions and final/ (model.zip,
vecnormalize.pkl, meta.json with decisions, rides and wall time), and latest/ to resume from.
"""

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np

from thinking_faster import policy_io
from thinking_faster.arm2 import BACKPACK, FRICTION, SETUPS, SHOVE
from thinking_faster.arm2_server import conditions_for
from thinking_faster.env import Ride
from thinking_faster.rider import GATE_HALF_WIDTH

ROOT = Path(__file__).resolve().parents[2]
SHOVE_WINDOW = (0.5, 13.0)  # s into the ride, while it is still riding; inside Arm 2's "any time", the tests shove at 2 to 11 s
# Reward, per 50 ms step
PROGRESS = 1.0  # per m less to go to the next gate (or the finish), by way of its approach point: see to_go
APPROACH = 3.0  # m in front of a gate, on the line it's crossed along
GATE = 10.0  # through a gate
FINISH = 20.0  # through the finish
FALL = -20.0  # the ride ends in a fall
POST = -0.2  # each step touching a gate post
SMOOTH = 0.005  # times the squared change in the action
LET_GO = -2.0  # each hand or foot that comes off the bike (free mounts)
TIME = -0.01  # each step: a nudge to get on with it. Discounted (gamma 0.99) it's worth about -1 at most, far less than a fall
# The ladder's fallback (pedal_help): paid for leg targets on the solved stroke, a little ahead of the crank.
IMITATE = 0.1  # per step, at most; rolling at 3 m/s pays about 0.15
IMITATE_K = 4.0  # down to a third of that half a radian (rms) off
REF_LEAD = 0.5  # rad ahead of the crank, where v1's handed stroke started
PEDAL_HELP = ("none", "reference")


def reference(cycle, crank):
    """The solved stroke's leg angles at a crank angle, between the table's poses."""
    _, table = cycle
    x = (crank % (2 * np.pi)) / (2 * np.pi) * len(table)
    i, f = int(x) % len(table), x - int(x)
    return (1 - f) * table[i] + f * table[(i + 1) % len(table)]


def imitation(leg_targets, ref):
    return float(IMITATE * np.exp(-IMITATE_K * np.mean((np.asarray(leg_targets) - ref) ** 2)))


def to_go(xy, gate, facing):
    """m left to the gate: straight there from the lane between its approach point and its posts,
    otherwise to the approach point first and then the APPROACH m in. A bike beside or past a gate
    is pulled round to the front of it, not to the posts. (The first version measured straight to
    the gate's centre, and its policy learned to circle gate 2 just outside a post.)"""
    rel = np.asarray(xy) - gate
    ahead, left = rel @ facing, rel @ [-facing[1], facing[0]]
    if -APPROACH <= ahead <= 0 and abs(left) < GATE_HALF_WIDTH:
        return float(np.linalg.norm(rel))
    return float(np.linalg.norm(rel + APPROACH * np.asarray(facing))) + APPROACH


def practice_conditions(setup, rng):
    """A training ride: the setup's slalom under a shove, backpack and grip from Arm 2's practice range."""
    return conditions_for(setup, shove_force=float(rng.uniform(-SHOVE, SHOVE)),
                          shove_at=float(rng.uniform(*SHOVE_WINDOW)),
                          backpack=float(rng.uniform(0.0, BACKPACK)), friction=float(rng.uniform(*FRICTION)))


def reward(state, gates_before, progress, action, last_action, let_go=0):
    """One step's reward. gates_before: gates passed before the step; progress: how much to_go fell
    during it. Progress isn't counted on a step that passes a gate (to_go jumps to the next one).
    let_go: hands and feet that came off during the step."""
    o = state["outcome"]
    r = TIME + LET_GO * let_go
    if state["gates_passed"] > gates_before:
        r += GATE * (state["gates_passed"] - gates_before)
    elif not (o["reached"] or o["fallen"]):  # a fall's last step can lurch toward the gate
        r += PROGRESS * progress
    if o["reached"]:
        r += FINISH
    if o["fallen"]:
        r += FALL
    if state["touching"]:
        r += POST
    return r - SMOOTH * float(np.sum((np.asarray(action) - last_action) ** 2))


class RideEnv(gym.Env):
    """One setup's slalom as a Gymnasium env. Each reset draws new practice conditions
    (randomize=False: the plain ride). One Ride per env, reset in place."""

    def __init__(self, setup, seed=None, randomize=True, pedal_help="none"):
        self.setup, self.randomize = setup, randomize
        self.rng = np.random.default_rng(seed)
        self.ride = Ride(conditions_for(setup))
        self.joints = self.ride.joints
        self.pose = np.array([self.ride.pose[n] for n in self.joints])
        self.pedaling = self.ride.pedaling
        if pedal_help not in PEDAL_HELP:
            raise ValueError(f"pedal_help {pedal_help!r}: one of {PEDAL_HELP}")
        if pedal_help != "none" and not self.pedaling:
            raise ValueError(f"pedal_help {pedal_help!r} is only for a pedal setup, not {setup}")
        self.cycle = pedal_cycle(self.joints, self.ride.mount) if pedal_help != "none" else None
        self.scale = policy_io.scales(self.joints, self.pedaling)
        self.tracker = policy_io.Tracker(course(self.ride.conditions))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (policy_io.FEATURES,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (policy_io.ACTIONS,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = practice_conditions(self.setup, self.rng) if self.randomize else conditions_for(self.setup)
        state = self.ride.reset(c)
        self.tracker.reset()
        self._gates, self._to_go = state["gates_passed"], to_go(*self.ride.course_position())
        self._last = np.zeros(policy_io.ACTIONS)
        self._held, self._state = holding(state), state
        return self._features(state), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        state = self.ride.step(policy_io.joint_targets(a, self.pose, self.ride.targets, self.scale),
                               policy_io.throttle(a, self.pedaling))
        left = to_go(*self.ride.course_position())
        held = holding(state)
        let_go = sum(before and not now for before, now in zip(self._held, held))
        r = reward(state, self._gates, self._to_go - left, a, self._last, let_go)
        if self.cycle is not None:
            r += imitation(self.ride.targets[self.cycle[0]], reference(self.cycle, state["crank_angle"] + REF_LEAD))
        self._gates, self._to_go, self._last, self._held, self._state = state["gates_passed"], left, a, held, state
        o = state["outcome"]
        info = {"gates": state["gates_passed"], "reached": o["reached"], "fallen": o["fallen"]}
        return self._features(state), float(r), bool(o["fallen"] or o["reached"]), bool(o["timed_out"]), info

    def _features(self, state):
        return policy_io.features(state, self.joints, self.pose, self.tracker.update(state))


def pedal_cycle(joints, mount):
    """The solved pedal stroke for this mount, pedal_help's reference: (the leg joints' indices in `joints`, their angles round the circle)."""
    from thinking_faster import rider
    _, poses = rider.pedal_cycle(mount=mount)
    legs = list(poses[0])
    return np.array([joints.index(j) for j in legs]), np.array([[p[j] for j in legs] for p in poses])


def holding(state):
    """Hands on the grips and feet on (or clipped to) the pedals; a bolted rider's always are."""
    feet = state.get("feet_clipped", state.get("feet_on_pedals", {}))
    return [*state.get("grips", {}).values(), *feet.values()]


def course(conditions):
    """The gates and the finish, in order: what policy_io.Tracker knows of the course."""
    return [*conditions.gates, conditions.waypoint]


# Training. One decision is one 50 ms step of one env.
TOTAL = 100_000_000
CHECKPOINTS = (300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000)
LATEST_EVERY = 2_000_000  # decisions between saves of latest/
N_ENVS = 8  # the Mini: 8 processes measured fastest per core
N_STEPS = 1024  # per env per update
BATCH = 4096
PPO_ARGS = dict(n_epochs=5, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                max_grad_norm=0.5)
NET = [256, 256]
# Starting exploration, by setup: about 0.17 rad of joint noise bolted, where nothing comes off;
# about 0.04 rad (2 degrees) on the free mounts, where the 10-degree start shook the hands off the
# bar on every ride, so the first free runs never rode holding it (runs/arm3/free-nohands).
LOG_STD_INIT = {"bolted": -1.5, "pedal": -1.5, "free": -3.0, "free-pedal": -3.0}
CLIP_OBS = 10.0
TORCH_THREADS = 4  # the envs have the other cores
FIXED = ("setup", "seed", "n_steps", "batch_size", "ppo", "net", "log_std_init", "clip_obs", "reward", "practice",
         "action_scale", "leg_scale", "features", "code_sha", "pedal_help")  # config that resume must find unchanged


def label(decisions):
    return f"{decisions / 1e6:g}M"


def code_sha():
    """Which reward and features a run trained with: the Mini's copy has no git."""
    h = hashlib.sha256()
    for f in ("arm3.py", "policy_io.py", "env.py", "rider.py", "bike.py", "arm3_controller.py"):
        h.update((Path(__file__).parent / f).read_bytes())
    return h.hexdigest()[:12]


def config(setup, total, n_envs, n_steps, batch_size, seed=0, pedal_help="none"):
    return {"setup": setup, "total": total, "n_envs": n_envs, "n_steps": n_steps, "batch_size": batch_size,
            "seed": seed, "pedal_help": pedal_help,
            "ppo": PPO_ARGS, "net": NET, "log_std_init": LOG_STD_INIT[setup], "clip_obs": CLIP_OBS,
            "reward": {"PROGRESS": PROGRESS, "APPROACH": APPROACH, "GATE": GATE, "FINISH": FINISH, "FALL": FALL,
                       "POST": POST, "SMOOTH": SMOOTH, "TIME": TIME, "LET_GO": LET_GO,
                       "imitate": IMITATE, "imitate_k": IMITATE_K, "ref_lead": REF_LEAD},
            "practice": {"shove": SHOVE, "shove_window": SHOVE_WINDOW, "backpack": BACKPACK, "friction": FRICTION},
            "action_scale": policy_io.ACTION_SCALE, "follow": policy_io.FOLLOW, "leg_scale": policy_io.PEDAL_LEG_SCALE, "features": policy_io.FEATURES, "code_sha": code_sha(),
            "versions": {p: importlib.metadata.version(p)
                         for p in ("mujoco", "stable-baselines3", "torch", "numpy", "gymnasium")},
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def _saver(out, checkpoints, rides, wall_s):
    from stable_baselines3.common.callbacks import BaseCallback

    class Saver(BaseCallback):
        """Counts training rides; saves ckpt-<n>/ at each checkpoint and latest/ every LATEST_EVERY."""

        def __init__(self):
            super().__init__()
            self.rides, self.wall_s, self.t0 = rides, wall_s, time.time()

        def _on_training_start(self):
            done = self.model.num_timesteps
            self.todo = sorted(c for c in checkpoints if c > done)
            self.next_latest = done + LATEST_EVERY

        def _on_step(self):
            self.rides += int(np.sum(self.locals["dones"]))
            while self.todo and self.num_timesteps >= self.todo[0]:
                self.save(Path(out) / f"ckpt-{label(self.todo.pop(0))}")
            if self.num_timesteps >= self.next_latest:
                self.save(Path(out) / "latest")
                self.next_latest += LATEST_EVERY
            return True

        def save(self, folder):
            folder = Path(folder)
            tmp, old = folder.with_name(f".{folder.name}.tmp"), folder.with_name(f".{folder.name}.old")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            self.model.save(tmp / "model.zip")
            self.model.get_vec_normalize_env().save(str(tmp / "vecnormalize.pkl"))
            meta = {"decisions": int(self.model.num_timesteps), "rides": self.rides,
                    "wall_s": round(self.wall_s + time.time() - self.t0, 1), "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
            (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
            shutil.rmtree(old, ignore_errors=True)
            if folder.exists():
                folder.rename(old)
            tmp.rename(folder)
            shutil.rmtree(old, ignore_errors=True)

    return Saver()


def train(setup, out, total=TOTAL, n_envs=N_ENVS, checkpoints=CHECKPOINTS, resume=False, n_steps=N_STEPS,
          batch_size=BATCH, subproc=True, seed=0, pedal_help="none"):
    """Train (or, with resume, carry on training) one setup's policy into `out`. Returns the model."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(TORCH_THREADS)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest"
    if resume and not (latest / "meta.json").exists() and (out / ".latest.old" / "meta.json").exists():
        (out / ".latest.old").rename(latest)  # a save died between its two renames
    if resume and not (latest / "model.zip").exists():
        raise FileNotFoundError(f"nothing to resume in {latest}")
    if not resume and (out / "config.json").exists():
        raise FileExistsError(f"{out} already has a run: --resume it, or move it aside")
    if resume:
        saved = json.loads((out / "config.json").read_text())
        now = json.loads(json.dumps(config(setup, total, n_envs, n_steps, batch_size, seed, pedal_help)))
        changed = [k for k in FIXED if saved.get(k) != now[k]]
        if changed:
            raise ValueError(f"{out} was trained with different {', '.join(changed)}: that's a new run (--out)")
    part = len(list(out.glob("part-*.monitor.csv"))) + 1
    envs = [partial(RideEnv, setup, pedal_help=pedal_help) for _ in range(n_envs)]
    venv = VecMonitor(SubprocVecEnv(envs) if subproc else DummyVecEnv(envs), str(out / f"part-{part}"),
                      info_keywords=("gates", "reached", "fallen"))
    if resume:
        venv = VecNormalize.load(str(latest / "vecnormalize.pkl"), venv)
        model = PPO.load(latest / "model.zip", env=venv, device="cpu")
        meta = json.loads((latest / "meta.json").read_text())
    else:
        venv = VecNormalize(venv, gamma=PPO_ARGS["gamma"], clip_obs=CLIP_OBS)
        model = PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=batch_size, **PPO_ARGS, device="cpu", seed=seed,
                    verbose=1, policy_kwargs=dict(net_arch=dict(pi=NET, vf=NET), activation_fn=torch.nn.Tanh,
                                                  log_std_init=LOG_STD_INIT[setup]))
        meta = {"rides": 0, "wall_s": 0.0}
        (out / "config.json").write_text(json.dumps(config(setup, total, n_envs, n_steps, batch_size, seed, pedal_help),
                                                    indent=1))
    model.set_random_seed(100_000 * seed + 1000 * part)  # seed 0 keeps v1's numbers; envs get this + k at their next reset
    saver = _saver(out, checkpoints, meta["rides"], meta["wall_s"])
    saver.init_callback(model)  # so save() works even when there's nothing left to learn
    (out / f"part-{part}.start.json").write_text(json.dumps({"decisions": int(model.num_timesteps), "rides": meta["rides"]}))
    try:
        if total > model.num_timesteps:
            model.learn(total - model.num_timesteps, callback=saver, reset_num_timesteps=False)
        saver.save(out / "final")
        saver.save(latest)
    finally:
        venv.close()
    return model


def main():
    ap = argparse.ArgumentParser(description="Train Arm 3's policy for one slalom setup.")
    ap.add_argument("setup", choices=list(SETUPS))
    ap.add_argument("--total", type=float, default=TOTAL, help="decisions (50 ms steps) in all")
    ap.add_argument("--envs", type=int, default=N_ENVS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", help="default runs/arm3/<setup>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=N_STEPS, help="decisions per ride per update")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--pedal-help", choices=PEDAL_HELP, default="none")
    args = ap.parse_args()
    train(args.setup, args.out or ROOT / "runs" / "arm3" / args.setup, int(args.total), args.envs, resume=args.resume,
          n_steps=args.steps, batch_size=args.batch, seed=args.seed, pedal_help=args.pedal_help)


if __name__ == "__main__":
    main()
