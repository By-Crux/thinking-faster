# Thinking Faster: code

The code and prompts behind the study, exactly as frozen at the tag `confirm-freeze-2` (commit `93c8a857`, 23 November 2026) of the study's working repository, plus one launcher written after the freeze. Every scored ride records the ride-code fingerprint `420728fb41a5`, and every training run the training-code fingerprint `d8ff1c9b93c2`.

Project page: https://by-crux.github.io/thinking-faster/ · Paper source: [`../paper`](../paper)

## What is here

- `src/thinking_faster/`
  - `env.py`: one ride. The G1 on the bike, the course, shoves, backpacks, tyre grip, falls.
  - `bike.py`, `rider.py`, `whipple.py`: the bicycle model and the three ways the robot sits on it.
  - `ride_server.py`: the `observe` and `step` tools and the three clocks (frozen, three seconds per step, real time).
  - `arm1.py`: direct control, the model deciding every step.
  - `arm2.py`, `arm2_server.py`, `controller_host.py`: code as policy. The session's sandbox, practice rides, and running a submitted `control(state)` in real time.
  - `arm3.py`, `policy_io.py`, `arm3_controller.py`, `arm3_export.py`: PPO training and the exported policy.
  - `evaluate.py`: the 28 held-out test rides.
  - `video.py`, `arm2_videos.py`: re-simulating rides from their logs for video.
- `prompts/`: the prompt for each arm.
- `scripts/confirm`: one command per cell of the study.
- `tests/`, `checks/`, `bench/`: tests, standalone checks, and the speed benchmark.
- `side/arm2_astra.py`: the launcher for the gpt-6.2-astra code-as-policy side check. It was written after the freeze and is not part of the frozen code. Its test is `tests/test_arm2_astra.py`.

## Running it

Python 3.12 with [uv](https://docs.astral.sh/uv/): `uv sync`, then `uv run pytest -q`.

The robot model is the Unitree G1 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), used at commit `cda5236`. Clone it into `third_party/mujoco_menagerie`.

The study ran on two Macs. A Mac mini ran the rides and the sessions, and the scripts in `scripts/` reach it as the ssh host `mini`. The model's code-as-policy sessions ran as a separate, sandboxed macOS user, `agent`. The scored PPO training ran on a Google Cloud n2-standard-64. Paths in `arm1.py` and `arm2.py` reflect that setup.

## Not included

`src/thinking_faster/codex/models.json`, the model catalog the gpt-6.2-astra side checks passed to the Codex CLI. It is the catalog bundled with the Codex CLI, as printed by `codex debug models`, with one change to the `gpt-6.2-astra` entry, described in `arm1.py`. It contains the app's own instructions, so it is not redistributed here. Each Astra ride records the file's SHA-256 (`models_json_sha256`), so a regenerated copy can be checked against it.
