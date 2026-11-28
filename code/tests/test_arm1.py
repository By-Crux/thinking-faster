from pathlib import Path

import pytest

from thinking_faster import arm1

COURSES = ("course", "free-course", "pedal-course", "free-pedal-course")


def conditions(task):
    return dict(arm1.TASKS[task][1])


@pytest.mark.parametrize("task", COURSES)
def test_a_real_time_slalom_prompt_says_the_bike_wont_wait(task):
    frozen = arm1.prompt_for(task, conditions(task))
    live = arm1.prompt_for(task, conditions(task), realtime=True)
    assert arm1.FROZEN_TIME in frozen and arm1.STEP_FROZEN in frozen
    assert arm1.REALTIME_TIME in live and arm1.STEP_CLOCK in live
    assert arm1.FROZEN_TIME not in live and "advances the simulation 50 ms" not in live
    assert live.replace(arm1.REALTIME_TIME, arm1.FROZEN_TIME).replace(arm1.STEP_CLOCK, arm1.STEP_FROZEN) == frozen


def test_the_command_carries_the_model_and_effort_it_is_given():
    cmd = arm1.claude_command(8770, True, prompt="p", model="claude-opus-5-5", effort="low")
    assert cmd[cmd.index("--model") + 1] == "claude-opus-5-5" and cmd[cmd.index("--effort") + 1] == "low"
    default = arm1.claude_command(8770, True, prompt="p")
    assert default[default.index("--model") + 1] == arm1.MODEL and default[default.index("--effort") + 1] == arm1.EFFORT


def test_a_group_names_the_run_folder():
    assert arm1.run_folder("course", "bolted-frozen-1", group="confirm-arm1") == arm1.ROOT / "runs" / "confirm-arm1" / "bolted-frozen-1"
    assert arm1.run_folder("course", "x") == arm1.ROOT / "runs" / "arm1.1" / "x"
    assert arm1.run_folder("course", "x", deadline=3.0) == arm1.ROOT / "runs" / "arm1-deadline" / "x"
    assert arm1.run_folder("course", "x", check=True) == arm1.ROOT / "runs" / "checks" / "x"


def test_the_codex_command_gives_astra_the_ride_and_nothing_else():
    cmd = arm1.codex_command(8770, "p", effort="max")
    assert cmd[0] == arm1.CODEX and cmd[1] == "exec" and cmd[-1] == "p"
    assert cmd[cmd.index("-m") + 1] == arm1.ASTRA
    joined = " ".join(cmd)
    assert "http://127.0.0.1:8770/mcp" in joined and "model_reasoning_effort=max" in joined
    for feature in arm1.CODEX_OFF:
        assert f"features.{feature}=false" in joined
    assert "priority" not in joined and "priority" in " ".join(arm1.codex_command(8770, "p", effort="low", fast=True))


def test_the_default_codex_command_is_max_effort_astra_with_the_repo_catalog_and_instructions():
    cmd = arm1.codex_command(8770, "p")
    assert "model_reasoning_effort=max" in cmd and cmd[cmd.index("-m") + 1] == arm1.ASTRA
    catalog = next(c for c in cmd if c.startswith("model_catalog_json=")).split("=", 1)[1].strip('"')
    instructions = next(c for c in cmd if c.startswith("model_instructions_file=")).split("=", 1)[1].strip('"')
    assert Path(catalog).is_absolute() and Path(catalog).exists() and Path(catalog).parent == arm1.CODEX_DIR
    assert Path(instructions).is_absolute() and Path(instructions).exists() and Path(instructions).parent == arm1.CODEX_DIR
    assert Path(instructions).read_text() == "You are a helpful assistant.\n"
    for key in ('mcp_servers.ride.default_tools_approval_mode="approve"', "skills.include_instructions=false",
                'web_search="disabled"', 'mcp_servers.ride.enabled_tools=["observe","step"]'):
        assert key in cmd


@pytest.mark.parametrize("task", ("course", "free-course", "pedal-course", "free-pedal-course"))
def test_the_confirmatory_courses_run_on_the_solid_bike_with_a_solid_robot(task):
    assert conditions(task)["solid_bike"] is True and conditions(task)["self_collision"] is True
    assert "The robot's own body is solid too" in arm1.prompt_for(task, conditions(task))
