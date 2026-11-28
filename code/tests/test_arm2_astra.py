import base64
import importlib.util
import json
from pathlib import Path

import pytest

from thinking_faster import arm1

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("arm2_astra", ROOT / "side" / "arm2_astra.py")
astra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(astra)

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")


@pytest.fixture
def files(tmp_path):
    for name in ("workspace", "shared", "elsewhere"):
        (tmp_path / name).mkdir()
    (tmp_path / "workspace" / "controller.py").write_text("def control(state):\n    return {}\n")
    (tmp_path / "shared" / "attempts" / "attempt-01").mkdir(parents=True)
    (tmp_path / "shared" / "attempts" / "attempt-01" / "summary.json").write_text('{"gates_passed": 2}\n')
    (tmp_path / "elsewhere" / "secret.txt").write_text("another session's controller\n")
    return astra.Files(tmp_path / "workspace", tmp_path / "shared", log=tmp_path / "files.jsonl", local=True)


def test_the_launcher_is_outside_the_frozen_code():
    """A file under src/thinking_faster/ or prompts/ would change Arm 1's fingerprint."""
    assert arm1.code_hash() == "420728fb41a5"


def test_read_numbers_lines_and_takes_relative_paths(files):
    assert files.run("read", file_path="controller.py") == {"text": "     1\tdef control(state):\n     2\t    return {}"}
    tail = files.run("read", file_path=str(files.box.workspace / "controller.py"), offset=2, limit=1)
    assert tail == {"text": "     2\t    return {}"}
    first = files.run("read", file_path="controller.py", limit=1)["text"]
    assert first.endswith("(2 lines in all; give offset and limit to read more)")


def test_read_reaches_the_attempts_folder_and_nothing_else(files, tmp_path):
    log = files.run("read", file_path=str(tmp_path / "shared" / "attempts" / "attempt-01" / "summary.json"))
    assert '"gates_passed": 2' in log["text"]
    for path in (str(tmp_path / "elsewhere" / "secret.txt"), "../elsewhere/secret.txt", "/etc/passwd"):
        assert "PermissionError" in files.run("read", file_path=path)["error"]


def test_a_link_out_of_the_folder_is_not_followed(files, tmp_path):
    (tmp_path / "workspace" / "link.txt").symlink_to(tmp_path / "elsewhere" / "secret.txt")
    assert "PermissionError" in files.run("read", file_path="link.txt")["error"]
    assert "PermissionError" in files.run("write", file_path="link.txt", content="x")["error"]
    assert (tmp_path / "elsewhere" / "secret.txt").read_text() == "another session's controller\n"


def test_write_and_edit_work_in_the_folder_only(files, tmp_path):
    assert "Wrote 3 characters" in files.run("write", file_path="notes/a.txt", content="one")["text"]
    assert (tmp_path / "workspace" / "notes" / "a.txt").read_text() == "one"
    assert "Replaced 1" in files.run("edit", file_path="controller.py", old_string="{}", new_string="{'throttle': 2.0}")["text"]
    assert "'throttle': 2.0" in (tmp_path / "workspace" / "controller.py").read_text()
    assert "not in the file" in files.run("edit", file_path="controller.py", old_string="nope", new_string="x")["error"]
    files.run("write", file_path="twice.txt", content="a a")
    assert "2 times" in files.run("edit", file_path="twice.txt", old_string="a", new_string="b")["error"]
    assert "Replaced 2" in files.run("edit", file_path="twice.txt", old_string="a", new_string="b", replace_all=True)["text"]
    for path in (str(tmp_path / "shared" / "attempts" / "x.txt"), str(tmp_path / "elsewhere" / "x.txt"), "../x.txt"):
        assert "PermissionError" in files.run("write", file_path=path, content="x")["error"]
        assert not Path(path).exists() and not (tmp_path / "x.txt").exists()
    assert "PermissionError" in files.run("edit", file_path=str(tmp_path / "shared" / "attempts" / "attempt-01" / "summary.json"),
                                          old_string="2", new_string="7")["error"]


def test_glob_and_grep_stay_in_the_two_folders(files, tmp_path):
    assert files.run("glob", pattern="*.py")["text"] == str((tmp_path / "workspace" / "controller.py").resolve())
    found = files.run("glob", pattern="**/*.json", path=str(tmp_path / "shared"))["text"]
    assert found.endswith("attempt-01/summary.json")
    assert files.run("glob", pattern="*.nothing")["text"] == "(no files match)"
    assert "PermissionError" in files.run("glob", pattern="*", path=str(tmp_path / "elsewhere"))["error"]
    assert "secret" not in files.run("glob", pattern="../elsewhere/*")["text"]
    hit = files.run("grep", pattern=r"def \w+")["text"]
    assert hit.endswith("controller.py:1: def control(state):")
    assert files.run("grep", pattern="gates", path=str(tmp_path / "shared"), glob="*.json")["text"].endswith('{"gates_passed": 2}')
    assert files.run("grep", pattern="zzz")["text"] == "(no matches)"
    assert "PermissionError" in files.run("grep", pattern="controller", path=str(tmp_path / "elsewhere"))["error"]


def test_read_shows_an_image(files, tmp_path):
    (tmp_path / "workspace" / "plot.png").write_bytes(PNG)
    shown = files.run("read", file_path="plot.png")
    assert shown["format"] == "png" and base64.b64decode(shown["image"]) == PNG


def test_every_call_is_logged(files, tmp_path):
    files.run("read", file_path="controller.py")
    files.run("write", file_path="big.txt", content="x" * 5000)
    files.run("read", file_path="/etc/passwd")
    rows = [json.loads(line) for line in (tmp_path / "files.jsonl").read_text().splitlines()]
    assert [r["op"] for r in rows] == ["read", "write", "read"] and [r["result"] for r in rows] == ["text", "text", "error"]
    assert rows[1]["args"]["content"] == "<5000 characters>"


def test_the_server_offers_the_five_tools_under_claudes_names(files):
    import asyncio
    tools = asyncio.run(astra.build(files).list_tools())
    assert sorted(t.name for t in tools) == sorted(astra.FILE_TOOLS)


def test_codex_gets_the_nine_tools_and_no_others():
    argv = astra.codex_argv(8790, 8791, "the prompt", arm1.ASTRA, "max", "/c/models.json", "/c/instructions.md")
    assert argv[:2] == [astra.CODEX, "exec"] and argv[-1] == "the prompt"
    flags = [argv[i + 1] for i, a in enumerate(argv) if a == "-c"]
    for feature in arm1.CODEX_OFF:
        assert f"features.{feature}=false" in flags
    assert 'mcp_servers.ride.url="http://127.0.0.1:8790/mcp"' in flags
    assert 'mcp_servers.files.url="http://127.0.0.1:8791/mcp"' in flags
    assert 'mcp_servers.ride.enabled_tools=["run_attempt", "read_attempt", "run_python", "submit"]' in flags
    assert 'mcp_servers.files.enabled_tools=["Read", "Write", "Edit", "Glob", "Grep"]' in flags
    assert "mcp_servers.ride.tool_timeout_sec=900" in flags and 'web_search="disabled"' in flags
    assert "model_reasoning_effort=max" in flags and argv[argv.index("-m") + 1] == "gpt-6.2-astra"
    ours = arm1.codex_command(8790, "the prompt")  # Arm 1's flags, but for the tools and the file paths
    theirs = {f for f in (ours[i + 1] for i, a in enumerate(ours) if a == "-c") if not f.startswith(("mcp_servers.", "model_"))}
    assert theirs <= set(flags)
