"""Arm 2 side check: gpt-6.2-astra writes and practices the controller, through the Codex CLI.

Not part of the frozen code: it lives outside src/thinking_faster/ and prompts/, so
arm1.code_hash() does not see it, and it changes no frozen file. It runs the frozen
arm2.main() with a few names replaced for this process only (as the Fable side sessions
replaced arm2.MODEL), so the Arm 2 server, the sandbox, the practice range, the limits and
the prompt are the ones Claude's sessions had.

    uv run python side/arm2_astra.py --session solid-bolted-astra --setup bolted
    uv run python side/arm2_astra.py --session check-astra-1 --setup bolted --check

What differs from a Claude session, all of it recorded in the run folder's codex.json:

- The model runs in the Codex CLI as the `agent` user on the Mini, with every Codex tool
  off (no shell, no apply_patch, no web), as in Arm 1's Astra rides, but for four inert
  harness tools no flag removes (arm1.CODEX_LEFTOVER_TOOLS).
- Claude had Claude Code's own Read, Write, Edit, Glob and Grep, limited to its folder and
  its attempts folder. Codex's own file access is its shell, which could read the other
  sessions' controllers. So Astra gets five tools of the same names from a second MCP server
  (this file, `files`). Each call runs as agent inside the session's own sandbox profile
  (arm2.sandbox_profile), the one its controller runs in, after a path check: reads in the
  two folders, writes in its own folder only.
- Codex gives the model no working-folder context, so one line naming the folder is added
  to the end of the prompt.
"""

import argparse
import hashlib
import json
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from thinking_faster import arm1, arm2

CODEX = "/opt/homebrew/bin/codex"  # npm's @openai/codex, pinned to the version Arm 1's Astra rides used
CODEX_VERSION = "codex-cli 0.171.0-alpha.13"
CODEX_SHARED = arm2.SHARED / "codex"  # the catalog and the instructions, where agent can read them
TOOL_TIMEOUT = 900  # s; Codex's default of 60 is shorter than a ride, and run_python may take 600
RIDE_TOOLS = ("run_attempt", "read_attempt", "run_python", "submit")
FILE_TOOLS = ("Read", "Write", "Edit", "Glob", "Grep")
FOLDER_LINE = "\n\nYour working folder is `{workspace}`. Paths you give the file tools can be relative to it.\n"
CHECK_EXTRA = (" Before the last line, add one line saying what the two frames from read_attempt show, or that you "
               "received no images.")
OP_TIMEOUT = 60  # s for one file operation
READ_LINES, LINE_CHARS, MAX_HITS, IMAGE_BYTES = 2000, 2000, 200, 5_000_000

# Runs as agent, in the session's sandbox, with ARGS set on the line before it. Prints one JSON object.
FILE_OP = r'''
import base64, glob as _glob, json, os, re

W, S = os.path.realpath(ARGS["workspace"]), os.path.realpath(ARGS["shared"])


def inside(path, roots):
    real = os.path.realpath(path)
    return any(real == r or real.startswith(r + os.sep) for r in roots)


def full(path):
    return path if os.path.isabs(path) else os.path.join(W, path)


def readable(path):
    if not inside(path, (W, S)):
        raise PermissionError(f"{path} is outside your folder and your attempts folder")
    return path


def writable(path):
    if not inside(path, (W,)):
        raise PermissionError(f"{path} is outside your folder")
    return path


def read(file_path, offset=1, limit=None):
    path = readable(full(file_path))
    if os.path.isdir(path):
        raise IsADirectoryError(f"{file_path} is a folder; use Glob to list it")
    kind = os.path.splitext(path)[1].lower().lstrip(".")
    if kind in ("png", "jpg", "jpeg", "gif", "webp"):
        if os.path.getsize(path) > ARGS["image_bytes"]:
            raise ValueError(f"{file_path} is too large an image to show")
        return {"image": base64.b64encode(open(path, "rb").read()).decode(), "format": "jpeg" if kind == "jpg" else kind}
    lines = open(path, errors="replace").read().splitlines()
    first = max(1, int(offset))
    shown = lines[first - 1:first - 1 + int(limit or ARGS["read_lines"])]
    width = ARGS["line_chars"]
    text = "\n".join(f"{n:6d}\t{l if len(l) <= width else l[:width] + ' ... (line cut)'}"
                     for n, l in enumerate(shown, first))
    if not lines:
        text = "(the file is empty)"
    elif first - 1 + len(shown) < len(lines):
        text += f"\n... ({len(lines)} lines in all; give offset and limit to read more)"
    return {"text": text}


def write(file_path, content):
    path = writable(full(file_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)
    return {"text": f"Wrote {len(content)} characters to {path}"}


def edit(file_path, old_string, new_string, replace_all=False):
    path = writable(full(file_path))
    text = open(path).read()
    count = text.count(old_string)
    if not old_string or count == 0:
        raise ValueError("old_string is not in the file")
    if count > 1 and not replace_all:
        raise ValueError(f"old_string is in the file {count} times; make it unique or set replace_all")
    with open(path, "w") as f:
        f.write(text.replace(old_string, new_string))
    return {"text": f"Replaced {count if replace_all else 1} in {path}"}


def glob(pattern, path=None):
    root = readable(full(path or W))
    hits = [h for h in _glob.glob(os.path.join(root, pattern), recursive=True) if inside(h, (W, S))]
    hits.sort(key=os.path.getmtime, reverse=True)
    more = len(hits) - ARGS["max_hits"]
    return {"text": "\n".join(hits[:ARGS["max_hits"]]) + (f"\n... ({more} more)" if more > 0 else "") or "(no files match)"}


def grep(pattern, path=None, glob=None):
    root = readable(full(path or W))
    rx = re.compile(pattern)
    if os.path.isfile(root):
        files = [root]
    else:
        files = sorted(f for f in _glob.glob(os.path.join(root, "**", glob or "*"), recursive=True)
                       if os.path.isfile(f) and inside(f, (W, S)))
    out, cut = [], False
    for f in files:
        try:
            for n, line in enumerate(open(f, errors="strict"), 1):
                if rx.search(line):
                    if len(out) >= ARGS["max_hits"]:
                        cut = True
                        break
                    out.append(f"{f}:{n}: {line.rstrip()[:ARGS['line_chars']]}")
        except (UnicodeDecodeError, OSError):
            continue  # not text
        if cut:
            break
    return {"text": "\n".join(out) + (f"\n... (more than {ARGS['max_hits']} matches; narrow the search)" if cut else "")
            or "(no matches)"}


try:
    result = {"read": read, "write": write, "edit": edit, "glob": glob, "grep": grep}[ARGS["op"]](**ARGS["args"])
except Exception as e:
    result = {"error": f"{type(e).__name__}: {e}"}
print(json.dumps(result))
'''


class Files:
    """The five file tools for one session, each call run as agent in the session's sandbox."""

    def __init__(self, workspace, shared, log=None, local=False):
        from thinking_faster.arm2_server import Sandbox
        self.box = Sandbox(workspace, shared, local)
        self.log = Path(log) if log else None
        self.lock = threading.Lock()

    def run(self, op, **args):
        """The operation's result: {"text": ...}, {"image": base64, "format": ...} or {"error": ...}."""
        settings = {"op": op, "args": args, "workspace": str(self.box.workspace), "shared": str(self.box.shared),
                    "read_lines": READ_LINES, "line_chars": LINE_CHARS, "max_hits": MAX_HITS, "image_bytes": IMAGE_BYTES}
        code = f"import json\nARGS = json.loads({json.dumps(settings)!r})\n" + FILE_OP
        with self.lock:
            try:
                done = subprocess.run(self.box.argv("-"), input=code.encode(), capture_output=True, timeout=OP_TIMEOUT,
                                      cwd=self.box.workspace if self.box.local else None)
                result = json.loads(done.stdout.decode().strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                self.box.stop_strays()
                result = {"error": f"the file operation took more than {OP_TIMEOUT} s"}
            except (ValueError, IndexError):
                result = {"error": "the file operation failed: " + done.stderr.decode(errors="replace")[-500:]}
            if self.log:
                brief = {k: (v if len(str(v)) <= 200 else f"<{len(str(v))} characters>") for k, v in args.items()}
                kind = "error" if "error" in result else "image" if "image" in result else "text"
                with open(self.log, "a") as f:
                    f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "op": op, "args": brief, "result": kind,
                                        "size": len(result.get(kind) or ""),
                                        **({"error": result["error"]} if kind == "error" else {})}) + "\n")
        return result


def build(files):
    """The `files` MCP server: Read, Write, Edit, Glob and Grep, named as Claude Code names them."""
    import base64

    from mcp.server.mcpserver import Image, MCPServer
    server = MCPServer("files", instructions="Files in your working folder (read and write) and your attempts folder (read only).")

    def text(result):
        return result.get("text") if "error" not in result else result["error"]

    @server.tool(structured_output=False)
    def Read(file_path: str, offset: int = 1, limit: int | None = None) -> list:
        """Read a file in your folder or your attempts folder. Text comes back with line numbers (offset: the
        first line, from 1; limit: how many lines, 2000 by default). Images (png, jpg, gif, webp) are shown."""
        result = files.run("read", file_path=file_path, offset=offset, limit=limit)
        if "image" in result:
            return [Image(data=base64.b64decode(result["image"]), format=result["format"])]
        return [text(result)]

    @server.tool(structured_output=False)
    def Write(file_path: str, content: str) -> str:
        """Write a file in your folder, replacing it if it exists."""
        return text(files.run("write", file_path=file_path, content=content))

    @server.tool(structured_output=False)
    def Edit(file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        """Replace old_string with new_string in a file in your folder. old_string must be in the file exactly
        once, unless replace_all is true."""
        return text(files.run("edit", file_path=file_path, old_string=old_string, new_string=new_string,
                              replace_all=replace_all))

    @server.tool(structured_output=False)
    def Glob(pattern: str, path: str | None = None) -> str:
        """List files matching a glob pattern (** crosses folders) under path (default: your folder), newest first."""
        return text(files.run("glob", pattern=pattern, path=path))

    @server.tool(structured_output=False)
    def Grep(pattern: str, path: str | None = None, glob: str | None = None) -> str:
        """Search files for a regular expression, under path (a file or folder; default: your folder), in files
        whose names match glob if given. Returns path:line: text."""
        return text(files.run("grep", pattern=pattern, path=path, glob=glob))

    return server


def serve_files(session, port):
    p = arm2.session_paths(session)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"files server on http://127.0.0.1:{port}/mcp for {p['workspace']}", flush=True)
    build(Files(p["workspace"], p["shared"], log=p["out"] / "files.jsonl")).run(
        "streamable-http", host="127.0.0.1", port=port, session_idle_timeout=None)


def codex_argv(port, files_port, prompt, model, effort, catalog, instructions):
    """Codex with the ride's four tools and the five file tools, and nothing else of its own (but the
    four inert harness tools). The flags are arm1.codex_command's; see docs/plans/2026-11-22-codex-probe.md."""
    c = ["-c", f"model_reasoning_effort={effort}", "-c", f'model_catalog_json="{catalog}"',
         "-c", "skills.include_instructions=false"]
    for feature in arm1.CODEX_OFF:
        c += ["-c", f"features.{feature}=false"]
    c += ["-c", 'web_search="disabled"',
          "-c", "include_permissions_instructions=false", "-c", "include_environment_context=false",
          "-c", "include_collaboration_mode_instructions=false", "-c", "include_apps_instructions=false",
          "-c", f'model_instructions_file="{instructions}"']
    for name, p, tools in (("ride", port, RIDE_TOOLS), ("files", files_port, FILE_TOOLS)):
        c += ["-c", f'mcp_servers.{name}.url="http://127.0.0.1:{p}/mcp"',
              "-c", f"mcp_servers.{name}.enabled_tools={json.dumps(list(tools))}",
              "-c", f'mcp_servers.{name}.default_tools_approval_mode="approve"',
              "-c", f"mcp_servers.{name}.tool_timeout_sec={TOOL_TIMEOUT}"]
    return [CODEX, "exec", "--json", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
            "-s", "read-only", "-C", "/tmp", "-m", model, *c, prompt]


def as_agent_codex(argv):
    """Over ssh as agent, from /tmp, with stdin closed (Codex waits on an open one) and Homebrew's node on PATH."""
    return arm2.as_agent(f"cd /tmp && PATH={arm1.HOMEBREW}:/usr/bin:/bin exec {shlex.join(argv)} < /dev/null")


def share_codex_files():
    """Copies of the catalog and the instructions where agent can read them (the project is admin's)."""
    CODEX_SHARED.mkdir(exist_ok=True)
    CODEX_SHARED.chmod(0o755)
    for f in (arm1.CODEX_MODELS, arm1.CODEX_INSTRUCTIONS):
        shutil.copy(f, CODEX_SHARED / f.name)
        (CODEX_SHARED / f.name).chmod(0o644)
    return CODEX_SHARED / arm1.CODEX_MODELS.name, CODEX_SHARED / arm1.CODEX_INSTRUCTIONS.name


def port_free(port):
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "files":
        ap = argparse.ArgumentParser()
        ap.add_argument("mode")
        ap.add_argument("--session", required=True)
        ap.add_argument("--port", type=int, required=True)
        a = ap.parse_args()
        return serve_files(a.session, a.port)

    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="name for runs/arm2/<session>/")
    ap.add_argument("--setup", choices=arm2.SETUPS, required=True)
    ap.add_argument("--port", type=int, default=8790, help="the ride server's; the files server takes the next one")
    ap.add_argument("--effort", default=arm1.EFFORT)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files_port = args.port + 1
    effort = "low" if args.check else args.effort
    for port in (args.port, files_port):
        if not port_free(port):
            sys.exit(f"something already answers on port {port}; pick another --port")
    version = subprocess.run(arm2.as_agent(f"PATH={arm1.HOMEBREW}:/usr/bin:/bin {CODEX} --version"),
                             capture_output=True, text=True).stdout.strip()
    if version != CODEX_VERSION:
        sys.exit(f"agent's Codex is {version!r}, not {CODEX_VERSION!r} (the version Arm 1's Astra rides used)")
    out = arm2.session_paths(args.session)["out"]

    def command(port, workspace, shared, check=False, prompt=None):
        """Stands in for arm2.claude_command; also writes the record of what Astra was given."""
        catalog, instructions = share_codex_files()
        argv = codex_argv(port, files_port, arm2.CHECK_PROMPT if check else prompt, arm1.ASTRA, effort, catalog,
                          instructions)
        (out / "codex.json").write_text(json.dumps({
            "runner": "codex", "codex_version": version, "model": arm1.ASTRA, "effort": effort,
            "service_tier": "default", "argv": argv[:-1] + ["<prompt.md>"],
            "models_json_sha256": hashlib.sha256(arm1.CODEX_MODELS.read_bytes()).hexdigest(),
            "instructions_md_sha256": hashlib.sha256(arm1.CODEX_INSTRUCTIONS.read_bytes()).hexdigest(),
            "instructions": arm1.CODEX_INSTRUCTIONS.read_text().strip(),
            "launcher": "side/arm2_astra.py", "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "leftover_harness_tools": list(arm1.CODEX_LEFTOVER_TOOLS),
            "differs_from_claude_sessions": [
                "Runs in the Codex CLI as agent, every Codex tool off but four inert harness tools.",
                "Read, Write, Edit, Glob and Grep come from the launcher's files MCP server (calls in files.jsonl), "
                "each run as agent in the session's sandbox profile, not from Claude Code.",
                "One line naming the working folder is added to the end of the prompt.",
                f"Codex's MCP tool timeout is set to {TOOL_TIMEOUT} s.",
                "claude_exit.json's `claude` entry holds Codex's closing record."]}, indent=2))
        return as_agent_codex(argv)

    prompt_for = arm2.prompt_for
    last_result = arm1.last_result
    arm2.MODEL = arm2.CHECK_MODEL = arm1.ASTRA  # this process only; no file changes
    arm2.EFFORT = effort
    arm2.CHECK_PROMPT = arm2.CHECK_PROMPT.replace(" Then reply with one line per step", CHECK_EXTRA + " Then reply with one line per step")
    assert CHECK_EXTRA in arm2.CHECK_PROMPT
    arm2.prompt_for = lambda setup, shared: prompt_for(setup, shared) + FOLDER_LINE.format(
        workspace=arm2.session_paths(args.session)["workspace"])
    arm2.claude_command = command
    arm1.last_result = lambda folder: last_result(folder, runner="codex")

    if out.exists():
        sys.exit(f"{out} already exists; pick another --session name")
    log = out.parent / f"{args.session}.files.log"
    files = subprocess.Popen([sys.executable, __file__, "files", "--session", args.session, "--port", str(files_port)],
                             stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=arm2.ROOT)
    try:
        for _ in range(120):
            if files.poll() is not None:
                sys.exit(f"the files server didn't start; see {log}")
            if not port_free(files_port):
                break
            time.sleep(0.5)
        else:
            sys.exit(f"the files server didn't answer on port {files_port}; see {log}")
        sys.argv = ["arm2", "--session", args.session, "--setup", args.setup, "--port", str(args.port),
                    *(["--check"] if args.check else [])]
        arm2.main()
    finally:
        files.terminate()
        try:
            files.wait(timeout=30)
        except subprocess.TimeoutExpired:
            files.kill()


if __name__ == "__main__":
    main()
