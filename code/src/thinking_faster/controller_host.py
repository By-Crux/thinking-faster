"""Runs Claude's Arm 2 controller for one ride, as the agent user, in the sandbox.

Standalone on purpose: it runs where the thinking_faster package can't be read,
with only the standard library (and whatever numpy the controller imports).
The ride server starts it and talks to it over stdin/stdout, one JSON object
per line:

    host -> server   {"ready": true, "files": {path: base64}}   (or {"error": ...})
    server -> host   the state, as a dict
    host -> server   {"targets": {joint: angle}, "throttle": m/s}   (or {"error": ...})

and so on until the server closes stdin. Anything the controller prints goes
to stderr, which the server keeps as the attempt's controller.log.

    python -I controller_host.py <workspace>              # ride
    python -I controller_host.py <workspace> --snapshot   # print the code files as JSON
"""

import base64
import importlib.util
import json
import os
import sys
import traceback

SKIP = (".png", ".jpg", ".jpeg", ".gif", ".pdf", ".svg", ".pyc")  # plots and caches: not what the controller runs
KEEP_BYTES = 10_000_000  # in all


def snapshot(workspace):
    """Every file the controller might load (code, tables, data; not plots), as {path: base64}:
    controller.py first, then the other .py files, then the rest, up to KEEP_BYTES in all
    (controller.py always)."""
    found = []
    for root, dirs, names in os.walk(workspace):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        found += [os.path.relpath(os.path.join(root, n), workspace) for n in names
                  if not n.lower().endswith(SKIP) and not n.startswith(".")]
    files, total = {}, 0
    for rel in sorted(found, key=lambda r: (r != "controller.py", not r.endswith(".py"), r)):
        size = os.path.getsize(os.path.join(workspace, rel))
        if rel != "controller.py" and size > KEEP_BYTES - total:
            continue
        with open(os.path.join(workspace, rel), "rb") as f:
            files[rel] = base64.b64encode(f.read()).decode()
        total += size
    return files


def plain(x):
    """numpy numbers and arrays to plain JSON."""
    return x.tolist() if hasattr(x, "tolist") else float(x)


def main():
    workspace = os.path.abspath(sys.argv[1])
    if "--snapshot" in sys.argv:
        print(json.dumps(snapshot(workspace)))
        return
    # The protocol gets its own copy of fd 1, and fd 1 itself goes to the log, so nothing the
    # controller prints, even from a subprocess or C code, can land in the protocol.
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    os.chdir(workspace)
    sys.path.insert(0, workspace)

    def send(msg):
        out.write(json.dumps(msg, default=plain) + "\n")
        out.flush()

    try:
        spec = importlib.util.spec_from_file_location("controller", os.path.join(workspace, "controller.py"))
        controller = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(controller)
        if not callable(getattr(controller, "control", None)):
            raise AttributeError("controller.py has no control(state) function")
    except BaseException:
        traceback.print_exc()
        send({"error": "loading controller.py failed:\n" + traceback.format_exc(limit=-8)})
        return
    send({"ready": True, "files": snapshot(workspace)})
    for line in sys.stdin:
        state = json.loads(line)
        try:
            action = controller.control(state) or {}
            if not isinstance(action, dict):
                raise TypeError(f"control() returned {type(action).__name__}, not a dict")
            send({"targets": action.get("targets") or {}, "throttle": action.get("throttle")})
        except BaseException:
            traceback.print_exc()
            send({"error": f"control() raised at t={state.get('time')}:\n" + traceback.format_exc(limit=-8)})
            return


if __name__ == "__main__":
    main()
