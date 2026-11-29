"""Count the lines of each Arm 2 controller the models wrote, for the page and the paper.

    python3 controller_lines.py <project folder> > site/data/controller-lines.json

Reads runs/arm2/solid-<setup>-<k>/submitted/code/ for the nine scored sessions and the six side checks
(-fable, -astra). The harness gives the model three files: a starter controller.py, robot.md and
state_example.json. Everything else in the folder, and controller.py as submitted, the model wrote.

For each Python file: lines (every line) and code lines (not blank, not only a comment, not part of a
docstring or other bare string). "Runtime" counts controller.py and the model's modules it imports, directly
or through each other: the code that runs during a ride. The other Python files are offline tools (fitting
a table, analysing practice rides). Other files the model wrote (fitted tables and the like) are listed with
their size. Not part of the frozen code; it only reads run folders.
"""

import ast
import io
import json
import os
import sys
import tokenize

GIVEN = {"robot.md", "state_example.json"}
SETUPS = ("bolted", "free", "free-pedal")
SESSIONS = [f"solid-{s}-{k}" for s in SETUPS for k in (1, 2, 3)] + \
           [f"solid-{s}-{m}" for m in ("fable", "astra") for s in SETUPS]


def code_lines(source):
    """Lines holding code: not blank, not only a comment, not inside a docstring or other bare string."""
    lines = set()
    prev = tokenize.NEWLINE
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.STRING and prev in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT,
                                                    tokenize.DEDENT):
            pass  # a bare string statement, such as a docstring
        elif tok.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                              tokenize.DEDENT, tokenize.ENDMARKER):
            lines.update(range(tok.start[0], tok.end[0] + 1))
        if tok.type not in (tokenize.COMMENT, tokenize.NL):
            prev = tok.type
    return len(lines)


def runtime_modules(code, names):
    """controller.py plus the model's modules it imports, directly or through each other."""
    seen, todo = set(), ["controller"]
    while todo:
        mod = todo.pop()
        if mod in seen or mod not in names:
            continue
        seen.add(mod)
        tree = ast.parse(open(os.path.join(code, mod + ".py"), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                todo += [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                todo.append(node.module.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level:
                todo += [node.module.split(".")[0]] if node.module else [a.name for a in node.names]
    return seen


def main():
    project = sys.argv[1]
    out = []
    for run in SESSIONS:
        code = os.path.join(project, "runs", "arm2", run, "submitted", "code")
        files = sorted(f for f in os.listdir(code) if f not in GIVEN and not f.startswith("."))
        py, other = [], []
        for f in files:
            path = os.path.join(code, f)
            if os.path.isdir(path):
                continue
            if f.endswith(".py"):
                src = open(path, encoding="utf-8").read()
                py.append({"file": f, "lines": src.count("\n") + (not src.endswith("\n") and bool(src)),
                           "code_lines": code_lines(src)})
            else:
                other.append({"file": f, "bytes": os.path.getsize(path)})
        ctrl = next(p for p in py if p["file"] == "controller.py")
        runtime = runtime_modules(code, {p["file"][:-3] for p in py})
        for p_ in py:
            p_["runtime"] = p_["file"][:-3] in runtime
        out.append({
            "run": run,
            "model": "fable" if run.endswith("fable") else "astra" if run.endswith("astra") else "opus",
            "setup": next(s for s in sorted(SETUPS, key=len, reverse=True) if run.startswith(f"solid-{s}-")),
            "controller_lines": ctrl["lines"],
            "controller_code_lines": ctrl["code_lines"],
            "runtime_files": sum(p["runtime"] for p in py),
            "runtime_lines": sum(p["lines"] for p in py if p["runtime"]),
            "runtime_code_lines": sum(p["code_lines"] for p in py if p["runtime"]),
            "python_files": len(py),
            "total_lines": sum(p["lines"] for p in py),
            "total_code_lines": sum(p["code_lines"] for p in py),
            "python": py,
            "other_files": other,
        })
    json.dump({"source": "runs/arm2/<run>/submitted/code, exported by paper/scripts/controller_lines.py",
               "controllers": out}, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
