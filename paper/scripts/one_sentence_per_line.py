"""Rewrap LaTeX prose to one sentence per line, so a sentence can be found, edited and diffed on its own.

    python3 paper/scripts/one_sentence_per_line.py paper/main.tex paper/sections/*.tex

A paragraph's lines are joined and split after each sentence (. ? ! or : followed by a space and a capital, a
backslash command or a quote). Untouched: empty lines (paragraph breaks), comment lines and lines with a comment,
table rows (& or a trailing \\\\), and everything inside verbatim, lstlisting, tabular and equation environments.
LaTeX reads a line break as a space, so the output document is the same.
"""
import re
import sys

KEEP_ENVS = ("verbatim", "lstlisting", "tabular", "equation", "align")
SENT_END = re.compile(r'(?<=[.?!])\s+(?=[A-Z\\`"(])')


def is_block_line(line):
    s = line.strip()
    return (not s or s.startswith("%") or re.search(r"(?<!\\)%", s) or "&" in s or s.endswith("\\\\")
            or s.startswith(("\\begin", "\\end", "\\item", "\\section", "\\subsection", "\\paragraph", "\\label",
                             "\\caption", "\\includegraphics", "\\centering", "\\input", "\\bibliography",
                             "\\maketitle", "\\appendix", "\\newcommand", "\\usepackage", "\\documentclass",
                             "\\title", "\\author", "\\date", "\\lst", "\\small", "\\toprule", "\\midrule",
                             "\\bottomrule", "\\addlinespace", "\\cmidrule")))


def rewrap(text):
    out, para, depth = [], [], 0

    def flush():
        if para:
            joined = " ".join(p.strip() for p in para)
            out.extend(SENT_END.split(joined))
            para.clear()

    for line in text.split("\n"):
        begins = re.findall(r"\\begin\{(\w+)\*?\}", line)
        ends = re.findall(r"\\end\{(\w+)\*?\}", line)
        if any(b in KEEP_ENVS for b in begins):
            flush()
            depth += sum(b in KEEP_ENVS for b in begins)
        if depth:
            out.append(line)
            depth -= sum(e in KEEP_ENVS for e in ends)
            continue
        stripped = line.lstrip()
        if stripped.startswith(("\\item", "\\caption{")) and not re.search(r"(?<!\\)%", stripped):
            flush()  # a list item or caption: its sentences on continuation lines, indented under it
            indent = line[:len(line) - len(stripped)]
            first, *rest = SENT_END.split(stripped)
            out.append(indent + first)
            out.extend(indent + "  " + r for r in rest)
            continue
        if is_block_line(line):
            flush()
            out.append(line)
            continue
        para.append(line)
    flush()
    return "\n".join(out)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        src = open(path).read()
        new = rewrap(src)
        if new != src:
            open(path, "w").write(new)
            print("rewrapped", path)
