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

    lines = text.split("\n")
    if "\\begin{document}" in text:                 # the preamble is left as it is
        k = next(i for i, l in enumerate(lines) if l.startswith("\\begin{document}"))
        out.extend(lines[:k])
        lines = lines[k:]
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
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
            # A list item or caption with its continuation lines: one sentence per line, indented under it.
            flush()
            parts = [stripped]
            while i < len(lines) and not is_block_line(lines[i]) and not lines[i].lstrip().startswith("\\item"):
                parts.append(lines[i].strip())
                i += 1
            indent = line[:len(line) - len(stripped)]
            first, *rest = SENT_END.split(" ".join(parts))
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
