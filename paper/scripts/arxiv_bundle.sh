#!/bin/sh
# Build the arXiv upload, paper/arxiv.tar.gz: the source, the figures, listings and generated tables it uses,
# and the bibliography as main.bbl (arXiv does not run BibTeX). arXiv archives the source for good, comments
# included, so the bundle's copy of every .tex file has its comments stripped (the files in paper/ keep them).
# Then compile the bundle in an empty folder the way arXiv does, with pdfLaTeX only, and fail if anything is
# missing, a reference is undefined, or its PDF's text differs from main.pdf.
#
#     sh paper/scripts/arxiv_bundle.sh
set -e
cd "$(dirname "$0")/.."

# A reflow of page 1 can leave a stale main.aux that makes latexmk give up; clean and build once more if so.
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1 ||
    { latexmk -c >/dev/null 2>&1; rm -f main.aux main.bbl; latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null; }
# every figure and listing the paper reads in
included=$(grep -ohE '\\(includegraphics|lstinputlisting)(\[[^]]*\])?\{[^}]+\}' main.tex sections/*.tex | sed -E 's/.*\{([^}]+)\}/\1/' | sort -u)

stage=$(mktemp -d)
tar -cf - main.tex main.bbl sections/*.tex generated/*.tex $included | tar -xf - -C "$stage"
python3 - "$stage" <<'PY'
import re, sys
from pathlib import Path
KEEP = ("lstlisting", "verbatim")  # a % inside these is text, not a comment
for path in Path(sys.argv[1]).rglob("*.tex"):
    out, inside = [], 0
    for line in path.read_text().split("\n"):
        if inside:
            out.append(line)
            inside -= sum(f"\\end{{{e}}}" in line for e in KEEP)
            continue
        inside += sum(f"\\begin{{{e}}}" in line for e in KEEP)
        m = re.search(r"(?<!\\)%", line)
        if m is None:
            out.append(line)
        elif line[:m.start()].strip() == "":
            continue                          # a comment line: dropped
        else:
            out.append(line[:m.start() + 1])  # keep the % itself, so the line still ends without a space
    path.write_text("\n".join(out))
PY
tar -czf arxiv.tar.gz -C "$stage" .
rm -rf "$stage"

check=$(mktemp -d)
tar -xzf arxiv.tar.gz -C "$check"
if ! (cd "$check" && for pass in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null; done); then
    grep -A2 "^!" "$check/main.log" | head -6
    echo "arxiv.tar.gz does not compile on its own (folder kept: $check)"
    exit 1
fi
if grep -E "^!|undefined" "$check/main.log"; then
    echo "arxiv.tar.gz does not compile cleanly on its own (folder kept: $check)"
    exit 1
fi
pdftotext main.pdf "$check/local.txt"
pdftotext "$check/main.pdf" "$check/bundle.txt"
cmp -s "$check/local.txt" "$check/bundle.txt" || { echo "the bundle's PDF differs from main.pdf (folder kept: $check)"; exit 1; }
left=$(cd "$check" && grep -rlE '(^|[^\\])%.+' --include=*.tex . | tr '\n' ' ')
echo "arxiv.tar.gz: $(du -h arxiv.tar.gz | cut -f1), $(tar -tzf arxiv.tar.gz | grep -cv '/$') files, $(pdfinfo "$check/main.pdf" | awk '/^Pages/{print $2}') pages; comments stripped${left:+ (comment text left in: $left)}; compiles on its own and matches main.pdf"
rm -rf "$check"
