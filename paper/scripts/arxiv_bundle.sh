#!/bin/sh
# Build the arXiv upload, paper/arxiv.tar.gz: the source, the figures and generated tables it uses, and the
# bibliography as main.bbl (arXiv does not run BibTeX). Then compile the bundle in an empty folder the way
# arXiv does, with pdfLaTeX only, and fail if anything is missing or a reference is undefined.
#
#     sh paper/scripts/arxiv_bundle.sh
set -e
cd "$(dirname "$0")/.."

latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null
# every figure and listing the paper reads in
included=$(grep -ohE '\\(includegraphics|lstinputlisting)(\[[^]]*\])?\{[^}]+\}' main.tex sections/*.tex | sed -E 's/.*\{([^}]+)\}/\1/' | sort -u)
tar -czf arxiv.tar.gz main.tex main.bbl sections/*.tex generated/*.tex $included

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
echo "arxiv.tar.gz: $(du -h arxiv.tar.gz | cut -f1), $(tar -tzf arxiv.tar.gz | wc -l | tr -d ' ') files, $(pdfinfo "$check/main.pdf" | awk '/^Pages/{print $2}') pages; compiles on its own and matches main.pdf"
rm -rf "$check"
