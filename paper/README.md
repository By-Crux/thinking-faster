# Thinking Faster: paper

*Thinking Faster: Direct Control vs Code as Policy vs PPO in Fast Dynamics*, by Sam Padilla, By Crux: [`thinking-faster.pdf`](thinking-faster.pdf).

Build it with `latexmk -pdf main.tex`.

The tables in `generated/` and the figures in `figures/` are generated from the data files in [`../data`](../data), which the project page also uses:

- `uv run --with matplotlib python scripts/figures.py`
- `python3 scripts/tables.py`

The other scripts export those data files from the study's run folders: `export_runs.py`, `export_cost.py`, `crank_turns.py`, `fable_restart.py`, `fable_waist.py`, `controller_lines.py` and `render_setups.py`. They need the run folders, which are not in this repository.

`sh scripts/arxiv_bundle.sh` builds the arXiv upload, `arxiv.tar.gz`, and checks that it compiles on its own.
