# Thinking Faster

*Direct Control vs Code as Policy vs PPO in Fast Dynamics.* Sam Padilla, By Crux.

A simulated Unitree G1 humanoid rides a bicycle through a slalom in three setups. It is ridden three ways: by a frontier model choosing joint targets at every step under three clocks, by a controller the model wrote and practiced, and by a PPO policy. The aim is to separate whether a language model is too slow to control a machine, or does not know it well enough.

Project page: https://by-crux.github.io/thinking-faster/

## In this repository

- The project page: `index.html` and `full-record.html`, built by `build.py` and `page_index.py` from the data files in `data/`. `assets/` holds the videos and pictures.
- `data/`: every scored test ride (`scores.json`, `results.csv`), every Arm 1 ride and Arm 2 session (`runs.json`), training and cost (`training.json`, `cost.json`), and the study record (`record.json`).
- [`code/`](code): the study's code and prompts as frozen at `confirm-freeze-2`.
- [`paper/`](paper): the paper's source and a draft PDF.

The page and the paper are drafts as of 28 November 2026.

## Licences

The code in `code/` is under the MIT License. The paper, data, pages and media are under CC BY 4.0. See [LICENSE.md](LICENSE.md).
