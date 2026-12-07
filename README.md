# Thinking Faster

*Direct Control vs Code as Policy vs PPO in Fast Dynamics.* Sam Padilla, By Crux.

A simulated Unitree G1 humanoid rides a bicycle through a slalom in three setups. It is ridden three ways: by a frontier model choosing joint targets at every step under three clocks, by a controller the model wrote and practiced, and by a PPO policy. The aim is to separate whether a language model is too slow to control a machine, or does not know it well enough.

Paper: https://arxiv.org/abs/2612.06920

Project page: https://by-crux.github.io/thinking-faster/

## In this repository

- The project page, its appendix and the videos page: `index.html`, `appendix.html` and `videos.html`, built by `build.py`, `page_index.py`, `appendix_page.py` and `videos_page.py` from the data files in `data/`. `assets/` holds the videos and pictures.
- `data/`: every scored test ride (`scores.json`, `results.csv`), every Arm 1 ride and Arm 2 session (`runs.json`), training and cost (`training.json`, `cost.json`), the study record (`record.json`), and which controllers carry the robot's geometry (`kinematics.json`).
- [`code/`](code): the study's code and prompts as frozen at `confirm-freeze-2`.
- [`controllers/`](controllers): every controller the models wrote in Arm 2, as submitted and scored, with their scores and which ones carry the G1's link offsets, recalled from memory.
- [`paper/`](paper): the paper's source and PDF.

## Licences

The code in `code/` and `controllers/` is under the MIT License. The paper, data, pages and media are under CC BY 4.0. See [LICENSE.md](LICENSE.md).
