# Anchored stochastic Frank-Wolfe for games

Code of the paper on SGFW, a projection-free stochastic Frank-Wolfe optimizer for neural
networks in games. SGFW turns the Frank-Wolfe scheme for monotone variational inequalities
(Hough, 2026) into a `torch.optim.Optimizer` whose iterates stay in a ball around an anchor.

| Folder | Content |
|---|---|
| `optimizers/` | SGFW (`StochasticFrankWolfe`) and all baselines, as `torch.optim` optimizers |
| `controlled_study/` | controlled and matched studies |
| `benchmark/` | matrix games, Kuhn and Leduc poker, MPE, GANs; tables and figures |
| `direction2/` | large games: Phantom Tic-Tac-Toe and Dark Hex 3x3 with exact exploitability |
| `tools/` | tables and figures of the large-game section |

**Results.** Raw runs, checkpoints and reports are not in this repository. They are in the
Zenodo record of the paper: TODO(DOI).

## Installation

Python 3.10 or later, for everything except the large games:

```bash
git clone https://github.com/phamduccua/anchored-sfw-games.git
cd anchored-sfw-games
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python benchmark/sanity_check.py   # optimizer on problems that satisfy the theorem
```

### Large games (Linux x86_64)

The large-game code runs inside a checkout of
[IIG-RL-Benchmark](https://github.com/nathanlct/IIG-RL-Benchmark). That repository has no
licence file, so none of its files is redistributed here. The script below clones it at commit
`591d35dadf243df846534c9df9f77759f7441814` into `external/`, copies `direction2/` into the
checkout, pins `scikit-build-core` in its `pixi.toml` and installs the environment locked in
`direction2/pixi.lock`:

```bash
bash direction2/setup_env.sh
cd external/IIG-RL-Benchmark
pixi run python -m pytest -q direction2/tests
```

The tests train short runs and build the exact evaluator, which needs about 9 GB of RAM.
The optimizer tests alone need only PyTorch, NumPy and pytest, on any system, from the root of
this repository:

```bash
python -m pytest -q direction2/tests -k "formula or zero_gradient or moments or convex or projection_function or roundtrip or recenter"
```

## Using the optimizer

```python
import torch
from optimizers import make_optimizer

net = torch.nn.Linear(8, 4)
opt = make_optimizer("fw_adam", net.parameters(), radius=20.0, schedule="harmonic")
net(torch.randn(16, 8)).pow(2).mean().backward()
opt.step()
```

`fw_adam` is SGFW, `fw` the plain scheme of Hough. See `optimizers/__init__.py` for all options.

## Running the experiments

### Controlled study

TODO(controlled_study): commands of journal_exp_v2 and journal_exp_v3.

### Matched study

TODO(matched_study): commands of journal_exp_v4.

### Benchmark

Every stage skips finished runs, so a command can be interrupted and repeated. Hyper-parameters
are tuned on seeds 100-102 and reported on seeds 1-10 (1-3 on MNIST). Run in this order:

```bash
cd benchmark
python run_experiments.py pilot --workers 4          # choice of the SGFW variant
python run_experiments.py pilot_extra --workers 4
python run_experiments.py pilot_decide
python run_experiments.py adamw_tune --envs rps biased_rps kuhn leduc simple_tag --workers 4
python run_experiments.py all --workers 4            # tuning, main runs, 2-D GANs, sensitivity
python -c "import run_experiments; run_experiments.chain_gpu()"   # MNIST GAN, on a GPU
```

`python run_experiments.py stop` stops after the running jobs. `run_ablation.py all` runs the
earlier ablation over step-size schedules and radii. Single runs:

```bash
python mappo.py --env-id rps --optimizer fw_adam --schedule harmonic --radius 20
python poker.py --game kuhn --optimizer adam --lr 1e-4
python gan.py --dataset ring8 --optimizer adam --lr 3e-4
```

### Large games

From `external/IIG-RL-Benchmark`, inside `tmux`:

```bash
mkdir -p direction2_gpu/logs
bash direction2/pipeline.sh 2>&1 | tee -a direction2_gpu/logs/pipeline.log
bash direction2/pilot_recenter.sh         # exploratory moving-anchor runs
pixi run python direction2/analyze.py     # integrity checks, tables, figures
```

The pipeline tunes on Phantom Tic-Tac-Toe (seeds 101-103), runs the report seeds 31-40, and
transfers the selected cell to Dark Hex 3x3 without tuning. It resumes after an interruption.

## Reproducing tables and figures

Unpack the Zenodo record so that the benchmark runs are in `benchmark/results/runs/` and the
large-game runs in `external/IIG-RL-Benchmark/direction2_gpu/`.

| Item | Script | Output |
|---|---|---|
| Figure 2 (locality) | `benchmark/make_figures.py locality` (exact simulation, needs no results) | `locality.pdf` |
| Figure 5 (Pareto) | `benchmark/make_figures.py pareto` | `pareto.pdf` |
| Figure S2 (NashConv curves) | `benchmark/make_figures.py nashconv` | `nashconv.pdf` |
| Figure S3 (sensitivity) | `benchmark/make_figures.py sens` | `sensitivity.pdf` |
| Figure S4 (GAN duality gap) | `benchmark/make_figures.py gan_dg` | `gan_dg.pdf` |
| GAN samples | `benchmark/make_figures.py gan_samples mnist` | `gan_samples.pdf`, `mnist_samples.pdf` |
| Main results, probability of improvement | `benchmark/make_tables.py` | `main.tex`, `pimprove.tex` |
| Predator-prey, GAN tables | `benchmark/make_tables.py` | `tag.tex`, `gan_ring8.tex`, `gan_grid25.tex`, `gan_mnist.tex` |
| Sensitivity, tuned learning rates, ablation | `benchmark/make_tables.py` | `sens.tex`, `hp_lr.tex`, `ablation.tex` |
| Large games: full analysis | `direction2/analyze.py` | `direction2_gpu/analysis/` |
| Large games: tables and figures of the paper | TODO(tools): `tools/make_direction2_outputs.py` | TODO |
| Controlled and matched studies | TODO(controlled_study) | TODO |

Benchmark outputs are written to `benchmark/paper_outputs/`. `analyze.py` reads the distances of
PPO-Adam and MMD from `direction2_gpu/analysis/dist_theta0.csv`; without that file it needs the
archived actor weights in `direction2_gpu/runs/`. On Windows, set `PYTHONUTF8=1` before running it.

## Licence

MIT, see `LICENSE`. IIG-RL-Benchmark and its submodule `exp-a-spiel` are separate projects and
are downloaded from their own repositories.
