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
Zenodo record of the paper, [doi:10.5281/zenodo.25336842](https://doi.org/10.5281/zenodo.25336842).
Download the archives below and unzip them in the root of this repository:

| Archive | Unzips to |
|---|---|
| `results_controlled_component_matched.zip` | `results/Controlled_v2`, `results/Attribution_v3`, `results/Factorial_v4` |
| `results_benchmark.zip` | `results/Benchmark_v3` |
| `large_games_direction2.zip` (unzip inside `results/`) | `results/large_games/direction2_gpu` |

```bash
unzip results_controlled_component_matched.zip
unzip results_benchmark.zip
unzip large_games_direction2.zip -d results
```

Every script below reads `results/` by default. Another location can be given with
`--results-dir DIR` or the environment variable `SFW_RESULTS` (an absolute path). Tables,
figures and summaries are written to `paper_outputs/`, so the downloaded files are never
overwritten.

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

Matrix games A_beta with a two-layer network and the eight v2 methods
(`controlled_study/v2_controlled`), then the component attribution with seven further methods
and fresh seeds 11-20 (`controlled_study/v3_component`, which also reads the v2 selections).
Hyper-parameters are tuned on seeds 100-102 and reported on seeds 1-10. Every stage skips
finished runs.

```bash
# v2: matrix games at last-layer gain 2 and 0.01, then Kuhn poker   -> results/Controlled_v2
bash controlled_study/v2_controlled/run_v2_all.sh
python controlled_study/v2_controlled/run_kuhn_anchor.py all --workers 2
# v3: tuning of the new methods, report seeds 1-10, replication on seeds 11-20
#                                                                    -> results/Attribution_v3
python controlled_study/v3_component/run_attribution.py all --gains 2,0.01 --workers 2
```

Single runs: `python controlled_study/v2_controlled/matrix_anchor.py --help` (matrix game) and
`python controlled_study/v2_controlled/poker_anchor.py --help` (poker with an explicit anchor
penalty).

### Matched study

Paired comparison of the FW update and projected normalized Adam with identical radius,
centre, schedule, network and seed, without tuning. The design was fixed before the first run;
see `controlled_study/v4_matched/PROTOCOL.md`.

```bash
python controlled_study/v4_matched/run_factorial.py --workers 4    # -> results/Factorial_v4
python controlled_study/v4_matched/run_factorial.py --smoke        # two jobs, to test the setup
```

### Benchmark v3 (matrix games with MAPPO, gain 0.01)

`benchmark/run_benchmark_v3.py` reuses `run_experiments.py` with the standard last-layer gain
0.01 and a wider SGFW radius grid. Runs go to `results/Benchmark_v3/runs_v3_g<gain>/`:

```bash
python benchmark/run_benchmark_v3.py all --gain 0.01 --quick --workers 8
python benchmark/run_benchmark_v3.py untrained --gain 2 --workers 8
```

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

With the Zenodo archives unzipped as above, run from the root of the repository:

```bash
python controlled_study/v2_controlled/make_tables.py        # Table 1, Table 3, Figure 3, Tables S3-S7, Figure S1
python controlled_study/v3_component/make_tables_v3.py      # Tables S8-S11
python controlled_study/v4_matched/analyze_factorial.py     # Table 2, Tables S12-S13
python tools/make_direction2_outputs.py                     # Tables 4, 7, 8, Figure 4
python benchmark/aggregate_benchmark_v3.py                  # recomputes the aggregate from the raw runs
python benchmark/make_benchmark_v3_tex.py                   # Tables 5-6, S1-S2, S14-S21
python benchmark/verify_benchmark_v3_raw.py                 # rechecks every number, prints VERIFY_OK
```

| Item | Script | Input in `results/` | Output in `paper_outputs/` |
|---|---|---|---|
| Table 1 | `controlled_study/v2_controlled/make_tables.py` | `Controlled_v2` | `tables/ctrl_matrix.tex` |
| Table 3 (Kuhn poker) | `controlled_study/v2_controlled/make_tables.py` (runs: `run_kuhn_anchor.py`) | `Controlled_v2` | `tables/ctrl_kuhn.tex` |
| Figure 3, Figure S1 | `controlled_study/v2_controlled/make_tables.py` | `Controlled_v2` | `figures/ctrl_phase.pdf`, `figures/ctrl_phase_g001.pdf` |
| Tables S3-S7 | `controlled_study/v2_controlled/make_tables.py` | `Controlled_v2` | `tables/ctrl_matrix_g001.tex`, `ctrl_pimprove*.tex`, `ctrl_selected*.tex`; `ctrl_summary.json` |
| Tables S8-S11 | `controlled_study/v3_component/make_tables_v3.py` (runs: `run_attribution.py`) | `Attribution_v3`, `Controlled_v2` | `tables/attr_matrix_*.tex`, `tables/attr_pimprove_*.tex`; `attr_summary.json`, `attr_cells.csv` |
| Table 2 | `controlled_study/v4_matched/analyze_factorial.py` (runs: `run_factorial.py`) | `Factorial_v4`, `Attribution_v3` | `tables/factorial_primary.tex` |
| Tables S12-S13 | `controlled_study/v4_matched/analyze_factorial.py` | `Factorial_v4`, `Attribution_v3` | `tables/factorial_effect.tex`, `factorial_sensitivity.tex`, `attr_fresh_*.tex`; `factorial_summary.json` |
| Tables 4, 7, 8 | `tools/make_direction2_outputs.py` | `large_games/direction2_gpu` | `tables/large_final.tex`, `large_tuning.tex`, `large_recenter.tex` |
| Figure 4 | `tools/make_direction2_outputs.py` | `large_games/direction2_gpu` | `figures/large_seq_games.pdf`, `review/v5_direction2_numbers.json` |
| Tables 5-6, S1-S2, S14-S21 | `benchmark/aggregate_benchmark_v3.py`, then `benchmark/make_benchmark_v3_tex.py`; check: `benchmark/verify_benchmark_v3_raw.py` (runs: `run_benchmark_v3.py`) | `Benchmark_v3` | `benchmark_v3/benchmark_v3_aggregate.json`, `benchmark_v3/BENCHMARK_V3_RESULTS.md`, `tables/benchmark_g001_*.tex` |
| Figure 2 (locality) | `benchmark/make_figures.py locality` (exact simulation, needs no results) | `locality.pdf` |
| Figure 5 (Pareto) | `benchmark/make_figures.py pareto` | `pareto.pdf` |
| Figure S2 (NashConv curves) | `benchmark/make_figures.py nashconv` | `nashconv.pdf` |
| Figure S3 (sensitivity) | `benchmark/make_figures.py sens` | `sensitivity.pdf` |
| Figure S4 (GAN duality gap) | `benchmark/make_figures.py gan_dg` | `gan_dg.pdf` |
| GAN samples | `benchmark/make_figures.py gan_samples mnist` | `gan_samples.pdf`, `mnist_samples.pdf` |
| Main results, probability of improvement | `benchmark/make_tables.py` | `main.tex`, `pimprove.tex` |
| Predator-prey, GAN tables | `benchmark/make_tables.py` | `tag.tex`, `gan_ring8.tex`, `gan_grid25.tex`, `gan_mnist.tex` |
| Sensitivity, tuned learning rates, ablation | `benchmark/make_tables.py` | `sens.tex`, `hp_lr.tex`, `ablation.tex` |
| Large games: full analysis | `direction2/analyze.py` (from `external/IIG-RL-Benchmark`, with `direction2_gpu/` copied there) | `large_games/direction2_gpu` | `direction2_gpu/analysis/` |

The scripts of the original benchmark (`benchmark/make_tables.py`, `benchmark/make_figures.py`)
read the runs written by `benchmark/run_experiments.py` in `benchmark/results/runs/` and write to
`benchmark/paper_outputs/`; Figure 2 is an exact simulation and needs no results.
`analyze.py` reads the distances of PPO-Adam and MMD from `direction2_gpu/analysis/dist_theta0.csv`;
without that file it needs the archived actor weights in `direction2_gpu/runs/`. On Windows, set
`PYTHONUTF8=1` before running the scripts.

The controlled and matched studies use the optimizers of `optimizers/` in the root of the
repository (the copies used during the experiments were identical to it). The matrix-game runs
are deterministic on a given machine; on another CPU the last digits of NashConv can differ
(about 1e-6 in our check), while the tables above are rebuilt from the archived runs and match
exactly.

## Licence

MIT, see `LICENSE`. IIG-RL-Benchmark and its submodule `exp-a-spiel` are separate projects and
are downloaded from their own repositories.
