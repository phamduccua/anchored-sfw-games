"""Tune -> select -> report for the controlled anchor study (matrix_anchor.py).  Resumable.

    python run_matrix_study.py tune   --gains 2 --betas 1,1.5,2,3,5
    python run_matrix_study.py report --gains 2 --betas 1,1.5,2,3,5
    python run_matrix_study.py all    --gains 2,0.01 --betas 1,1.5,2,3,5 --workers 2

Protocol (fixed before the runs):
  * tuning seeds 100, 101, 102; selection by the median final NashConv over these seeds,
    separately for every (game beta, init gain, method); report seeds 1..10, never used for tuning;
  * every method has its own grid (GRIDS below); the number of configurations is reported;
  * a selection on the edge of a numeric grid is flagged in selected.json.
Results: <results>/Controlled_v2/matrix_tune.jsonl, matrix_report.jsonl, matrix_selected.json
(<results> = --results-dir, $SFW_RESULTS or <repo>/results)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
# this folder for the study modules, the repository root for the `optimizers` package
sys.path[:0] = [HERE, REPO]
from matrix_anchor import run  # noqa: E402

OUT = os.path.join(os.environ.get("SFW_RESULTS") or os.path.join(REPO, "results"),
                   "Controlled_v2")
TUNE_SEEDS = (100, 101, 102)
REPORT_SEEDS = tuple(range(1, 11))
STEPS = 2000


def _prod(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*(axes[k] for k in keys))]


# Grids v2 (14 Nov 2026).  The v1 grids (results/v1_snapshot) were extended once more, by a rule
# fixed before any new run: every numeric axis on which a v1 selection lay on an edge gets two
# further values beyond that edge (one for the Adam learning rate and the upper R of the FW
# members).  Only tuning seeds are used for selection; selections still on an edge are flagged.
FW_GRID = _prod(centre=["0", "theta0"], schedule=["harmonic", "mlogm"],
                R=[0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 50.0])
_ADAM_LRS = [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
GRIDS = {
    "fw": FW_GRID,
    "fw_avg": FW_GRID,
    "fw_adam": FW_GRID,
    "adam": _prod(lr=[1e-6] + _ADAM_LRS),
    "adamw": _prod(lr=_ADAM_LRS, wd=[1.0, 10.0, 100.0, 1000.0, 10000.0]),
    "adam_anc": _prod(lr=_ADAM_LRS, lam=[0.01, 0.1, 1.0, 10.0]),
    "pgd": _prod(lr=[1e-4, 0.001, 0.01, 0.1, 1.0], centre=["0", "theta0"],
                 R=[0.25, 0.5, 1.0, 2.0, 5.0, 20.0]),
    "adam_ent": _prod(lr=_ADAM_LRS, alpha=[0.01, 0.05, 0.2, 1.0, 5.0]),
}
NUMERIC = ("R", "lr", "wd", "lam", "alpha")


def key(beta, gain, method, cfg, seed):
    return json.dumps([beta, gain, method, cfg, seed], sort_keys=True)


def _job(args):
    beta, gain, method, cfg, seed = args
    r = run(beta, gain, method, cfg, seed, steps=STEPS)
    r["key"] = key(beta, gain, method, cfg, seed)
    return r


def _done(path):
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["key"]] = r
    return out


def _launch(jobs, path, workers):
    done = _done(path)
    todo = [j for j in jobs if key(*j) not in done]
    print("%s: %d jobs, %d done, %d to run" % (os.path.basename(path), len(jobs), len(jobs) - len(todo), len(todo)), flush=True)
    if not todo:
        return
    with Pool(workers) as p, open(path, "a") as f:
        for i, r in enumerate(p.imap_unordered(_job, todo, chunksize=1), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 50 == 0:
                print("  %d/%d" % (i, len(todo)), flush=True)


def tune(betas, gains, workers):
    jobs = [(b, g, m, c, s) for b in betas for g in gains for m, grid in GRIDS.items()
            for c in grid for s in TUNE_SEEDS]
    _launch(jobs, os.path.join(OUT, "matrix_tune.jsonl"), workers)


def select(betas, gains):
    done = _done(os.path.join(OUT, "matrix_tune.jsonl"))
    sel = {}
    for b in betas:
        for g in gains:
            for m, grid in GRIDS.items():
                best, best_v = None, np.inf
                for c in grid:
                    vals = [done[key(b, g, m, c, s)]["nashconv"] for s in TUNE_SEEDS
                            if key(b, g, m, c, s) in done]
                    if len(vals) < len(TUNE_SEEDS):
                        raise RuntimeError("tuning incomplete for %s" % [b, g, m, c])
                    v = float(np.median([x if np.isfinite(x) else np.inf for x in vals]))
                    if v < best_v:
                        best, best_v = c, v
                edge = [k for k in NUMERIC if k in best and
                        best[k] in (min(c[k] for c in grid), max(c[k] for c in grid))]
                sel["%g|%g|%s" % (b, g, m)] = dict(cfg=best, tune_median=best_v,
                                                   n_configs=len(grid), on_edge=edge)
    path = os.path.join(OUT, "matrix_selected.json")
    allsel = json.load(open(path)) if os.path.exists(path) else {}
    allsel.update(sel)                      # keep the selections of other gains / games
    with open(path, "w") as f:
        json.dump(allsel, f, indent=1)
    return sel


def report(betas, gains, workers):
    sel = select(betas, gains)
    jobs = [(b, g, m, sel["%g|%g|%s" % (b, g, m)]["cfg"], s) for b in betas for g in gains
            for m in GRIDS for s in REPORT_SEEDS]
    _launch(jobs, os.path.join(OUT, "matrix_report.jsonl"), workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "report", "all"])
    ap.add_argument("--betas", default="1,1.5,2,3,5")
    ap.add_argument("--gains", default="2")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: <repo>/results "
                         "or $SFW_RESULTS)")
    a = ap.parse_args()
    if a.results_dir:
        os.environ["SFW_RESULTS"] = os.path.abspath(a.results_dir)
        OUT = os.path.join(os.environ["SFW_RESULTS"], "Controlled_v2")
    os.makedirs(OUT, exist_ok=True)
    betas = [float(x) for x in a.betas.split(",")]
    gains = [float(x) for x in a.gains.split(",")]
    if a.stage in ("tune", "all"):
        tune(betas, gains, a.workers)
    if a.stage in ("report", "all"):
        report(betas, gains, a.workers)
