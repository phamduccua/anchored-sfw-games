"""Kuhn poker: anchor control for the anchored-FW study.  Resumable.

    python run_kuhn_anchor.py all --workers 2

Runs poker_anchor.py (= benchmark/poker.py plus --anchor-lam) with
  * adam_anc: Adam + (lam/2)||theta - theta_0||^2, tuned on seeds 100-102 (median NashConv),
    lr in {1e-5, 3e-5, 1e-4, 3e-4} x lam in {1e-3, 1e-2, 1e-1, 1}; reported on seeds 1-10;
  * re-runs, in the same software environment, of the configurations documented for the
    benchmark: Adam (lr 3e-5), SGFW (fw_adam, l2, R=5, harmonic, centre theta_0),
    SGFW-MA (same, recentre K=2000), AdamW (lr 3e-5, decay 10), MMD (Adam lr 1e-4, alpha 0.05).
Results: <results>/Controlled_v2/kuhn_anchor.jsonl (one summary per run), kuhn_selected.json,
kuhn_runs/ (<results> = --results-dir, $SFW_RESULTS or <repo>/results)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(os.environ.get("SFW_RESULTS") or os.path.join(REPO, "results"), "Controlled_v2")
RUNS = os.path.join(OUT, "kuhn_runs")
TUNE_SEEDS = (100, 101, 102)
REPORT_SEEDS = tuple(range(1, 11))
BASE = ["--game", "kuhn", "--steps", "8000", "--batch-deals", "2"]
ANC_GRID = [dict(lr=lr, lam=lam) for lr, lam in itertools.product((1e-5, 3e-5, 1e-4, 3e-4),
                                                                 (1e-3, 1e-2, 1e-1, 1.0))]
FIXED = {
    "adam": ["--optimizer", "adam", "--lr", "3e-5"],
    "sgfw": ["--optimizer", "fw_adam", "--lmo", "l2", "--radius", "5", "--schedule", "harmonic",
             "--fw-center"],
    "sgfw_ma": ["--optimizer", "fw_adam", "--lmo", "l2", "--radius", "5", "--schedule",
                "harmonic", "--fw-center", "--fw-recenter", "2000"],
    "adamw": ["--optimizer", "adamw", "--lr", "3e-5", "--weight-decay", "10"],
    "mmd": ["--optimizer", "adam", "--lr", "1e-4", "--mmd-alpha", "0.05"],
}


def anc_args(cfg):
    return ["--optimizer", "adam", "--lr", repr(cfg["lr"]), "--anchor-lam", repr(cfg["lam"])]


def _job(job):
    name, args, seed = job
    rn = "%s__s%d" % (name, seed)
    cmd = [sys.executable, os.path.join(HERE, "poker_anchor.py")] + BASE + args + \
          ["--seed", str(seed), "--run-name", rn, "--out-dir", RUNS]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(os.path.join(RUNS, rn, "summary.json")) as f:
        s = json.load(f)
    return dict(name=name, seed=seed, args=args, nashconv=s["nashconv"],
                nashconv_avg=s["nashconv_avg"], diverged=s["diverged"], time_s=s["time_s"])


def _done():
    p = os.path.join(OUT, "kuhn_anchor.jsonl")
    if not os.path.exists(p):
        return {}
    return {(r["name"], r["seed"]): r for r in map(json.loads, open(p))}


def _launch(jobs, workers):
    done = _done()
    todo = [j for j in jobs if (j[0], j[2]) not in done]
    print("kuhn: %d jobs, %d to run" % (len(jobs), len(todo)), flush=True)
    with Pool(workers) as p, open(os.path.join(OUT, "kuhn_anchor.jsonl"), "a") as f:
        for r in p.imap_unordered(_job, todo, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()


def anc_name(cfg):
    return "adam_anc_lr%g_lam%g" % (cfg["lr"], cfg["lam"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "report", "all"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: $SFW_RESULTS or "
                         "<repo>/results)")
    a = ap.parse_args()
    if a.results_dir:
        os.environ["SFW_RESULTS"] = os.path.abspath(a.results_dir)
        OUT = os.path.join(os.environ["SFW_RESULTS"], "Controlled_v2")
        RUNS = os.path.join(OUT, "kuhn_runs")
    os.makedirs(RUNS, exist_ok=True)
    if a.stage in ("tune", "all"):
        _launch([(anc_name(c), anc_args(c), s) for c in ANC_GRID for s in TUNE_SEEDS], a.workers)
    if a.stage in ("report", "all"):
        done = _done()
        med = {anc_name(c): float(np.median([done[(anc_name(c), s)]["nashconv"] for s in TUNE_SEEDS]))
               for c in ANC_GRID}
        best = min(ANC_GRID, key=lambda c: med[anc_name(c)])
        edge = [k for k in ("lr", "lam") if best[k] in (min(c[k] for c in ANC_GRID),
                                                       max(c[k] for c in ANC_GRID))]
        json.dump(dict(best=best, tune_median=med[anc_name(best)], on_edge=edge,
                       n_configs=len(ANC_GRID), all_medians=med),
                  open(os.path.join(OUT, "kuhn_selected.json"), "w"), indent=1)
        jobs = [("adam_anc", anc_args(best), s) for s in REPORT_SEEDS]
        jobs += [(n, args, s) for n, args in FIXED.items() for s in REPORT_SEEDS]
        _launch(jobs, a.workers)
