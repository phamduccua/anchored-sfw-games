"""v3 campaign for the controlled study: matched controls + fresh-seed replication.  Resumable.

    python run_attribution.py tune      --gains 2,0.01     # new methods, seeds 100-102
    python run_attribution.py report    --gains 2,0.01     # new methods, seeds 1-10
    python run_attribution.py replicate --gains 2,0.01     # ALL 15 methods, fresh seeds 11-20

Protocol (fixed before any v3 run, 4 Dec 2026):
  * new methods are tuned on seeds 100-102 and selected by the median final NashConv, as in v2;
  * the 8 v2 methods keep their v2 selections (Controlled_v2/matrix_selected.json), unchanged;
  * fresh report seeds 11-20 have never been run for any method; selections are frozen before them;
  * edge selections are flagged, not extended (no further grid change after seeing results).
Outputs (<results>/Attribution_v3/; <results> = --results-dir, $SFW_RESULTS or <repo>/results):
attr_tune.jsonl, attr_report.jsonl, rep_report.jsonl, attr_selected.json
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
# this folder, the v2 study (matrix_anchor) and the repository root (`optimizers`)
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "v2_controlled"), REPO]
from matrix_anchor_v3 import run, OLD, NEW  # noqa: E402

RESULTS = os.environ.get("SFW_RESULTS") or os.path.join(REPO, "results")
OUT = os.path.join(RESULTS, "Attribution_v3")
V2_SEL = os.path.join(RESULTS, "Controlled_v2", "matrix_selected.json")
TUNE_SEEDS = (100, 101, 102)
REPORT_SEEDS = tuple(range(1, 11))
FRESH_SEEDS = tuple(range(11, 21))
STEPS = 2000
BETAS = (1.0, 1.5, 2.0, 3.0, 5.0)


def _prod(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*(axes[k] for k in keys))]


FWR = [0.25, 0.5, 1.0, 2.0, 5.0]
SCH = ["harmonic", "mlogm"]
GRIDS = {
    "fw_nonorm": _prod(centre=["0", "theta0"], schedule=SCH, R=[1e-3, 3e-3, 1e-2, 3e-2, 0.1]),
    "fw_noanc": _prod(schedule=SCH, R=FWR),
    "adam_sched": _prod(schedule=SCH, lr=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1]),
    "adamw_anc": _prod(lr=[3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3], wd=[1.0, 10.0, 100.0, 1000.0]),
    "proj_adam": _prod(lr=[1e-5, 1e-4, 1e-3], centre=["0", "theta0"], R=[0.25, 0.5, 1.0, 2.0]),
    "adam_polyak": _prod(lr=[3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]),
    "fw_ma": _prod(schedule=SCH, R=FWR, K=[100, 500]),
}
NUMERIC = ("R", "lr", "wd", "K")


def key(beta, gain, method, cfg, seed):
    return json.dumps([beta, gain, method, cfg, seed], sort_keys=True)


def _job(args):
    beta, gain, method, cfg, seed = args
    r = run(beta, gain, method, cfg, seed, steps=STEPS)
    r["key"] = key(beta, gain, method, cfg, seed)
    r.pop("curve", None) if seed >= 100 else None        # keep curves for report seeds only
    return r


def _done(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                out[r["key"]] = r
    return out


def _launch(jobs, path, workers, label):
    done = _done(path)
    todo = [j for j in jobs if key(*j) not in done]
    print("%s: %d jobs, %d done, %d to run" % (label, len(jobs), len(jobs) - len(todo), len(todo)), flush=True)
    if not todo:
        return
    with Pool(workers) as p, open(path, "a") as f:
        for i, r in enumerate(p.imap_unordered(_job, todo, chunksize=1), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 100 == 0 or i == len(todo):
                print("  %s %d/%d" % (label, i, len(todo)), flush=True)


def tune(gains, workers):
    jobs = [(b, g, m, c, s) for g in gains for b in BETAS for m, grid in GRIDS.items()
            for c in grid for s in TUNE_SEEDS]
    _launch(jobs, os.path.join(OUT, "attr_tune.jsonl"), workers, "tune")


def select(gains):
    done = _done(os.path.join(OUT, "attr_tune.jsonl"))
    path = os.path.join(OUT, "attr_selected.json")
    sel = json.load(open(path)) if os.path.exists(path) else {}
    for g in gains:
        for b in BETAS:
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
                edge = [k for k in NUMERIC if k in best and len({c[k] for c in grid}) > 1 and
                        best[k] in (min(c[k] for c in grid), max(c[k] for c in grid))]
                sel["%g|%g|%s" % (b, g, m)] = dict(cfg=best, tune_median=best_v,
                                                   n_configs=len(grid), on_edge=edge)
    with open(path, "w") as f:
        json.dump(sel, f, indent=1)
    return sel


def all_selections(gains):
    sel = select(gains)
    v2 = json.load(open(V2_SEL))
    for g in gains:
        for b in BETAS:
            for m in OLD:
                sel["%g|%g|%s" % (b, g, m)] = v2["%g|%g|%s" % (b, g, m)]
    return sel


def report(gains, workers):
    sel = select(gains)
    jobs = [(b, g, m, sel["%g|%g|%s" % (b, g, m)]["cfg"], s) for g in gains for b in BETAS
            for m in GRIDS for s in REPORT_SEEDS]
    _launch(jobs, os.path.join(OUT, "attr_report.jsonl"), workers, "report")


def replicate(gains, workers):
    sel = all_selections(gains)
    jobs = [(b, g, m, sel["%g|%g|%s" % (b, g, m)]["cfg"], s) for g in gains for b in BETAS
            for m in OLD + NEW for s in FRESH_SEEDS]
    _launch(jobs, os.path.join(OUT, "rep_report.jsonl"), workers, "replicate")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "report", "replicate", "all"])
    ap.add_argument("--gains", default="2,0.01")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: $SFW_RESULTS or "
                         "<repo>/results)")
    a = ap.parse_args()
    if a.results_dir:
        os.environ["SFW_RESULTS"] = os.path.abspath(a.results_dir)
        OUT = os.path.join(os.environ["SFW_RESULTS"], "Attribution_v3")
        V2_SEL = os.path.join(os.environ["SFW_RESULTS"], "Controlled_v2", "matrix_selected.json")
    os.makedirs(OUT, exist_ok=True)
    gains = [float(x) for x in a.gains.split(",")]
    for g in gains:                                  # gain by gain, so gain 2 finishes first
        if a.stage in ("tune", "all"):
            tune([g], a.workers)
        if a.stage in ("report", "all"):
            report([g], a.workers)
        if a.stage in ("replicate", "all"):
            replicate([g], a.workers)
