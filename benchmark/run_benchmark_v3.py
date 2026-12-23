"""Benchmark v3 for the matrix games (RPS, biased RPS) with MAPPO: answers reviewer points M1, M4, M6.

Runs next to run_experiments.py (this folder), e.g. on 8 cores:

    python run_benchmark_v3.py untrained --workers 8          # (1) "no training" reference rows
    python run_benchmark_v3.py tune      --workers 8          # (2) baselines + AdamW, tuning seeds
    python run_benchmark_v3.py pilot     --workers 8          # (3) SGFW members, wider radius grid
    python run_benchmark_v3.py edges     --workers 8          # (4) extend lr edges (3 rounds)
    python run_benchmark_v3.py main      --workers 8          # (5) report seeds 1-10 + table
    python run_benchmark_v3.py all       --workers 8          # (1)-(5) in order; resumable

Options:  --gain 0.01 (default; the standard MAPPO/PPO last-layer gain) or --gain 2 (re-tune the
original setting with the wider SGFW radius grid);  --quick  (only Adam, AdamW, Lookahead-Adam,
GDA, projected GDA, SGFW, FW (Hough), SGFW-MA: about half the runs).

What changes with respect to run_experiments.py (nothing in that file is edited):
  * runs go to <results>/Benchmark_v3/runs_v3_g<gain>/, tables to
    <results>/Benchmark_v3/experiments_v3_g<gain>/ (<results> = --results-dir, $SFW_RESULTS or
    <repo>/results);
  * last-layer gain of the actor for rps / biased_rps = --gain (run_experiments.py fixes 2.0);
  * SGFW radius grid l2 {0.5, 1, 2, 5, 20} (was {5, 20, 50}: R = 5 was the best AND the edge),
    linf {0.03, 0.1, 0.3, 1}; SGFW-MA radius {0.5, 1, 2, 5}, K {500, 2000};
  * projected GDA radius {0.5, 1, 2, 5, 20} (was {5, 20});
  * "untrained" = Adam with lr = 0 for 2e5 steps: NashConv of the initial policy, same evaluation;
  * the table also reports NashConv of the time-averaged policy (summary key nashconv_avg).
Protocol is otherwise the original one: tuning seeds 100-102, median of the metric, report seeds 1-10.
Failure gate (05/12/2026): every stage stops if any of its jobs has no summary.json (see check_done).
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import run_experiments as R  # noqa: E402

ENVS = ("rps", "biased_rps")
QUICK = ("adam", "la_adam", "gda", "pgd")


def benchmark_results() -> str:
    """<results>/Benchmark_v3, <results> = $SFW_RESULTS or <repo>/results."""
    return os.path.join(os.environ.get("SFW_RESULTS") or os.path.join(REPO, "results"), "Benchmark_v3")


def configure(gain: float, quick: bool) -> None:
    tag = ("%g" % gain).replace(".", "p")
    bench = benchmark_results()
    runs = os.path.join(bench, "runs_v3_g%s" % tag)
    R.RUNS = "\\\\?\\" + os.path.abspath(runs) if os.name == "nt" else runs
    R.OUT = os.path.join(bench, "experiments_v3_g%s" % tag)
    R.STOP_FILE = os.path.join(R.OUT, "STOP")
    R.PID_FILE = os.path.join(R.OUT, "RUNNING.pid")
    os.makedirs(R.OUT, exist_ok=True)
    for env in ENVS:
        R.ENV_FLAGS[env] = {"actor_out_std": gain}
    R.RADII["l2"] = (0.5, 1.0, 2.0, 5.0, 20.0)
    R.RADII["linf"] = (0.03, 0.1, 0.3, 1.0)
    R.MA_GRID["marl"] = ((("mlogm", {}), ("harmonic", {})), (0.5, 1.0, 2.0, 5.0), (500, 2000))
    R.PGD_RADII = (0.5, 1.0, 2.0, 5.0, 20.0)
    if quick:
        for k in list(R.BASELINES):
            if k not in QUICK:
                del R.BASELINES[k]
        R.MAIN_VARIANTS = ("V3", "V0")
    R.MA_ENVS = tuple(set(R.MA_ENVS) | set(ENVS))
    for env in ENVS:                        # second table: NashConv of the time-averaged policy
        R.BALANCE_METRICS[env] = ("nashconv_avg",)
        R.BALANCE_DOC[env] = ("nashconv_avg = exact NashConv of the time-averaged policy "
                              "(lower is better); the main table uses the last iterate.")


def check_done(jobs, label: str) -> None:
    """Failure gate (added 05/12/2026 after the Codex review): run_experiments.launch() does not stop when a
    subprocess fails, and the selection helpers would then take medians over incomplete seed sets.  Every job of
    a stage must have written its summary.json before the next stage starts."""
    missing = [d for d, _ in jobs if not os.path.exists(os.path.join(d, "summary.json"))]
    if missing:
        print("STAGE %s INCOMPLETE: %d of %d jobs have no summary.json, e.g." % (label, len(missing), len(jobs)))
        for d in missing[:10]:
            print("   ", d, "(see stdout.txt in that folder)")
        print("Fix the cause and run the same command again (finished runs are kept). Stopping here.")
        raise SystemExit(1)
    print("stage %s complete: %d/%d jobs have summary.json" % (label, len(jobs), len(jobs)), flush=True)


def untrained_jobs():
    return [R.job(env, "adam", seed, "exp_untrained", {"variant": "untrained", "lr": 0.0})
            for env in ENVS for seed in R.REPORT_SEEDS]


def pilot_jobs():
    jobs = []
    for env in ENVS:
        for seed in R.TUNE_SEEDS:
            for vname in R.MAIN_VARIANTS:
                opt, lmo, extra = R.ALL_VARIANTS[vname]
                for center in (False, True):
                    for sch in ("mlogm", "harmonic"):
                        for rad in R.RADII[lmo]:
                            jobs.append(R.job(env, opt, seed, "exp_pilot",
                                              dict(extra, variant=vname, lmo=lmo, schedule=sch,
                                                   radius=rad, fw_center=center)))
    return jobs + R.ma_tune_jobs(list(ENVS))


def untrained_report() -> str:
    import numpy as np
    lines = ["# Untrained reference (Adam, lr = 0): NashConv of the initial policy, seeds 1-10\n",
             "| env | n | IQM | 95% CI | median |", "|---|---|---|---|---|"]
    for env in ENVS:
        v = np.array([r["nashconv"] for r in R.load("exp_untrained")
                      if r["_dir"].startswith(env + "__") and "nashconv" in r])
        if len(v):
            lo, hi = R._boot_ci(v)
            lines.append("| %s | %d | %.4g | [%.4g, %.4g] | %.4g |"
                         % (env, len(v), R._iqm(v), lo, hi, float(np.median(v))))
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(R.OUT, "untrained.md"), "w") as f:
        f.write(txt)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["untrained", "tune", "pilot", "edges", "main", "report", "all"])
    ap.add_argument("--gain", type=float, default=0.01)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: $SFW_RESULTS or <repo>/results)")
    a = ap.parse_args()
    if a.results_dir:
        os.environ["SFW_RESULTS"] = os.path.abspath(a.results_dir)
    configure(a.gain, a.quick)
    envs = list(ENVS)
    stages = ["untrained", "tune", "pilot", "edges", "main"] if a.stage == "all" else [a.stage]
    try:
        for st in stages:
            print("==== stage %s (gain %g) ====" % (st, a.gain), flush=True)
            if st == "untrained":
                jobs = untrained_jobs()
                R.launch(jobs, a.workers)
                check_done(jobs, st)
                print(untrained_report())
            elif st == "tune":
                jobs = R.tune_jobs(envs) + R.adamw_tune_jobs(envs)
                R.launch(jobs, a.workers)
                check_done(jobs, st)
            elif st == "pilot":
                jobs = pilot_jobs()
                R.launch(jobs, a.workers)
                check_done(jobs, st)
            elif st == "edges":
                for i in range(R.EDGE_ROUNDS):
                    jobs = R.edge_jobs(envs, "exp_tune")
                    R.launch(jobs, a.workers)
                    check_done(jobs, "edges round %d" % (i + 1))
            elif st == "main":
                jobs = R.main_jobs(envs)
                R.launch(jobs, a.workers)
                check_done(jobs, st)
                print(R.main_report(envs, "exp_main", "main.md"))
            elif st == "report":
                print(untrained_report())
                print(R.main_report(envs, "exp_main", "main.md"))
    except R.Stopped:
        print("stopped on request; run the same command again to continue.", flush=True)


if __name__ == "__main__":
    main()
