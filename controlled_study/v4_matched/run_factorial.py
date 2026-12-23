"""Pre-specified matched anchor x update study on the one-shot A_beta games.

Primary contrast: gain=0.01, beta in {1,2,5}, R=2, gamma_t=1/(t+1).
Sensitivity: gain=2, R in {0.5,5}, and gamma_t=1/t.
For each cell and seed 21..30, compare FW to projected normalized Adam with the
same Adam direction, radius, centre, and gamma sequence. There is no tuning.
The initial weights are identical before each method's required projection.
Post-projection NashConv is recorded to expose the initial-projection effect.

Results are append-only and resumable. This script does not change source code.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
V2 = HERE.parent / "v2_controlled"     # matrix_anchor.py
V3 = HERE.parent / "v3_component"      # matrix_anchor_v3.py
# the v3 and v2 study modules, and the repository root for the `optimizers` package
sys.path[:0] = [str(V3), str(V2), str(REPO)]
import matrix_anchor as M  # noqa: E402
from matrix_anchor_v3 import AnchoredAdam, _project  # noqa: E402

# results folder: --results-dir, $SFW_RESULTS or <repo>/results
RESULTS = Path(os.environ.get("SFW_RESULTS") or REPO / "results")
OUT = RESULTS / "Factorial_v4" / "factorial_runs.jsonl"
BETAS = (1.0, 2.0, 5.0)
GAINS = (0.01, 2.0)
RADII = (0.5, 2.0, 5.0)
SCHEDULES = ("shifted", "harmonic")
CENTRES = ("0", "theta0")
UPDATES = ("fw", "projected")
SEEDS = tuple(range(21, 31))
STEPS = 2000


def job_key(j):
    return json.dumps(j, separators=(",", ":"))


def _gamma(t, schedule):
    return 1.0 / (t + 1) if schedule == "shifted" else 1.0 / t


def run_one(job):
    beta, gain, radius, schedule, centre, update, seed = job
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    A = M.payoff(beta)
    At = torch.as_tensor(A, dtype=torch.float32)
    x0 = torch.as_tensor(np.random.default_rng(12345).standard_normal(M.D_IN) / math.sqrt(M.D_IN), dtype=torch.float32)
    nets = [M.Policy(gain) for _ in range(2)]
    theta0 = [[p.detach().clone() for p in net.parameters()] for net in nets]

    def policies():
        with torch.no_grad():
            return [net(x0).double().numpy() for net in nets]

    def nashconv():
        p = policies()
        if not all(np.all(np.isfinite(q)) for q in p):
            return float("nan")
        return M.nashconv(p[0], p[1], A)

    pre = nashconv()
    groups = [{"params": list(net.parameters())} for net in nets]
    opt = AnchoredAdam(groups, radius, "harmonic", normalize=True,
                       decay="coupled" if update == "fw" else "none",
                       centre=centre, project_R=radius)
    opt.sched = lambda t: _gamma(t, schedule)
    post = nashconv()
    curve = {"0": post}
    t_start = time.time()
    diverged = False
    for k in range(1, STEPS + 1):
        pi = [net(x0) for net in nets]
        pn = [p.detach().double().numpy() for p in pi]
        if not all(np.all(np.isfinite(q)) for q in pn):
            diverged = True
            break
        pn = [np.clip(p, 0, None) / np.clip(p, 0, None).sum() for p in pn]
        a1 = rng.choice(3, size=M.B_SAMPLES, p=pn[0])
        a2 = rng.choice(3, size=M.B_SAMPLES, p=pn[1])
        e1 = torch.as_tensor(np.bincount(a1, minlength=3) / M.B_SAMPLES, dtype=torch.float32)
        e2 = torch.as_tensor(np.bincount(a2, minlength=3) / M.B_SAMPLES, dtype=torch.float32)
        loss = -(pi[0] @ At @ e2) + (e1 @ At @ pi[1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if update == "projected":
            _project(nets, theta0, centre, radius)
        if k in (1, 10, 100, 500, STEPS):
            curve[str(k)] = nashconv()
            if not math.isfinite(curve[str(k)]):
                diverged = True
                break
    final = nashconv() if not diverged else float("nan")
    return {"key": job_key(job), "beta": beta, "gain": gain, "radius": radius,
            "schedule": schedule, "centre": centre, "update": update, "seed": seed,
            "nashconv_pre": pre, "nashconv_post_projection": post,
            "nashconv_final": final, "curve": curve, "diverged": diverged,
            "time_s": time.time() - t_start}


def all_jobs():
    return list(itertools.product(BETAS, GAINS, RADII, SCHEDULES, CENTRES, UPDATES, SEEDS))


def completed():
    if not OUT.exists():
        return set()
    done = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done.add(r["key"])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--primary-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: $SFW_RESULTS or <repo>/results)")
    args = ap.parse_args()
    global OUT
    if args.results_dir:
        OUT = Path(args.results_dir).resolve() / "Factorial_v4" / "factorial_runs.jsonl"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    jobs = all_jobs()
    if args.primary_only:
        jobs = [j for j in jobs if j[1] == 0.01 and j[2] == 2.0 and j[3] == "shifted"]
    if args.smoke:
        jobs = jobs[:2]
    done = completed()
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"factorial: {len(jobs)} jobs; {len(done)} existing; {len(todo)} to run", flush=True)
    if not todo:
        return
    with Pool(args.workers) as pool, OUT.open("a", encoding="utf-8") as f:
        for i, result in enumerate(pool.imap_unordered(run_one, todo, chunksize=1), 1):
            f.write(json.dumps(result, allow_nan=False) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
