"""Pilot: SGFW (V3, FW-Adam l2) with a moving anchor on the 2-D GANs.

    python pilot_recenter.py [--workers 2]     -> results/runs/exp_gan_recenter/
    python pilot_recenter.py report            -> results/experiments/recenter_pilot.md

Every K steps the centre of the ball jumps to the current iterate (fw_recenter=K),
which lifts the locality of the fixed anchor.  K = 0 rows are the fixed-anchor V3
runs of exp_gan_tune (same seeds), for comparison.  Finished runs are skipped.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import run_experiments as rq

ENVS = ("ring8", "grid25")
RADII = (100, 200)
KS = (500, 2000)
REPORT_RADII = (50, 100, 200)
GROUP = "exp_gan_recenter"


def jobs(radii=RADII, ks=KS):
    out = []
    for env in ENVS:
        for seed in rq.TUNE_SEEDS:
            for R in radii:
                for K in ks:
                    tag = dict(variant="V3", lmo="l2", schedule="power", eta1=0.1, radius=R,
                               fw_center=True, fw_recenter=K)
                    out.append(rq.job(env, "fw_adam", seed, GROUP, tag))
    return out


def run(workers: int, radii=RADII, ks=KS):
    todo = [(d, c) for d, c in jobs(radii, ks) if not os.path.exists(os.path.join(d, "summary.json"))]
    print("%d jobs to run" % len(todo), flush=True)

    def one(i_dc):
        i, (d, cmd) = i_dc
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "stdout.txt"), "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=rq.HERE)
        print("  [%d/%d] rc=%d %s" % (i + 1, len(todo), rc, os.path.basename(d)), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, enumerate(todo)))


def report():
    import json
    import glob
    rows = {}
    for group, fixed in ((GROUP, False), ("exp_gan_tune", True)):
        for f in glob.glob(os.path.join(rq.RUNS, group, "*", "summary.json")):
            s = json.load(open(f))
            c = s["config"]
            if c["optimizer"] != "fw_adam" or c["schedule"] != "power" or \
                    c["radius"] not in REPORT_RADII or not c.get("fw_center"):
                continue
            key = (c["dataset"], c["radius"], c.get("fw_recenter", 0))
            rows.setdefault(key, []).append((s.get("modes"), s.get("hq"), s.get("dg"),
                                             s.get("frac_bal")))
    lines = ["# Moving-anchor pilot (V3, power eta1=0.1, seeds 100-102)", "",
             "| env | R | K | modes | hq | dg | per seed (modes, dg) |",
             "|---|---|---|---|---|---|---|"]
    for key in sorted(rows):
        v = rows[key]
        m = np.mean([x[0] or 0 for x in v])
        hq = np.mean([x[1] or 0 for x in v])
        dg = np.nanmean([np.nan if x[2] is None else x[2] for x in v])
        per = ", ".join("(%s, %s)" % (x[0], "-" if x[2] is None else "%.2f" % x[2]) for x in v)
        lines.append("| %s | %g | %s | %.2f | %.2f | %.2f | %s |"
                     % (key[0], key[1], key[2] or "fixed", m, hq, dg, per))
    txt = "\n".join(lines) + "\n"
    path = os.path.join(rq.HERE, "results", "experiments", "recenter_pilot.md")
    open(path, "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="run")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--radii", type=float, nargs="+", default=list(RADII))
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    a = ap.parse_args()
    if a.what == "report":
        report()
    else:
        run(a.workers, [int(r) if r == int(r) else r for r in a.radii], a.ks)
        report()
