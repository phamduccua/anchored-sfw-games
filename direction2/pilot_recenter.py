"""EXPLORATORY pilot (outside the frozen protocol v1): SGFW with a moving anchor on PTTT.

Mirrors benchmark/pilot_recenter.py (2-D GANs): every K actor steps the ball centre jumps
to the current iterate (c <- theta_t, gamma clock not reset).  K = 0 rows are the
fixed-anchor tuning runs of protocol v1 (same seeds 101-103, same 2M budget).

    python direction2/pilot_recenter.py run [--parallel 4]
    python direction2/pilot_recenter.py report      -> direction2_gpu/exploratory/recenter/report.md

Runs, manifest and report live in direction2_gpu/exploratory/recenter/ (never mixed with
the protocol runs).  Only tuning seeds are used; report seeds 31-40 are not touched.
"""

import argparse
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campaign as C  # noqa: E402

XDIR = os.path.join(C.OUT, "exploratory", "recenter")
C.RUNS = os.path.join(XDIR, "runs")
C.MANIFEST = os.path.join(XDIR, "manifest.csv")
C.PV = "x1"

GAME = "classical_phantom_ttt"
KS = [500, 2000]                       # actor steps between recentring (as in the GAN pilot)
CELLS = [(0.25, 1.0), (1.0, 0.3)]      # common cell selected in v1 + SGFW's own best tuning cell
SEEDS = C.TUNE_SEEDS
STEPS = 2_000_000
METHODS = ["ppo_sgfw"]
# x1b (2026-12-11): matched control -- projected with the same moving anchor, selected cell only
# (projected already collapses to NashConv 2.0 at r = 1 with the fixed anchor).
CONTROL = [("ppo_projected", (0.25, 1.0))]


def jobs(phase=None, cell=None):
    out = []
    for s in SEEDS:
        for r, e in CELLS:
            for k in KS:
                for m in METHODS + [m for m, c in CONTROL if c == (r, e)]:
                    j = C.job(GAME, m, s, STEPS, [], r, e)
                    rid = j["run_id"].replace(f"_eta{e:g}__", f"_eta{e:g}_rc{k}__")
                    args = list(j["args"])
                    args[args.index("--run-id") + 1] = rid
                    j.update(run_id=rid, args=args + ["--recenter", str(k)])
                    out.append(j)
    return out


def nashconv(run_dir, milestone):
    for f in glob.glob(os.path.join(run_dir, "evals", "*.json")):
        j = json.load(open(f))
        if j.get("milestone") == milestone:
            return j["nashconv"]
    return None


def report():
    rows = ["| method | r | eta1 | K | NashConv @2M per seed (101,102,103) | median | final dist to theta0 / R |",
            "|---|---|---|---|---|---|---|"]
    combos = [(m, c) for c in CELLS for m in METHODS] + CONTROL
    for m, (r, e) in combos:
        for k in [0] + KS:
            vals, dists = [], []
            for s in SEEDS:
                if k == 0:
                    d = os.path.join(C.OUT, "runs", f"pttt__{m}__ctheta0_r{r:g}_eta{e:g}__s{s}__n{STEPS}__v1")
                else:
                    d = os.path.join(C.RUNS, f"pttt__{m}__ctheta0_r{r:g}_eta{e:g}_rc{k}__s{s}__n{STEPS}__x1")
                vals.append(nashconv(d, STEPS))
                try:
                    import csv
                    last = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))[-1]
                    dist = float(last.get("dist_to_theta0") or last["dist_to_centre"])
                    dists.append(f"{dist / float(last['R']):.2f}")
                except (OSError, IndexError, KeyError, ValueError):
                    dists.append("-")
            ok = [v for v in vals if v is not None]
            med = f"{st.median(ok):.3f}" if len(ok) == len(vals) else "pending"
            rows.append(f"| {m.replace('ppo_', '')} | {r:g} | {e:g} | {'fixed' if k == 0 else k} | "
                        f"{', '.join('-' if v is None else f'{v:.3f}' for v in vals)} | {med} | {', '.join(dists)} |")
    txt = ("# Moving-anchor pilot on PTTT (EXPLORATORY, outside protocol v1)\n\n"
           "SGFW and (control) projected, c <- theta_t every K actor steps (gamma clock not reset); seeds 101-103 (tuning seeds), "
           "2M env steps, exact NashConv (uniform = 1.578). K = fixed rows are the v1 tuning runs.\n\n"
           + "\n".join(rows) + "\n")
    os.makedirs(XDIR, exist_ok=True)
    open(os.path.join(XDIR, "report.md"), "w").write(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "report":
        return report()
    C.phase_jobs = jobs
    ok = C.run_phase("pttt_recenter_pilot", None, a.parallel, 2, None, None)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
