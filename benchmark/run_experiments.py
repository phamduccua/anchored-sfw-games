"""Main experimental protocol: the SGFW optimizer for neural nets in games.

Stages (each skips runs whose summary.json exists, so it can resume):

    python run_experiments.py all            # EVERYTHING left, in order; resumable (see launch)
    python run_experiments.py stop [--now]   # soft stop (or kill now); rerun `all` to continue
    python run_experiments.py pilot          # week 2: choose the main variant, on TUNING seeds
    python run_experiments.py pilot_extra    # grid edges + V1 with slower rho_k (V1b, V1c)
    python run_experiments.py pilot_report   # table of the pilot -> results/experiments/pilot.md
    python run_experiments.py pilot_decide   # selection rule -> results/experiments/decision.md
    python run_experiments.py tune           # weeks 3-5: baselines x lr (+ MMD), tuning seeds;
                                    #   SGFW pilot on simple_tag
    python run_experiments.py main           # every method at its tuned config x seeds 1..10
    python run_experiments.py main_report    # IQM, bootstrap CI, P(improvement) -> results/experiments/main.md
    python run_experiments.py gan_tune [--envs ring8 grid25 | --envs mnist fashion --workers 1]
    python run_experiments.py gan_main [...]  # -> results/experiments/gan.md

PILOT.  Runs on the tuning seeds 100-102 only, so that the
report seeds 1..10 stay untouched by every choice made here.

    V0  fw       l2        no estimator                     (Hough's scheme, control)
    V1  fw       l2        two time-scale average  rho_k = k^-2/3
    V2  fw       linf      two time-scale average           (Lion-like oracle)
    V3  fw_adam  l2        Adam preconditioner              (FW-Adam, no theory)
    V4  fw       spectral  two time-scale average           (Muon-like oracle)
  x  centre in {0, theta_0}  x  schedule in {mlogm, harmonic}  x  3 radii per geometry
  +  Adam at its tuned lr (MPE / rps) or a 4-point lr grid (poker), as a reference.

Environments: rps, biased_rps, simple_spread (mappo.py, 200k env steps) and
kuhn, leduc (poker.py, 8000 optimizer steps, exact NashConv).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# benchmark/ for the sibling modules, the repository root for the `optimizers` package
sys.path[:0] = [HERE, os.path.dirname(HERE)]

RUNS = os.path.join(HERE, "results", "runs")
OUT = os.path.join(HERE, "results", "experiments")
TUNE_SEEDS = (100, 101, 102)

# ---- interruptible launcher ---------------------------------------------------
# Laptop-friendly: stop any time, resume later without redoing finished runs.
#   * a run counts as done once its summary.json exists; every stage skips done runs,
#     so re-running the same command continues where it stopped;
#   * soft stop:  python run_experiments.py stop        (creates results/experiments/STOP: running jobs
#     finish, no new job starts, the chain exits after them)
#   * hard stop:  python run_experiments.py stop --now  (kills the whole process tree; the
#     interrupted runs have no summary.json and are redone from their start), or Ctrl-C
#     in the terminal running the chain.
STOP_FILE = os.path.join(OUT, "STOP")
PID_FILE = os.path.join(OUT, "RUNNING.pid")


class Stopped(Exception):
    pass


def stop_requested() -> bool:
    return os.path.exists(STOP_FILE)


def launch(jobs: List[Tuple[str, List[str]]], workers: int) -> None:
    import subprocess
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    todo = [(d, c) for d, c in jobs if not os.path.exists(os.path.join(d, "summary.json"))]
    print("%d jobs, %d already done, %d to run on %d workers"
          % (len(jobs), len(jobs) - len(todo), len(todo), workers), flush=True)
    if not todo or stop_requested():
        if stop_requested():
            raise Stopped()
        return
    t0 = time.time()
    procs, lock = set(), threading.Lock()

    def _one(dc):
        d, c = dc
        if stop_requested():
            return d, None
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "stdout.txt"), "w") as fh:
            p = subprocess.Popen(c, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
            with lock:
                procs.add(p)
            rc = p.wait()
            with lock:
                procs.discard(p)
        return d, rc

    done = ran = 0
    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        for fut in as_completed([ex.submit(_one, j) for j in todo]):
            d, rc = fut.result()
            done += 1
            if rc is None:
                continue
            ran += 1
            el = time.time() - t0
            print("  [%d/%d] rc=%d %s  (%.0fs elapsed, ~%.0fs left)"
                  % (done, len(todo), rc, os.path.basename(d), el,
                     el / ran * (len(todo) - done)), flush=True)
    except KeyboardInterrupt:
        print("interrupted: killing %d running jobs (they will be redone)" % len(procs),
              flush=True)
        with lock:
            for p in list(procs):
                p.kill()
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    if stop_requested():
        raise Stopped()


def stop(now: bool) -> None:
    os.makedirs(OUT, exist_ok=True)
    open(STOP_FILE, "w").close()
    print("STOP file written: no new job will start.")
    if now and os.path.exists(PID_FILE):
        pid = open(PID_FILE).read().strip()
        import subprocess
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", pid])
        else:
            subprocess.run(["pkill", "-TERM", "-P", pid])
            subprocess.run(["kill", "-TERM", pid])
        os.remove(PID_FILE)                 # the killed process cannot remove it itself
        print("killed process tree of pid %s; interrupted runs will be redone." % pid)


def extend_edges(envs, group: str, workers: int) -> None:
    for _ in range(EDGE_ROUNDS):
        jobs = edge_jobs(envs, group)
        if not jobs:
            return
        launch(jobs, workers)


def chain_gpu(workers: int = 1) -> None:
    """Image GANs (MNIST, Fashion-MNIST) on the GPU, in parallel with the CPU chain.  Run as
    python -c "import run_experiments; run_experiments.chain_gpu()"   (no PID file: the soft stop of
    `run_experiments.py stop` still applies, the hard stop does not)."""
    try:
        print("\n==== gan_tune (images, GPU) ====", flush=True)
        launch(gan_tune_jobs(GANIMG_ENVS), workers)
        print("\n==== grid edges (images) ====", flush=True)
        extend_edges(GANIMG_ENVS, "exp_gan_tune", workers)
        print("\n==== gan_main (images) ====", flush=True)
        launch(main_jobs(GANIMG_ENVS, gan=True), workers)
        main_report(list(GANIMG_ENVS), "exp_gan_main", "gan_img.md")
        print("\nall done: results/experiments/gan_img.md", flush=True)
    except Stopped:
        print("stopped (STOP file); rerun to continue", flush=True)


def chain(workers: int) -> None:
    """Every experiment after the pilot, in order; resumable at run granularity."""
    steps = [
        ("tune  (5 MARL envs)", lambda: launch(tune_jobs(MAIN_ENVS), workers)),
        ("grid edges (5 MARL envs)", lambda: extend_edges(MAIN_ENVS, "exp_tune", workers)),
        ("gan_tune (2D)", lambda: launch(gan_tune_jobs(GAN2D_ENVS), workers)),
        ("ma_tune (moving anchor: leduc, spread, 2D GAN)",
         lambda: launch(ma_tune_jobs(), workers)),
        ("main  (5 MARL envs, + V3MA)", lambda: launch(main_jobs(MAIN_ENVS), workers)),
        ("grid edges (2D GAN)", lambda: extend_edges(GAN2D_ENVS, "exp_gan_tune", workers)),
        ("gan_main (2D)", lambda: launch(main_jobs(GAN2D_ENVS, gan=True), workers)),
        ("tune  (simple_tag)", lambda: launch(tune_jobs(LATE_ENVS), workers)),
        ("grid edges (simple_tag)", lambda: extend_edges(LATE_ENVS, "exp_tune", workers)),
        ("ma_tune (moving anchor: simple_tag)",
         lambda: launch(ma_tune_jobs(list(LATE_ENVS)), workers)),
        ("main  (simple_tag)", lambda: launch(main_jobs(LATE_ENVS), workers)),
        ("sensitivity: last-layer init gain (rps, biased_rps)",
         lambda: launch(sens_jobs(), workers)),
        # image GANs: chain_gpu(), run in parallel (10/10/2026)
    ]
    for name, fn in steps:
        print("\n==== %s ====" % name, flush=True)
        fn()
        if name.startswith("main  (5"):          # refresh the MARL report as soon as it can
            main_report(list(MAIN_ENVS))
    main_report(list(MAIN_ENVS + LATE_ENVS))
    main_report(list(GAN2D_ENVS), "exp_gan_main", "gan.md")
    sens_report()
    print("\nall done: results/experiments/main.md, results/experiments/gan.md", flush=True)
MAPPO_ENVS = ("rps", "biased_rps", "simple_spread")
POKER_ENVS = ("kuhn", "leduc")
ENV_FLAGS = {"rps": {"actor_out_std": 2.0}, "biased_rps": {"actor_out_std": 2.0},
             "leduc": {"batch_deals": 8}, "kuhn": {"batch_deals": 2}}
# Adam lr tuned in the earlier protocol (results/runs/tune, seed 100)
ADAM_LR = {"rps": 3e-3, "biased_rps": 3e-3, "simple_spread": 3e-3}
POKER_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
RADII = {"l2": (5.0, 20.0, 50.0), "linf": (0.1, 0.3, 1.0), "spectral": (1.0, 3.0, 10.0)}
VARIANTS = {   # name -> (optimizer, lmo, extra flags)
    "V0": ("fw", "l2", {}),
    "V1": ("fw", "l2", {"fw_momentum": 1.0, "fw_rho_pow": 2 / 3}),
    "V2": ("fw", "linf", {"fw_momentum": 1.0, "fw_rho_pow": 2 / 3}),
    "V3": ("fw_adam", "l2", {}),
    "V4": ("fw", "spectral", {"fw_momentum": 1.0, "fw_rho_pow": 2 / 3}),
}
# pilot_extra: V1 with slower-decaying rho_k (is V1 weak only because rho -> 0 too fast?)
EXTRA_VARIANTS = {
    "V1b": ("fw", "l2", {"fw_momentum": 1.0, "fw_rho_pow": 1 / 2}),
    "V1c": ("fw", "l2", {"fw_momentum": 1.0, "fw_rho_pow": 1 / 3}),
}
ALL_VARIANTS = dict(VARIANTS, **EXTRA_VARIANTS)
# moving anchor (fw_recenter = K > 0): the centre of the ball jumps to theta every K steps.
# Added 9/10/2026 after the GAN pilot (results/experiments/recenter_pilot.md); tuned on MA_ENVS only.
MA_VARIANTS = {"V3MA": ("fw_adam", "l2", {})}
ALL_VARIANTS.update(MA_VARIANTS)
MA_ENVS = ("leduc", "simple_spread", "ring8", "grid25", "simple_tag",   # simple_tag added 12/10/2026
           "kuhn", "rps", "biased_rps")   # added 12/10/2026 so that the main table has no gap
MA_GRID = {   # env kind -> (schedules, radii, K)
    "marl": ((("mlogm", {}), ("harmonic", {})), (5.0, 20.0, 50.0), (500, 2000)),
    "gan": ((("power", {"eta1": 0.1}),), (25.0, 50.0, 100.0), (1000, 2000, 5000)),
}


# ---- main protocol (weeks 3-5, E2 + E3) ------------------------------------
# Variants carried into the main runs, fixed by the pilot:
# the main optimizer, Hough's plain scheme as control, and the version with theory.
MAIN_VARIANTS = ("V3", "V0", "V2")   # decided 9/10/2026 by pilot_decide (results/experiments/decision.md)


def main_variants(env: str) -> Tuple[str, ...]:
    if env in ("mnist", "fashion"):                  # trimmed image grid: V3 and V3MA only
        return ("V3",) + tuple(MA_VARIANTS)
    return MAIN_VARIANTS + (tuple(MA_VARIANTS) if env in MA_ENVS else ())
# simple_tag runs LAST (after the GAN stages): `tune --envs simple_tag`, `main --envs simple_tag`
MAIN_ENVS = POKER_ENVS + MAPPO_ENVS
LATE_ENVS = ("simple_tag",)
REPORT_SEEDS = tuple(range(1, 11))
SGD_LRS = (0.01, 0.03, 0.1, 0.3, 1.0)
ADAM_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
ADAM_LRS_POKER = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
# poker grids are lower: the first tuning pass found every SGD/Lion/Muon optimum at the lower
# edge of the MPE grids (Kuhn, 9/10/2026)
SGD_LRS_POKER = (1e-3, 3e-3) + SGD_LRS
BASELINES = {                      # name -> (lr grid MPE, lr grid poker)
    "gda": (SGD_LRS, SGD_LRS_POKER), "pgd": (SGD_LRS, SGD_LRS_POKER),
    "la_gda": (SGD_LRS, SGD_LRS_POKER),
    "adam": (ADAM_LRS, ADAM_LRS_POKER), "oadam": (ADAM_LRS, ADAM_LRS_POKER),
    "eadam": (ADAM_LRS, ADAM_LRS_POKER), "la_adam": (ADAM_LRS, ADAM_LRS_POKER),
    "lion": ((1e-5, 3e-5, 1e-4, 3e-4, 1e-3), (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)),
    "muon": ((3e-3, 1e-2, 2e-2, 5e-2), (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 5e-2)),
}
PGD_RADII = (5.0, 20.0)          # tuned with lr, so that the constraint can bind
# AdamW (added 12/10/2026): does a pull towards 0 alone explain the SGFW win on the matrix
# games, whose ball is centred at 0?  ~8000 actor updates, so lr*wd*8000 spans weak to full decay.
ADAMW_ENVS = ("rps", "biased_rps")
ADAMW_GRID = [(lr, wd) for lr in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3) for wd in (0.1, 1.0, 10.0, 100.0)]
MMD_GRID = [(lr, al) for lr in (3e-5, 1e-4, 1e-3) for al in (0.01, 0.05, 0.2)]   # poker only
LR_LADDER = sorted({round(m * 10.0 ** e, 12) for e in range(-8, 1) for m in (1, 2, 3, 5)})
EDGE_ROUNDS = 3


def edge_jobs(envs, group: str = "exp_tune") -> List[Tuple[str, List[str]]]:
    """One more lr beyond the edge for every baseline whose best lr sits on the edge of
    what has been tried (same mmd_alpha / PGD radius).  Run repeatedly (EDGE_ROUNDS)."""
    jobs = []
    runs = load(group)
    for env in envs:
        best = best_baseline_tags(env, group)
        for name, tag in best.items():
            tried = set()
            for r in runs:
                if not r["_dir"].startswith(env + "__"):
                    continue
                c = r["config"]
                n = "mmd" if c.get("mmd_alpha", 0) else c["optimizer"]
                if n != name or c["optimizer"] in ("fw", "fw_adam"):
                    continue
                if name == "pgd" and float(c["radius"]) != tag["radius"]:
                    continue
                if name == "mmd" and float(c["mmd_alpha"]) != tag["mmd_alpha"]:
                    continue
                tried.add(round(float(c["lr"]), 12))
            lr = round(tag["lr"], 12)
            new = None
            lad = [x for x in LR_LADDER if x not in tried]
            if lr <= min(tried):
                lo = [x for x in lad if x < lr]
                new = lo[-1] if lo else None
            elif lr >= max(tried):
                hi = [x for x in lad if x > lr]
                new = hi[0] if hi else None
            if new is None:
                continue
            for seed in TUNE_SEEDS:
                t2 = dict(tag, lr=new)
                jobs.append(job(env, "adam" if name == "mmd" else name, seed, group, t2))
    return jobs


# ---- GAN protocol (weeks 4-7, E4) ------------------------------------------
GAN2D_ENVS = ("ring8", "grid25")              # CPU, 20k steps
GANIMG_ENVS = ("mnist",)                       # GPU, one run at a time (Fashion dropped 10/10/2026)
GAN_STEPS = {"ring8": 20000, "grid25": 20000, "mnist": 10000, "fashion": 10000}
GAN_BASELINES = {
    "adam": (1e-4, 3e-4, 1e-3), "oadam": (1e-4, 3e-4, 1e-3), "eadam": (1e-4, 3e-4, 1e-3),
    "la_adam": (1e-4, 3e-4, 1e-3), "gda": (0.01, 0.03, 0.1),
    "lion": (1e-5, 3e-5, 1e-4), "muon": (3e-3, 1e-2, 2e-2),
}
# SGFW grid for GANs (pilot 9/10/2026, ring8): the MARL radii keep G next to theta_0 (the
# iterate is an average of LMO vertices; with an incoherent operator it moves ~R sqrt(gamma)),
# so every run collapsed.  Working region: ball centred at theta_0 (centre 0 degenerates both
# nets), R ~ 50-300, slowly decaying gamma (power, eta1 = 0.1); R >= 500 diverges.
GAN_RADII = {"l2": (50.0, 100.0, 200.0, 300.0), "linf": (0.3, 0.5, 1.0, 2.0),
             "spectral": (10.0, 30.0, 100.0, 300.0)}
GAN_SCHEDULES = (("power", {"eta1": 0.1}), ("harmonic", {}))
# Image GANs, trimmed grid (10/10/2026, GPU budget ~13 h): the 2-D results drop V0, V2 and the
# harmonic schedule; R scaled up for the larger conv nets (||theta_0(ConvG)|| ~ 49 vs ~ 12 in 2-D).
GAN_IMG_V3_RADII = (100.0, 300.0, 1000.0)
GAN_IMG_MA = ((50.0, 1000), (100.0, 1000), (100.0, 2500))      # (R, K), 10k steps
GAN_MAIN_FLAGS = {"log_every": 100, "bal_every": 1000}   # balance over time (gan.py)
GAN_REPORT_SEEDS = {"ring8": tuple(range(1, 11)), "grid25": tuple(range(1, 11)),
                    "mnist": (1, 2, 3), "fashion": tuple(range(1, 6))}


def metric(env: str) -> str:
    return {"simple_spread": "eval_return_stochastic", "simple_tag": "tag_score",
            "ring8": "modes_hq", "grid25": "modes_hq",
            "mnist": "neg_fd", "fashion": "neg_fd"}.get(env, "neg_nashconv")


_GAN_BAL = ("dg", "dg_d", "dg_g", "d_real", "d_fake", "t_bal", "frac_bal", "dg_late_std")
BALANCE_METRICS = {"simple_tag": ("exploitability", "br_gain_pred", "br_gain_prey",
                                  "sp_pred", "sp_prey"),
                   "ring8": _GAN_BAL, "grid25": _GAN_BAL, "mnist": _GAN_BAL, "fashion": _GAN_BAL}
_GAN_DOC = ("dg = duality gap max_D' M(G,D') - min_G' M(G',D) (0 at equilibrium, lower is "
            "better); dg_d / dg_g = how far D / G is from a best response; d_real, d_fake = "
            "mean sigmoid(D) on real / generated samples (both 0.5 at equilibrium); over time "
            "(dg every 1000 steps, short best responses): t_bal = first step after which dg "
            "stays below 0.5, frac_bal = fraction of checkpoints with dg < 0.5, dg_late_std = "
            "std of dg over the second half (main runs only).")
BALANCE_DOC = {"simple_tag": "exploitability = best-response gain of the predators + of the "
                             "prey against the other team frozen (approximate NashConv, lower is "
                             "better); sp_pred / sp_prey = self-play returns of the two teams.",
               "ring8": _GAN_DOC, "grid25": _GAN_DOC, "mnist": _GAN_DOC, "fashion": _GAN_DOC}


def _fmt(v) -> str:
    return ("%g" % v) if isinstance(v, float) else str(v)


def job(env: str, opt: str, seed: int, group: str, tag: Dict) -> Tuple[str, List[str]]:
    name = "%s__%s__%s__s%d" % (env, opt, "_".join("%s%s" % (k, _fmt(v))
                                                  for k, v in sorted(tag.items())) or "default",
                                seed)
    kw = dict(ENV_FLAGS.get(env, {}), **tag)
    if env in POKER_ENVS:
        cmd = [sys.executable, os.path.join(HERE, "poker.py"), "--game", env,
               "--steps", "8000"]
    elif env in GAN_STEPS:
        cmd = [sys.executable, os.path.join(HERE, "gan.py"), "--dataset", env,
               "--steps", str(GAN_STEPS[env])]
    else:
        cmd = [sys.executable, os.path.join(HERE, "mappo.py"), "--env-id", env,
               "--total-timesteps", "200000"]
    cmd += ["--optimizer", opt, "--seed", str(seed), "--run-name", name,
            "--out-dir", os.path.join(RUNS, group)]
    for k, v in kw.items():
        if k == "variant":
            continue
        if isinstance(v, bool):
            if v:
                cmd.append("--%s" % k.replace("_", "-"))
        else:
            cmd += ["--%s" % k.replace("_", "-"), str(v)]
    return os.path.join(RUNS, group, name), cmd


def pilot_jobs(envs) -> List[Tuple[str, List[str]]]:
    jobs = []
    for env in envs:
        for seed in TUNE_SEEDS:
            for vname, (opt, lmo, extra) in VARIANTS.items():
                for center in (False, True):
                    for sch in ("mlogm", "harmonic"):
                        for R in RADII[lmo]:
                            tag = dict(extra, variant=vname, lmo=lmo, schedule=sch,
                                       radius=R, fw_center=center)
                            jobs.append(job(env, opt, seed, "exp_pilot", tag))
            lrs = POKER_LRS if env in POKER_ENVS else (ADAM_LR[env],)
            for lr in lrs:
                jobs.append(job(env, "adam", seed, "exp_pilot", {"variant": "adam", "lr": lr}))
    return jobs


def pilot_extra_jobs() -> List[Tuple[str, List[str]]]:
    """Grid extensions where the pilot optimum sat on the edge, plus V1b/V1c."""
    jobs = []
    for seed in TUNE_SEEDS:
        for env in POKER_ENVS:                       # Adam best at lr=1e-4 (lower edge)
            for lr in (1e-5, 3e-5):
                jobs.append(job(env, "adam", seed, "exp_pilot", {"variant": "adam", "lr": lr}))
        for vname in ("V0", "V3"):                   # spread: best at R=50 (upper edge)
            opt, lmo, extra = VARIANTS[vname]
            for center in (False, True):
                for sch in ("mlogm", "harmonic"):
                    for R in (100.0, 200.0):
                        tag = dict(extra, variant=vname, lmo=lmo, schedule=sch,
                                   radius=R, fw_center=center)
                        jobs.append(job("simple_spread", opt, seed, "exp_pilot", tag))
        for env in POKER_ENVS + MAPPO_ENVS:          # V1 with slower rho_k, centre 0
            for vname, (opt, lmo, extra) in EXTRA_VARIANTS.items():
                for sch in ("mlogm", "harmonic"):
                    for R in (5.0, 20.0):
                        tag = dict(extra, variant=vname, lmo=lmo, schedule=sch,
                                   radius=R, fw_center=False)
                        jobs.append(job(env, opt, seed, "exp_pilot", tag))
    return jobs


def load(group: str) -> List[dict]:
    out = []
    for f in glob.glob(os.path.join(RUNS, group, "*", "summary.json")):
        with open(f) as fh:
            s = json.load(fh)
        s["_dir"] = os.path.basename(os.path.dirname(f))
        out.append(s)
    return out


def _val(r: dict, m: str) -> float:
    if m == "modes_hq":          # modes covered, ties broken by the high-quality fraction
        mo, hq = r.get("modes"), r.get("hq")
        return float(mo) + float(hq) if mo is not None and hq is not None and             np.isfinite(hq) else float("nan")
    v = r.get(m)
    return float(v) if v is not None and np.isfinite(v) else float("nan")


def _variant_of(c: dict):
    for k, (opt, lmo, extra) in ALL_VARIANTS.items():
        if c["optimizer"] == opt and c.get("lmo") == lmo and \
                abs(c.get("fw_momentum", 0) - extra.get("fw_momentum", 0)) < 1e-9 and \
                abs(c.get("fw_rho_pow", 0) - extra.get("fw_rho_pow", 0)) < 1e-6 and \
                (int(c.get("fw_recenter", 0) or 0) > 0) == (k in MA_VARIANTS):
            return k
    return None


def best_variant_tag(env: str, vname: str, group: str = "exp_pilot") -> Dict:
    """Best pilot configuration (median over the tuning seeds) of an SGFW variant."""
    m = metric(env)
    cfgs: Dict[Tuple, List[float]] = {}
    for r in load(group):
        c = r["config"]
        if not r["_dir"].startswith(env + "__") or c["optimizer"] not in ("fw", "fw_adam"):
            continue
        if _variant_of(c) != vname:
            continue
        key = (bool(c.get("fw_center", False)), c["schedule"], float(c["radius"]),
               float(c.get("eta1", 1.0)), int(c.get("fw_recenter", 0) or 0))
        cfgs.setdefault(key, []).append(_val(r, m))
    if not cfgs:
        raise RuntimeError("no pilot runs of %s on %s" % (vname, env))
    (center, sch, R, eta1, K), _ = max(cfgs.items(),
                                    key=lambda kv: np.nan_to_num(np.median(kv[1]), nan=-1e9))
    opt, lmo, extra = ALL_VARIANTS[vname]
    tag = dict(extra, variant=vname, lmo=lmo, schedule=sch, radius=R, fw_center=center)
    if eta1 != 1.0:                         # only the GAN grid varies eta1 (run names unchanged)
        tag["eta1"] = eta1
    if K > 0:
        tag["fw_recenter"] = K
    return tag


def ma_tune_jobs(envs=None) -> List[Tuple[str, List[str]]]:
    """Moving-anchor SGFW (MA_VARIANTS) on the tuning seeds: centred ball, grid MA_GRID.
    MARL envs -> exp_pilot (as the other SGFW variants), GANs -> exp_gan_tune."""
    jobs = []
    for env in (envs or MA_ENVS):
        gan = env in GAN_STEPS
        schedules, radii, ks = MA_GRID["gan" if gan else "marl"]
        for seed in TUNE_SEEDS:
            for vname, (opt, lmo, extra) in MA_VARIANTS.items():
                for sch, sflags in schedules:
                    for R in radii:
                        for K in ks:
                            tag = dict(extra, variant=vname, lmo=lmo, schedule=sch, radius=R,
                                       fw_center=True, fw_recenter=K, **sflags)
                            jobs.append(job(env, opt, seed,
                                            "exp_gan_tune" if gan else "exp_pilot", tag))
    return jobs


THEORY_VARIANTS = ("V1", "V1b", "V1c", "V2", "V4")   # C1(a): covered by Theorem 1


def pilot_decide(envs) -> str:
    """Prefer a variant WITH theory if it is within one std of the best.

    Per env, each variant is represented by its best configuration (median over the tuning
    seeds, both centres).  A variant is "competitive" on an env if its median is at least
    best_median - max(std_best, std_variant).  The main optimizer is the variant competitive on
    most envs (ties: better mean rank); a theory variant wins if it is competitive on at least
    as many envs as the best variant without theory.
    """
    runs = load("exp_pilot")
    names = list(ALL_VARIANTS)
    stats: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for env in envs:
        m = metric(env)
        cfgs: Dict[Tuple, List[float]] = {}
        for r in runs:
            c = r["config"]
            if not r["_dir"].startswith(env + "__") or c["optimizer"] not in ("fw", "fw_adam"):
                continue
            v = _variant_of(c)
            if v is None:
                continue
            key = (v, bool(c.get("fw_center", False)), c["schedule"], float(c["radius"]))
            cfgs.setdefault(key, []).append(_val(r, m))
        best: Dict[str, Tuple[float, float]] = {}
        for (v, *_), vs in cfgs.items():
            x = np.array(vs, dtype=float)
            med = float(np.nan_to_num(np.median(x), nan=-1e9))
            if v not in best or med > best[v][0]:
                best[v] = (med, float(np.nanstd(x)))
        stats[env] = best
    comp: Dict[str, int] = {v: 0 for v in names}
    ranks: Dict[str, List[int]] = {v: [] for v in names}
    lines = ["# Variant decision\n",
             "Cell: median of the best configuration (std over seeds); * = within one std of "
             "the best variant on that env.\n",
             "| variant | theory | " + " | ".join(envs) + " | competitive | mean rank |",
             "|---|---|" + "---|" * len(envs) + "---|---|"]
    for env in envs:
        b = stats[env]
        top = max(b, key=lambda v: b[v][0])
        order = sorted(b, key=lambda v: -b[v][0])
        for v in b:
            ranks[v].append(order.index(v) + 1)
            if b[v][0] >= b[top][0] - max(b[top][1], b[v][1]):
                comp[v] += 1
    for v in names:
        cells = []
        for env in envs:
            b = stats[env]
            if v not in b:
                cells.append("-")
                continue
            top = max(b, key=lambda u: b[u][0])
            star = "*" if b[v][0] >= b[top][0] - max(b[top][1], b[v][1]) else ""
            cells.append("%.3f (%.3f)%s" % (b[v][0], b[v][1], star))
        mr = float(np.mean(ranks[v])) if ranks[v] else float("nan")
        lines.append("| %s | %s | %s | %d/%d | %.1f |" % (
            v, "yes" if v in THEORY_VARIANTS else "no", " | ".join(cells), comp[v],
            len(envs), mr))
    key = lambda v: (comp[v], -np.mean(ranks[v]) if ranks[v] else -99)
    present = [v for v in names if ranks[v]]
    best_any = max(present, key=key)
    best_th = max([v for v in present if v in THEORY_VARIANTS], key=key)
    best_no = max([v for v in present if v not in THEORY_VARIANTS], key=key)
    main = best_th if comp[best_th] >= comp[best_no] else best_no
    lines += ["", "Most competitive overall: **%s**; best with theory: **%s** (%d envs); "
              "best without theory: **%s** (%d envs)." % (best_any, best_th, comp[best_th],
                                                       best_no, comp[best_no]),
              "Rule 2.3 -> main optimizer: **%s**; theory variant carried along: **%s**."
              % (main, best_th)]
    txt = "\n".join(lines)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "decision.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


def adamw_tune_jobs(envs=None) -> List[Tuple[str, List[str]]]:
    return [job(env, "adamw", seed, "exp_tune", {"variant": "adamw", "lr": lr, "weight_decay": wd})
            for env in (envs or ADAMW_ENVS) for seed in TUNE_SEEDS for lr, wd in ADAMW_GRID]


def tune_jobs(envs) -> List[Tuple[str, List[str]]]:
    """Baselines x lr grid (+ MMD on poker) on the tuning seeds; SGFW pilot on simple_tag."""
    jobs = []
    for env in envs:
        poker = env in POKER_ENVS
        for seed in TUNE_SEEDS:
            for opt, grids in BASELINES.items():
                for lr in grids[1 if poker else 0]:
                    for R in (PGD_RADII if opt == "pgd" else (None,)):
                        tag = {"variant": opt, "lr": lr}
                        if R is not None:
                            tag.update(radius=R, lmo="l2")
                        jobs.append(job(env, opt, seed, "exp_tune", tag))
            if poker:
                for lr, al in MMD_GRID:
                    jobs.append(job(env, "adam", seed, "exp_tune",
                                    {"variant": "mmd", "lr": lr, "mmd_alpha": al}))
            if env not in POKER_ENVS + MAPPO_ENVS:      # no pilot yet (simple_tag)
                for vname in MAIN_VARIANTS:
                    opt, lmo, extra = ALL_VARIANTS[vname]
                    for center in (False, True):
                        for sch in ("mlogm", "harmonic"):
                            for R in RADII[lmo]:
                                tag = dict(extra, variant=vname, lmo=lmo, schedule=sch,
                                           radius=R, fw_center=center)
                                jobs.append(job(env, opt, seed, "exp_pilot", tag))
    return jobs


def best_baseline_tags(env: str, group: str = "exp_tune") -> Dict[str, Dict]:
    """Per baseline (and MMD): the tag of the lr with the best median on the tuning seeds."""
    m = metric(env)
    cfgs: Dict[Tuple, List[float]] = {}
    for r in load(group):
        if not r["_dir"].startswith(env + "__"):
            continue
        c = r["config"]
        if c["optimizer"] in ("fw", "fw_adam"):
            continue
        name = "mmd" if c.get("mmd_alpha", 0) else c["optimizer"]
        key = (name, float(c["lr"]), float(c.get("mmd_alpha", 0) or 0),
               float(c["radius"]) if name == "pgd" else 0.0,
               float(c.get("weight_decay", 0) or 0))
        cfgs.setdefault(key, []).append(_val(r, m))
    best: Dict[str, Tuple[float, Dict]] = {}
    for (name, lr, al, R, wd), vs in cfgs.items():
        med = np.nan_to_num(np.median(vs), nan=-1e9)
        if name not in best or med > best[name][0]:
            tag = {"variant": name, "lr": lr}
            if name == "pgd":
                tag.update(radius=R, lmo="l2")
            if name == "mmd":
                tag["mmd_alpha"] = al
            if name == "adamw":
                tag["weight_decay"] = wd
            best[name] = (med, tag)
    return {k: v[1] for k, v in best.items()}


def main_jobs(envs, gan: bool = False) -> List[Tuple[str, List[str]]]:
    jobs = []
    for env in envs:
        pg, tg = ("exp_gan_tune", "exp_gan_tune") if gan else ("exp_pilot", "exp_tune")
        tags = {v: (ALL_VARIANTS[v][0], best_variant_tag(env, v, pg))
                for v in main_variants(env)}
        for name, tag in best_baseline_tags(env, tg).items():
            tags[name] = ("adam" if name == "mmd" else name, tag)
        for seed in (GAN_REPORT_SEEDS[env] if gan else REPORT_SEEDS):
            for name, (opt, tag) in tags.items():
                if gan:                     # main GAN runs: dense loss log + balance over time
                    tag = dict(tag, **GAN_MAIN_FLAGS)
                    if env in GANIMG_ENVS:  # GPU budget: 5 balance checkpoints in 10k steps
                        tag["bal_every"] = 2000
                jobs.append(job(env, opt, seed, "exp_gan_main" if gan else "exp_main", tag))
    return jobs


def gan_tune_jobs(envs) -> List[Tuple[str, List[str]]]:
    """GAN: baselines x lr and the SGFW variants x (centre, schedule, R), tuning seeds.
    Image GANs use one tuning seed (GPU budget)."""
    jobs = []
    for env in envs:
        for seed in (TUNE_SEEDS if env in GAN2D_ENVS else TUNE_SEEDS[:1]):
            for opt, lrs in GAN_BASELINES.items():
                for lr in lrs:
                    jobs.append(job(env, opt, seed, "exp_gan_tune", {"variant": opt, "lr": lr}))
            if env in GANIMG_ENVS:                   # trimmed image grid
                base = dict(lmo="l2", schedule="power", eta1=0.1, fw_center=True)
                for R in GAN_IMG_V3_RADII:
                    jobs.append(job(env, "fw_adam", seed, "exp_gan_tune",
                                    dict(base, variant="V3", radius=R)))
                for R, K in GAN_IMG_MA:
                    jobs.append(job(env, "fw_adam", seed, "exp_gan_tune",
                                    dict(base, variant="V3MA", radius=R, fw_recenter=K)))
                continue
            for vname in MAIN_VARIANTS:
                opt, lmo, extra = ALL_VARIANTS[vname]
                for sch, sflags in GAN_SCHEDULES:
                    for R in GAN_RADII[lmo]:
                        tag = dict(extra, variant=vname, lmo=lmo, schedule=sch,
                                   radius=R, fw_center=True, **sflags)
                        jobs.append(job(env, opt, seed, "exp_gan_tune", tag))
    return jobs


def _iqm(x: np.ndarray) -> float:
    x = np.sort(x[np.isfinite(x)])
    if len(x) == 0:
        return float("nan")
    lo, hi = int(np.floor(0.25 * len(x))), int(np.ceil(0.75 * len(x)))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def _boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    b = [_iqm(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _p_improve(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) + 0.5 P(X = Y) over independent runs (rliable's probability of improvement)."""
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    return float(((x[:, None] > y[None]).mean() + 0.5 * (x[:, None] == y[None]).mean()))


# ---- sensitivity to the initial policy ------------------------------------
# The last-layer gain sets how far pi_0 is from uniform; on rps the uniform policy IS the Nash
# equilibrium, so gain 0.01 starts at the answer.  Main runs use gain 2.0 (ENV_FLAGS); the
# other gains are run here with the configurations tuned at gain 2.0, on seeds 1-5.
SENS_ENVS = ("rps", "biased_rps")
SENS_GAINS = (0.01, 0.5, 1.0)                  # + 2.0 taken from exp_main
SENS_SEEDS = tuple(range(1, 6))
SENS_METHODS = MAIN_VARIANTS + ("adam", "eadam", "la_adam", "la_gda", "lion", "muon")


def _main_tags(env: str) -> Dict[str, Tuple[str, Dict]]:
    tags = {v: (ALL_VARIANTS[v][0], best_variant_tag(env, v)) for v in MAIN_VARIANTS}
    for name, tag in best_baseline_tags(env).items():
        tags[name] = ("adam" if name == "mmd" else name, tag)
    return tags


def sens_jobs() -> List[Tuple[str, List[str]]]:
    jobs = []
    for env in SENS_ENVS:
        tags = _main_tags(env)
        for g in SENS_GAINS:
            for seed in SENS_SEEDS:
                for name in SENS_METHODS:
                    if name in tags:
                        opt, tag = tags[name]
                        jobs.append(job(env, opt, seed, "exp_sens", dict(tag, actor_out_std=g)))
    return jobs


def sens_report() -> str:
    lines = ["# Sensitivity to the last-layer init gain (seeds %d-%d)\n"
             % (SENS_SEEDS[0], SENS_SEEDS[-1]),
             "Cell: IQM of -NashConv (higher is better) [95% bootstrap CI]. Gain 2.0 = main "
             "runs restricted to the same seeds. Configurations tuned at gain 2.0.\n"]
    sens, main = load("exp_sens"), load("exp_main")
    gains = SENS_GAINS + (2.0,)
    for env in SENS_ENVS:
        lines += ["## %s\n" % env,
                  "| method | " + " | ".join("gain %g" % g for g in gains) + " |",
                  "|---|" + "---|" * len(gains)]
        for name in SENS_METHODS:
            cells = []
            for g in gains:
                src = main if g == 2.0 else sens
                x = np.array([_val(r, "neg_nashconv") for r in src
                              if r["_dir"].startswith(env + "__")
                              and r["_dir"].split("variant")[-1].split("__")[0] == name
                              and r["config"]["seed"] in SENS_SEEDS
                              and abs(float(r["config"].get("actor_out_std", 2.0)) - g) < 1e-9])
                if len(x) == 0:
                    cells.append("-")
                    continue
                lo, hi = _boot_ci(x)
                cells.append("%.3f [%.3f, %.3f]" % (_iqm(x), lo, hi))
            lines.append("| %s | %s |" % (name, " | ".join(cells)))
        lines.append("")
    txt = "\n".join(lines)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "sens.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


def main_report(envs, group: str = "exp_main", out: str = "main.md") -> str:
    runs = load(group)
    lead = MAIN_VARIANTS[0]
    lines = ["# Main results (report seeds %d-%d)\n" % (REPORT_SEEDS[0], REPORT_SEEDS[-1]),
             "Higher is better. IQM = interquartile mean over seeds, CI = 95%% bootstrap "
             "of the IQM, P(%s > X) = probability of improvement of %s over the row.\n"
             % (lead, lead)]
    for env in envs:
        m = metric(env)
        by: Dict[str, List[float]] = {}
        for r in runs:
            if r["_dir"].startswith(env + "__"):
                name = r["_dir"].split("variant")[-1].split("__")[0]
                by.setdefault(name, []).append(_val(r, m))
        if not by:
            continue
        lines += ["## %s  (metric: %s)\n" % (env, m),
                  "| method | n | IQM | 95%% CI | median | P(%s > X) |" % lead,
                  "|---|---|---|---|---|---|"]
        ref = np.array(by.get(lead, []))
        rows = sorted(by.items(), key=lambda kv: -np.nan_to_num(_iqm(np.array(kv[1])), nan=-1e9))
        for name, vs in rows:
            x = np.array(vs)
            lo, hi = _boot_ci(x)
            pi = "" if name == lead else "%.2f" % _p_improve(ref, x)
            lines.append("| %s | %d | %.4g | [%.4g, %.4g] | %.4g | %s |"
                         % (name, len(x), _iqm(x), lo, hi, np.nanmedian(x), pi))
        lines.append("")
        extra = BALANCE_METRICS.get(env, ())
        if extra:
            # distance to equilibrium / balance of the two sides (secondary, not tuned on)
            ex: Dict[str, Dict[str, List[float]]] = {}
            for r in runs:
                if r["_dir"].startswith(env + "__"):
                    name = r["_dir"].split("variant")[-1].split("__")[0]
                    for k in extra:
                        ex.setdefault(name, {}).setdefault(k, []).append(
                            float(r.get(k, float("nan"))))
            lines += ["Balance (IQM over seeds [95%% CI]). %s\n" % BALANCE_DOC[env],
                      "| method | " + " | ".join(extra) + " |",
                      "|---|" + "---|" * len(extra)]
            for name, _ in rows:
                cells = []
                for k in extra:
                    x = np.array(ex.get(name, {}).get(k, []), dtype=float)
                    if not np.isfinite(x).any():
                        cells.append("-")
                        continue
                    lo, hi = _boot_ci(x)
                    cells.append("%.3g [%.3g, %.3g]" % (_iqm(x), lo, hi))
                lines.append("| %s | %s |" % (name, " | ".join(cells)))
            lines.append("")
    os.makedirs(OUT, exist_ok=True)
    txt = "\n".join(lines)
    with open(os.path.join(OUT, out), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


def pilot_report(envs) -> str:
    runs = load("exp_pilot")
    lines = ["# Pilot (tuning seeds %s)\n" % (TUNE_SEEDS,),
             "Higher is better everywhere (-NashConv for games, eval return for spread).",
             "Each cell: best configuration of that variant (median over seeds), and its config.\n"]
    for env in envs:
        rs = [r for r in runs if r["_dir"].startswith(env + "__")]
        if not rs:
            continue
        m = metric(env)
        cfgs: Dict[Tuple, List[float]] = {}
        for r in rs:
            c = r["config"]
            vname = None
            for k, (opt, lmo, extra) in ALL_VARIANTS.items():
                if c["optimizer"] == opt and c.get("lmo") == lmo and \
                        abs(c.get("fw_momentum", 0) - extra.get("fw_momentum", 0)) < 1e-9 and \
                        abs(c.get("fw_rho_pow", 0) - extra.get("fw_rho_pow", 0)) < 1e-6 and \
                        opt in ("fw", "fw_adam"):
                    vname = k
            if c["optimizer"] == "adam":
                vname = "adam"
            if vname is None:
                continue
            key = (vname, c.get("fw_center", False), c.get("schedule"), c.get("radius"),
                   c.get("lr") if vname == "adam" else None)
            v = r.get(m, float("nan"))
            cfgs.setdefault(key, []).append(float(v) if v is not None else float("nan"))
        lines.append("## %s  (metric: %s)\n" % (env, m))
        lines.append("| variant | centre | best median | IQR | n | config |")
        lines.append("|---|---|---|---|---|---|")
        for vname in list(ALL_VARIANTS) + ["adam"]:
            for center in ((False, True) if vname != "adam" else (False,)):
                cand = [(np.median(v), np.percentile(v, 25), np.percentile(v, 75), len(v), k)
                        for k, v in cfgs.items() if k[0] == vname and k[1] == center]
                if not cand:
                    continue
                med, q1, q3, n, k = max(cand, key=lambda t: (np.nan_to_num(t[0], nan=-1e9)))
                cfg = ("lr=%g" % k[4]) if vname == "adam" else "%s R=%g" % (k[2], k[3])
                lines.append("| %s | %s | %.3f | [%.3f, %.3f] | %d | %s |"
                             % (vname, "theta0" if center else "0", med, q1, q3, n, cfg))
        lines.append("")
    os.makedirs(OUT, exist_ok=True)
    txt = "\n".join(lines)
    with open(os.path.join(OUT, "pilot.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "pilot_extra", "pilot_report", "pilot_decide",
                                      "tune", "main", "main_report",
                                      "gan_tune", "gan_main", "gan_report", "ma_tune", "adamw_tune",
                                      "all", "stop"])
    ap.add_argument("--now", action="store_true", help="stop: kill running jobs too")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--envs", nargs="*", default=None)
    a = ap.parse_args()
    if a.stage == "stop":
        stop(a.now)
        return
    if os.path.exists(STOP_FILE):          # a new start clears an old stop request
        os.remove(STOP_FILE)
    os.makedirs(OUT, exist_ok=True)
    with open(PID_FILE, "w") as f:
        f.write(str(os.getpid()))
    try:
        _run(a)
    except Stopped:
        print("\nstopped on request; run the same command again to continue.", flush=True)
    except KeyboardInterrupt:
        print("\nstopped (Ctrl-C); run the same command again to continue.", flush=True)
    finally:
        if os.path.exists(PID_FILE):
            os.remove(PID_FILE)


def _run(a) -> None:
    if a.stage == "all":
        chain(a.workers)
        return
    if a.stage.startswith("pilot"):
        envs = a.envs or list(POKER_ENVS + MAPPO_ENVS)
        if a.stage == "pilot":
            launch(pilot_jobs(envs), a.workers)
        elif a.stage == "pilot_extra":
            launch(pilot_extra_jobs(), a.workers)
        elif a.stage == "pilot_decide":
            print(pilot_decide(envs))
            return
        print(pilot_report(envs))
        return
    if a.stage == "ma_tune":
        launch(ma_tune_jobs(a.envs), a.workers)
        return
    if a.stage == "adamw_tune":
        launch(adamw_tune_jobs(a.envs), a.workers)
        return
    if a.stage.startswith("gan"):
        envs = a.envs or list(GAN2D_ENVS)
        if a.stage == "gan_tune":
            launch(gan_tune_jobs(envs), a.workers)
        elif a.stage == "gan_main":
            launch(main_jobs(envs, gan=True), a.workers)
        print(main_report(envs, "exp_gan_main", "gan.md"))
        return
    envs = a.envs or list(MAIN_ENVS)
    if a.stage == "main_report" and not a.envs:
        envs = list(MAIN_ENVS + LATE_ENVS)
    if a.stage == "tune":
        launch(tune_jobs(envs), a.workers)
    elif a.stage == "main":
        launch(main_jobs(envs), a.workers)
        print(main_report(envs))
    else:
        print(main_report(envs))


if __name__ == "__main__":
    main()
