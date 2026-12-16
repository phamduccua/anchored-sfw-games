"""Level 3 protocol: Frank-Wolfe ablation (3 schedules x 10 radii) vs baselines.

Same discipline as `phase1/run_phase1.py`:
  * baselines are TUNED (lr grid, on a separate tuning seed) before they are
    compared -- an untuned baseline is not a baseline;
  * FW has no learning rate: its knobs are the schedule and R, and the ablation
    below IS its sweep;
  * report seeds are disjoint from the tuning seed, and the same seed gives the
    same network initialisation and env seeds to every method (paired);
  * median + IQR over seeds, never a single best run;
  * the cost axis is logged in env steps AND gradient evaluations (EG pays 2).

Stages (each skips runs whose summary.json already exists, so it can resume):

    python run_ablation.py tune        # baselines x lr grid, tuning seed
    python run_ablation.py ablation    # FW: {harmonic, power, mlogm} x R in {5..50} x seeds
    python run_ablation.py baselines   # every baseline at its tuned lr x seeds
    python run_ablation.py extra       # diagnosis: FW + momentum / full batch (outside paper)
    python run_ablation.py eta         # initial step eta1 in {1e-1..1e-4} x {harmonic, power, constant}
    python run_ablation.py fwadam      # FW-Adam: same grid as FW + an eta1 subset (extension)
    python run_ablation.py report      # tables + figures -> results/
    python run_ablation.py all

Options: --seeds 3 --workers 5 --timesteps 200000 --env simple_spread
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
RUNS = os.path.join(RES, "runs")

# The three vanishing, non-summable schedules of `optimizers/schedules.py`:
# harmonic (1/k), power (1/k^0.5001) and mlogm (1/(m log m), m = k//5 + 2).
SCHEDULES = ("harmonic", "power", "mlogm")
SCH_COLOR = {"harmonic": "#1f77b4", "power": "#d62728", "mlogm": "#2ca02c"}
SCH_COLOR_ADAM = {"harmonic": "#17becf", "power": "#ff7f0e", "mlogm": "#9467bd"}
RADII = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50)
SGD_LRS = (0.01, 0.03, 0.1, 0.3, 1.0)
ADAM_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
BASELINES = {                       # name -> lr grid
    "gda": SGD_LRS, "pgd": SGD_LRS, "ogda": SGD_LRS, "eg": SGD_LRS, "la_gda": SGD_LRS,
    "adam": ADAM_LRS, "oadam": ADAM_LRS, "eadam": ADAM_LRS, "la_adam": ADAM_LRS,
}
PGD_RADIUS = 20.0                   # pgd lives on the same kind of set as FW
TUNE_SEED = 100
# Selected per env in `set_env` (always HIGHER is better):
#   MPE  -> eval team return (stochastic policy)
#   rps  -> minus the exact NashConv of the LAST iterate (team return is 0 there)
METRIC = "eval_return_stochastic"
METRIC2 = "eval_return_greedy"      # second column of table C
CURVE_Y = "ep_return"               # learning-curve column of log.csv
LABEL = "eval team return"


# Per-env flags added to EVERY run of that env (baselines and FW alike).
# rps: pi_0 must start AWAY from the Nash equilibrium; with the default
# last-layer gain 0.01 the initial policy is ~uniform = the equilibrium
# (NashConv 0.003), and "do nothing" wins.  Gain 2.0 gives NashConv ~0.5-0.7.
ENV_FLAGS: Dict[str, dict] = {"rps": {"actor_out_std": 2.0},
                              "biased_rps": {"actor_out_std": 2.0}}


def set_env(env: str) -> None:
    global METRIC, METRIC2, CURVE_Y, LABEL
    METRIC, METRIC2, CURVE_Y = "eval_return_stochastic", "eval_return_greedy", "ep_return"
    LABEL = "eval team return"
    if env in ("rps", "biased_rps"):
        METRIC, METRIC2, CURVE_Y = "neg_nashconv", "nashconv_avg", "neg_nashconv"
        LABEL = "-NashConv per step (0 = Nash)"
    elif env == "simple_tag":
        METRIC, METRIC2, CURVE_Y = "tag_score", "pred_vs_ref", "tag_score"
        LABEL = "tag score: predators + prey, each vs fixed untrained opponents"


# --------------------------------------------------------------------------- #
def run_name(env: str, opt: str, seed: int, **kw) -> str:
    tag = "_".join("%s%s" % (k, ("%g" % v) if isinstance(v, float) else v)
                   for k, v in sorted(kw.items()))
    return "%s__%s__%s__s%d" % (env, opt, tag or "default", seed)


def job(env: str, opt: str, seed: int, steps: int, group: str, **kw) -> Tuple[str, List[str]]:
    name = run_name(env, opt, seed, **kw)       # env flags are not part of the name
    kw = dict(ENV_FLAGS.get(env, {}), **kw)
    cmd = [sys.executable, os.path.join(HERE, "mappo.py"), "--optimizer", opt,
           "--env-id", env, "--seed", str(seed), "--total-timesteps", str(steps),
           "--run-name", name, "--out-dir", os.path.join(RUNS, group)]
    for k, v in kw.items():
        cmd += ["--%s" % k.replace("_", "-"), str(v)]
    return os.path.join(RUNS, group, name), cmd


def launch(jobs: List[Tuple[str, List[str]]], workers: int) -> None:
    todo = [(d, c) for d, c in jobs if not os.path.exists(os.path.join(d, "summary.json"))]
    print("%d jobs, %d already done, %d to run on %d workers"
          % (len(jobs), len(jobs) - len(todo), len(todo), workers), flush=True)
    if not todo:
        return
    t0 = time.time()

    def _one(dc):
        d, c = dc
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "stdout.txt"), "w") as fh:
            r = subprocess.run(c, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
        return d, r.returncode

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_one, j) for j in todo]):
            d, rc = fut.result()
            done += 1
            el = time.time() - t0
            print("  [%d/%d] rc=%d %s  (%.0fs elapsed, ~%.0fs left)"
                  % (done, len(todo), rc, os.path.basename(d), el,
                     el / done * (len(todo) - done)), flush=True)


def load(group: str) -> List[dict]:
    out = []
    for f in glob.glob(os.path.join(RUNS, group, "*", "summary.json")):
        with open(f) as fh:
            s = json.load(fh)
        s["_dir"] = os.path.dirname(f)
        out.append(s)
    return out


# --------------------------------------------------------------------------- #
def stage_tune(a) -> None:
    jobs = []
    for opt, grid in BASELINES.items():
        for lr in grid:
            kw = {"lr": lr}
            if opt == "pgd":
                kw["radius"] = PGD_RADIUS
            jobs.append(job(a.env, opt, TUNE_SEED, a.tune_steps, "tune", **kw))
    launch(jobs, a.workers)


def best_lrs(env: str) -> Dict[str, float]:
    best: Dict[str, Tuple[float, float]] = {}
    for s in load("tune"):
        c = s["config"]
        if c["env_id"] != env:
            continue
        v = s[METRIC] if not s["diverged"] else -np.inf
        if c["optimizer"] not in best or v > best[c["optimizer"]][1]:
            best[c["optimizer"]] = (c["lr"], v)
    return {k: v[0] for k, v in best.items()}


def stage_ablation(a) -> None:
    radii = a.radii or RADII
    jobs = [job(a.env, "fw", seed, a.timesteps, "ablation", schedule=sch, radius=float(R))
            for sch in SCHEDULES for R in radii for seed in range(1, a.seeds + 1)]
    launch(jobs, a.workers)


def stage_baselines(a) -> None:
    lrs = best_lrs(a.lr_from or a.env)          # --lr-from: reuse another env's tuning
    missing = [o for o in BASELINES if o not in lrs]
    if missing:
        raise SystemExit("run the tune stage first (missing %s)" % missing)
    jobs = []
    for opt in BASELINES:
        for seed in range(1, a.seeds + 1):
            kw = {"lr": lrs[opt]}
            if opt == "pgd":
                kw["radius"] = PGD_RADIUS
            jobs.append(job(a.env, opt, seed, a.timesteps, "baselines", **kw))
    launch(jobs, a.workers)


EXTRA = {   # label -> mappo flags; probes of WHY plain FW stalls (outside the paper)
    "fw-power R=20 momentum=0.1": dict(schedule="power", radius=20.0, fw_momentum=0.1),
    "fw-power R=20 momentum=0.01": dict(schedule="power", radius=20.0, fw_momentum=0.01),
    "fw-power R=20 full-batch": dict(schedule="power", radius=20.0, update_epochs=1,
                                     num_minibatches=1),
}


# PGD at R = 20 never touches the boundary (||theta|| stays ~13-14, theta_0 = 12.8),
# so it is bit-for-bit GDA.  These radii make the constraint BIND, which is the
# only regime where "projection vs projection-free" is a real comparison.
PGD_EXTRA_RADII = (5.0, 10.0)


def stage_extra(a) -> None:
    jobs = [job(a.env, "fw", seed, a.timesteps, "extra", **kw)
            for kw in EXTRA.values() for seed in range(1, a.seeds + 1)]
    lrs = best_lrs(a.env)
    if "pgd" in lrs:
        jobs += [job(a.env, "pgd", seed, a.timesteps, "extra", lr=lrs["pgd"], radius=R)
                 for R in PGD_EXTRA_RADII for seed in range(1, a.seeds + 1)]
    launch(jobs, a.workers)


# Initial step gamma_1 = eta1.  With eta1 = 1 (the paper's GFP case) the first FW
# step sets theta_1 = s_0 and erases the network initialisation.  Smaller eta1
# keeps harmonic/power/mlogm inside the theorem (still vanishing, still
# non-summable); note mlogm starts at gamma_1 = 0.72 eta1, not eta1.
# `constant` is "gamma = lr": OUTSIDE the theorem (gamma_k does not vanish).
# On the L2 ball FW reads  theta+ = (1-gamma) theta + gamma R g/||g||, i.e.
# normalised SGD with step gamma*R plus weight decay gamma.
ETA1S = (0.1, 0.01, 0.001, 0.0001)
ETA_SCHEDULES = ("harmonic", "power", "mlogm", "constant")
ETA_RADII = (5.0, 20.0, 50.0)


def stage_eta(a) -> None:
    jobs = [job(a.env, "fw", seed, a.timesteps, "eta", schedule=sch, radius=R, eta1=e)
            for sch in ETA_SCHEDULES for e in ETA1S for R in ETA_RADII
            for seed in range(1, a.seeds + 1)]
    launch(jobs, a.workers)


# FW-Adam (extension, not in the paper): LMO(F_Adam) instead of LMO(F_hat).
# Same grid as the FW ablation (eta1 = 1) plus an eta1 subset, so every FW-Adam
# cell has an FW cell with identical schedule / R / eta1 / seeds to compare to.
FWADAM_ETA1S = (0.1, 0.01, 0.001)
FWADAM_ETA_RADII = (5.0, 20.0, 50.0)


def stage_fwadam(a) -> None:
    jobs = [job(a.env, "fw_adam", seed, a.timesteps, "fwadam", schedule=sch, radius=float(R))
            for sch in SCHEDULES for R in (a.radii or RADII) for seed in range(1, a.seeds + 1)]
    if a.env == "simple_spread":                 # the eta1 subset only where FW has it
        jobs += [job(a.env, "fw_adam", seed, a.timesteps, "fwadam", schedule=sch, radius=R,
                     eta1=e)
                 for sch in ("harmonic", "power")      # eta1 subset: as first run
                 for e in FWADAM_ETA1S for R in FWADAM_ETA_RADII
                 for seed in range(1, a.seeds + 1)]
    launch(jobs, a.workers)


# --------------------------------------------------------------------------- #
def _q(v, p):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    return float(np.quantile(v, p)) if v.size else float("nan")


def _fmt(v):
    return "%.2f [%.2f, %.2f]" % (_q(v, .5), _q(v, .25), _q(v, .75))


def curve(run_dir: str, x: str = "global_step", y: Optional[str] = None):
    import pandas as pd
    y = y or CURVE_Y
    df = pd.read_csv(os.path.join(run_dir, "log.csv"))
    df = df[[x, y]].dropna()                  # tag_score is logged every ~5% of the run
    return df[x].to_numpy(), df[y].to_numpy()


def smooth(y, w=10):
    y = np.asarray(y, dtype=float)
    w = min(w, max(1, len(y) // 8))           # sparse curves (tag_score) barely smoothed
    if w <= 1:
        return y
    k = np.ones(w) / w
    return np.convolve(np.pad(y, (w - 1, 0), mode="edge"), k, mode="valid")


def init_reference(env: str, seeds, episodes: int = 200) -> List[float]:
    """METRIC of the UNTRAINED policy, with the same eval protocol as the runs.

    Rebuilds the actors exactly as mappo.py does for each seed (same RNG order:
    seed -> env -> actors), so these are the very networks every method starts
    from (before FW's one-off projection onto C).  This is the honest "did it
    learn anything?" line; the first training rollout is not, since it is a
    different sample of episodes.
    """
    import random
    import torch
    sys.path.insert(0, HERE)
    from envs import make_vec_env
    from mappo import Actor, evaluate
    from metrics import exact_metrics, tag_cross_play
    torch.set_num_threads(1)
    out = []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        e = make_vec_env(env, num_envs=1, seed=seed)
        std = ENV_FLAGS.get(env, {}).get("actor_out_std", 0.01)
        actors = [Actor(e.obs_dims[i], e.act_dims[i], 64, std) for i in range(e.n_agents)]
        if env in ("rps", "biased_rps"):
            out.append(-exact_metrics(env, actors, e.max_cycles)["nashconv"])
        elif env == "simple_tag":
            out.append(tag_cross_play(actors, env, e.max_cycles, 64,
                                      seed=40_000 + seed)["tag_score"])
        else:
            out.append(evaluate(actors, env, e.max_cycles, episodes, seed=10_000 + seed,
                                greedy=False, device="cpu"))
        e.close()
    return out


def init_reference_parts(env: str, seeds) -> Optional[Tuple[float, float]]:
    """simple_tag only: (predators, prey) of the untrained networks vs the refs."""
    if env != "simple_tag":
        return None
    import random
    import torch
    sys.path.insert(0, HERE)
    from envs import make_vec_env
    from mappo import Actor
    from metrics import tag_cross_play
    pr, py = [], []
    for seed in seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        e = make_vec_env(env, num_envs=1, seed=seed)
        actors = [Actor(e.obs_dims[i], e.act_dims[i], 64) for i in range(e.n_agents)]
        m = tag_cross_play(actors, env, e.max_cycles, 64, seed=40_000 + seed)
        pr.append(m["pred_vs_ref"]); py.append(m["prey_vs_ref"])
        e.close()
    return float(np.median(pr)), float(np.median(py))


def stage_report(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    figdir = os.path.join(RES, "figures", a.env)
    os.makedirs(figdir, exist_ok=True)
    lines: List[str] = []
    P = lines.append
    SEP = "=" * 100

    abl = [s for s in load("ablation") if s["config"]["env_id"] == a.env]
    fwa_all = [s for s in load("fwadam") if s["config"]["env_id"] == a.env]
    global RADII                                  # report only the radii that were run
    present = sorted({float(s["config"]["radius"]) for s in abl})
    if present:
        RADII = tuple(present)
    base = [s for s in load("baselines") if s["config"]["env_id"] == a.env]
    tune = [s for s in load("tune") if s["config"]["env_id"] == a.env]

    # reference: the untrained networks, same eval protocol as every run
    first = init_reference(a.env, range(1, a.seeds + 1))
    P("env=%s | %d FW runs, %d baseline runs, %d tuning runs"
      % (a.env, len(abl), len(base), len(tune)))
    P("metric = %s (%s; higher is better)" % (METRIC, LABEL))
    P("UNTRAINED policy (same eval protocol, seeds 1..%d): %s  <- 'learned nothing' line"
      % (a.seeds, _fmt(first)))

    # ---- A: FW ablation grid ------------------------------------------ #
    P("\n" + SEP + "\nA. FRANK-WOLFE ABLATION -- schedule x R, median [IQR] over seeds\n" + SEP)
    P("%-5s | %s | %s | %s"
      % ("R",
         " ".join("%-26s" % ("%s: eval return" % sch) for sch in SCHEDULES),
         " ".join("%-16s" % ("%s ||theta||/R" % sch) for sch in SCHEDULES),
         " ".join("%-13s" % ("%s gap_rel" % sch) for sch in SCHEDULES)))
    grid = {}
    for R in RADII:
        row = {}
        for sch in SCHEDULES:
            ss = [s for s in abl if s["config"]["schedule"] == sch
                  and abs(s["config"]["radius"] - R) < 1e-9]
            ev = [s[METRIC] for s in ss]
            tn = [np.mean(s["theta_final_norm"]) / R for s in ss]
            gr = []
            for s in ss:
                g = curve(s["_dir"], y="gap_rel")[1]
                gr.append(float(np.nanmean(g[-max(1, len(g) // 10):])))
            row[sch] = (ev, tn, gr, ss)
            grid[(sch, R)] = ev
        P("%-5g | %s | %s | %s"
          % (R,
             " ".join("%-26s" % _fmt(row[sch][0]) for sch in SCHEDULES),
             " ".join("%-16.3f" % _q(row[sch][1], .5) for sch in SCHEDULES),
             " ".join("%-13.3f" % _q(row[sch][2], .5) for sch in SCHEDULES)))
    in_c = [s.get("in_C") for s in abl]
    P("\ntheta_k in C at the end of every FW run: %s (%d/%d)"
      % (all(bool(x) for x in in_c), sum(bool(x) for x in in_c), len(in_c)))
    best_fw = max(grid, key=lambda k: _q(grid[k], .5)) if grid else None
    if best_fw:
        P("best FW config by median: schedule=%s R=%g -> %s"
          % (best_fw[0], best_fw[1], _fmt(grid[best_fw])))

    # ---- B: tuning --------------------------------------------------- #
    P("\n" + SEP + "\nB. BASELINE LR TUNING (seed %d, %s steps) -- %s\n" % (
        TUNE_SEED, tune[0]["global_step"] if tune else "?", METRIC) + SEP)
    lrs = best_lrs(a.env) if tune else {}
    for opt, grid_lr in BASELINES.items():
        vals = []
        for lr in grid_lr:
            ss = [s for s in tune if s["config"]["optimizer"] == opt
                  and abs(s["config"]["lr"] - lr) < 1e-12]
            vals.append("%9.2f%s" % (ss[0][METRIC], "*" if ss[0]["diverged"] else " ")
                        if ss else "%10s" % "-")
        P("%-8s %s   best lr=%s" % (opt, " ".join("lr=%-6g:%s" % (lr, v)
                                                   for lr, v in zip(grid_lr, vals)),
                                     lrs.get(opt, "?")))

    # ---- C: head to head --------------------------------------------- #
    P("\n" + SEP + "\nC. HEAD-TO-HEAD at equal env steps -- median [IQR] over seeds\n" + SEP)
    P("%-28s %-26s %-26s %-10s %-10s %-8s"
      % ("method", METRIC, METRIC2, "grad evals",
         "time [s]", "diverged"))
    rows = []
    for opt in BASELINES:
        ss = [s for s in base if s["config"]["optimizer"] == opt]
        if ss:
            rows.append(("%s (lr=%g)" % (opt, ss[0]["config"]["lr"]), ss))
    for sch in SCHEDULES:
        best_R = [best_fw[1]] if best_fw and best_fw[0] == sch else []
        best_R += [max(RADII, key=lambda r: _q(grid.get((sch, r), []), .5))] if grid else []
        for R in sorted(set(best_R) | {20.0}):
            ss = [s for s in abl if s["config"]["schedule"] == sch
                  and abs(s["config"]["radius"] - R) < 1e-9]
            if ss:
                rows.append(("fw-%s (R=%g)" % (sch, R), ss))
    for sch in SCHEDULES:                          # best FW-Adam cell per schedule
        cells = {}
        for s_ in fwa_all:
            c = s_["config"]
            if c["schedule"] == sch:
                cells.setdefault((float(c["eta1"]), float(c["radius"])), []).append(s_)
        if cells:
            kb = max(cells, key=lambda k: _q([x[METRIC] for x in cells[k]], .5))
            rows.append(("fw_adam-%s (eta1=%g, R=%g)" % (sch, kb[0], kb[1]), cells[kb]))
    for name, ss in rows:
        P("%-28s %-26s %-26s %-10d %-10.0f %d/%d"
          % (name, _fmt([s[METRIC] for s in ss]),
             _fmt([s[METRIC2] for s in ss]),
             int(np.median([s["grad_evals"] for s in ss])),
             np.median([s["time_s"] for s in ss]),
             sum(s["diverged"] for s in ss), len(ss)))

    # ---- D: why does FW stall? ------------------------------------------ #
    extra = [s for s in load("extra") if s["config"]["env_id"] == a.env]
    P("\n" + SEP + "\nD. DIAGNOSIS -- oracle coherence and noise-reduction probes"
      " (outside the paper)\n" + SEP)
    P("cos_prev = cos(F_hat_k, F_hat_{k-1}), median over the run; ||theta||/R at the end")
    P("%-34s %-26s %-10s %-10s" % ("config", "eval return", "cos_prev", "||th||/R"))

    def diag(ss):
        cp, tn = [], []
        for s in ss:
            df = pd.read_csv(os.path.join(s["_dir"], "log.csv"))
            if "cos_prev" in df:
                cp.append(float(np.nanmedian(df["cos_prev"])))
            tn.append(np.mean(s["theta_final_norm"]) / s["config"]["radius"])
        return _q(cp, .5), _q(tn, .5)

    drows = []
    for sch in SCHEDULES:
        ss = [s for s in abl if s["config"]["schedule"] == sch
              and abs(s["config"]["radius"] - 20.0) < 1e-9]
        if ss:
            drows.append(("fw-%s R=20 (paper)" % sch, ss))
    for label, kw in EXTRA.items():
        ss = [s for s in extra if all(s["config"].get(k) == v for k, v in kw.items())]
        if ss:
            drows.append((label, ss))
    for label, ss in drows:
        cp, tn = diag(ss)
        P("%-34s %-26s %-10.4f %-10.3f" % (label, _fmt([s[METRIC] for s in ss]), cp, tn))

    P("\n" + SEP + "\nE. PROJECTION vs PROJECTION-FREE on the SAME set C (R where it binds)\n" + SEP)
    P("theta_0 norm = %.2f per agent; PGD uses the tuned lr of the tune stage"
      % (np.mean(abl[0]["theta0_norm"]) if abl else float("nan")))
    P("%-6s %-28s %s" % ("R", "PGD eval return",
                         " ".join("%-28s" % ("FW %s" % sch) for sch in SCHEDULES)))
    for R in sorted(set(PGD_EXTRA_RADII) | {PGD_RADIUS}):
        pg = [s for s in extra + base if s["config"]["optimizer"] == "pgd"
              and abs(s["config"]["radius"] - R) < 1e-9]
        P("%-6g %-28s %s" % (R, _fmt([s[METRIC] for s in pg]),
                             " ".join("%-28s" % _fmt(grid.get((sch, R), []))
                                      for sch in SCHEDULES)))

    # ---- F: initial step eta1 (= gamma_1) ---------------------------------- #
    eta = [s for s in load("eta") if s["config"]["env_id"] == a.env]
    eta_grid = {}
    if eta:
        P("\n" + SEP + "\nF. INITIAL STEP gamma_1 = eta1 -- median [IQR] eval return over seeds\n"
          + SEP)
        P("harmonic/power/mlogm keep the theorem's conditions for any eta1 in"
          " (0,1]; constant ('gamma = lr') does NOT (gamma_k does not vanish).")
        P("mlogm starts at gamma_1 = 0.72 eta1, not eta1.")
        P("eta1 = 1 rows are the main ablation (section A).  ||th||/R and entropy: end of run.")
        P("%-9s %-7s | %s" % ("schedule", "eta1", " | ".join(
            "%-35s" % ("R=%g: return   ||th||/R  ent" % R) for R in ETA_RADII)))
        for sch in ETA_SCHEDULES:
            for e in (1.0,) + ETA1S:
                cells = []
                for R in ETA_RADII:
                    if e == 1.0:
                        ss = [s for s in abl if s["config"]["schedule"] == sch
                              and abs(s["config"]["radius"] - R) < 1e-9]
                    else:
                        ss = [s for s in eta if s["config"]["schedule"] == sch
                              and abs(s["config"]["radius"] - R) < 1e-9
                              and abs(s["config"]["eta1"] - e) < 1e-12]
                    ev = [s[METRIC] for s in ss]
                    eta_grid[(sch, e, R)] = ev
                    tn = [np.mean(s["theta_final_norm"]) / R for s in ss]
                    en = [float(pd.read_csv(os.path.join(s["_dir"], "log.csv"))
                                ["entropy"].iloc[-5:].mean()) for s in ss]
                    cells.append("%-35s" % (("%.2f [%.2f,%.2f] %5.2f %5.2f"
                                              % (_q(ev, .5), _q(ev, .25), _q(ev, .75),
                                                 _q(tn, .5), _q(en, .5))) if ss else "-"))
                P("%-9s %-7g | %s" % (sch, e, " | ".join(cells)))
        ok = [(k, _q(v, .5)) for k, v in eta_grid.items() if v]
        if ok:
            k, v = max(ok, key=lambda kv: kv[1])
            P("\nbest over sections A+F: schedule=%s eta1=%g R=%g -> %s"
              % (k[0], k[1], k[2], _fmt(eta_grid[k])))

    # ---- G: FW-Adam vs FW, cell by cell (same schedule / R / eta1 / seeds) -- #
    fwa = [s for s in load("fwadam") if s["config"]["env_id"] == a.env]
    fwa_grid = {}
    if fwa:
        P("\n" + SEP + "\nG. FW-ADAM (LMO on Adam-preconditioned F) vs FW -- median [IQR] %s\n"
          % METRIC + SEP)
        P("extension, NOT in the paper.  Same schedule / R / eta1 / seeds as the FW cell.")
        P("cos_prev = cos of consecutive LMO inputs; cos_adam = cos(F_hat, F_Adam).")
        P("%-9s %-6s %-5s | %-26s %-26s | %-8s %-8s %-8s %-8s"
          % ("schedule", "eta1", "R", "FW-Adam", "FW", "cosprev", "cosadam", "th/R", "ent"))
        cells = sorted({(s["config"]["schedule"], float(s["config"]["eta1"]),
                         float(s["config"]["radius"])) for s in fwa},
                       key=lambda c: (c[0], -c[1], c[2]))
        for sch, e, R in cells:
            ss = [s for s in fwa if s["config"]["schedule"] == sch
                  and abs(s["config"]["eta1"] - e) < 1e-12
                  and abs(s["config"]["radius"] - R) < 1e-9]
            ev = [s[METRIC] for s in ss]
            fwa_grid[(sch, e, R)] = ev
            fw_ref = (grid.get((sch, R), []) if e == 1.0
                      else eta_grid.get((sch, e, R), []))
            cp, ca, tn, en = [], [], [], []
            for s in ss:
                df = pd.read_csv(os.path.join(s["_dir"], "log.csv"))
                cp.append(float(np.nanmedian(df["cos_prev"])))
                if "cos_adam" in df:
                    ca.append(float(np.nanmedian(df["cos_adam"])))
                tn.append(np.mean(s["theta_final_norm"]) / R)
                en.append(float(df["entropy"].iloc[-5:].mean()))
            P("%-9s %-6g %-5g | %-26s %-26s | %-8.3f %-8.3f %-8.3f %-8.3f"
              % (sch, e, R, _fmt(ev), _fmt(fw_ref) if fw_ref else "-",
                 _q(cp, .5), _q(ca, .5), _q(tn, .5), _q(en, .5)))
        k = max(fwa_grid, key=lambda c: _q(fwa_grid[c], .5))
        P("\nbest FW-Adam: schedule=%s eta1=%g R=%g -> %s" % (k[0], k[1], k[2],
                                                               _fmt(fwa_grid[k])))
        in_c = [s.get("in_C") for s in fwa]
        P("theta_k in C at the end of every FW-Adam run: %s (%d/%d)"
          % (all(bool(x) for x in in_c), sum(bool(x) for x in in_c), len(in_c)))

    txt = "\n".join(lines)
    with open(os.path.join(RES, "ablation_tables_%s.txt" % a.env), "w",
              encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)

    # ---- figures ----------------------------------------------------- #
    def mean_curve(ss, y=None):
        cs = [curve(s["_dir"], y=y) for s in ss]
        n = min(len(c[0]) for c in cs)
        x = cs[0][0][:n]
        Y = np.stack([smooth(c[1][:n]) for c in cs])
        return x, np.median(Y, 0), np.quantile(Y, .25, 0), np.quantile(Y, .75, 0)

    # 1. heatmap-like line plot: final return vs R
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for sch in SCHEDULES:
        c = SCH_COLOR[sch]
        med = [_q(grid.get((sch, R), []), .5) for R in RADII]
        lo = [_q(grid.get((sch, R), []), .25) for R in RADII]
        hi = [_q(grid.get((sch, R), []), .75) for R in RADII]
        ax.plot(RADII, med, "o-", color=c, label="FW %s" % sch)
        ax.fill_between(RADII, lo, hi, color=c, alpha=.15)
    for sch in SCHEDULES:                                      # FW-Adam, eta1 = 1
        c = SCH_COLOR_ADAM[sch]
        pts = {}
        for s_ in fwa_all:
            cf = s_["config"]
            if cf["schedule"] == sch and abs(cf["eta1"] - 1.0) < 1e-12:
                pts.setdefault(float(cf["radius"]), []).append(s_[METRIC])
        if pts:
            rs = sorted(pts)
            ax.plot(rs, [_q(pts[R], .5) for R in rs], "s--", color=c, label="FW-Adam %s" % sch)
            ax.fill_between(rs, [_q(pts[R], .25) for R in rs], [_q(pts[R], .75) for R in rs],
                            color=c, alpha=.12)
    for opt, ls in (("adam", "--"), ("gda", ":"), ("pgd", "-.")):
        ss = [s[METRIC] for s in base if s["config"]["optimizer"] == opt]
        if ss:
            ax.axhline(_q(ss, .5), ls=ls, color="gray", label="%s (median)" % opt)
    if first:
        ax.axhline(np.mean(first), color="k", lw=.8, alpha=.5, label="untrained policy")
    ax.set_xlabel("radius R of C = {||theta_i|| <= R}")
    ax.set_ylabel(LABEL)
    ax.set_title("%s: FW / FW-Adam, schedule x R (eta1 = 1)" % a.env)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fw_return_vs_R.png"), dpi=130)
    plt.close(fig)

    # 2. learning curves: FW (top) and FW-Adam (bottom) at every R, eta1 = 1
    fams = [("FW", "fw", abl)]
    if fwa_all:
        fams.append(("FW-Adam", "fw_adam",
                     [s for s in fwa_all if abs(s["config"]["eta1"] - 1.0) < 1e-12]))
    fig, axs = plt.subplots(len(fams), len(SCHEDULES),
                            figsize=(5.5 * len(SCHEDULES), 4 * len(fams)),
                            sharey=True, squeeze=False)
    cmap = plt.get_cmap("viridis")
    for r, (fam, _, runs) in enumerate(fams):
        for ax, sch in zip(axs[r], SCHEDULES):
            for j, R in enumerate(RADII):
                ss = [s for s in runs if s["config"]["schedule"] == sch
                      and abs(s["config"]["radius"] - R) < 1e-9]
                if not ss:
                    continue
                x, m, lo, hi = mean_curve(ss)
                ax.plot(x, m, color=cmap(j / max(1, len(RADII) - 1)), lw=1.2,
                        label="R=%g" % R)
            ax.set_title("%s %s (eta1 = 1)" % (fam, sch))
            ax.set_xlabel("env steps")
        axs[r][0].set_ylabel("train %s (smoothed, median)" % CURVE_Y)
        axs[r][-1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fw_learning_curves.png"), dpi=130)
    plt.close(fig)

    # 3. baselines vs best FW
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, ss in rows:
        x, m, lo, hi = mean_curve(ss)
        ax.plot(x, m, lw=2.0 if name.startswith("fw_adam") else
                (1.4 if name.startswith("fw") else 1.0),
                ls="-" if name.startswith("fw") else "--", label=name)
    ax.set_xlabel("env steps")
    ax.set_ylabel("train %s (smoothed, median)" % CURVE_Y)
    ax.set_title("%s: Frank-Wolfe / FW-Adam vs baselines" % a.env)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fw_vs_baselines.png"), dpi=130)
    plt.close(fig)

    # 4. FW diagnostics: ||theta||/R, gamma, gap_rel over time
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    fwa1 = [s for s in fwa_all if abs(s["config"]["eta1"] - 1.0) < 1e-12]
    for fam, runs, cols in (("FW", abl, SCH_COLOR),
                            ("FW-Adam", fwa1, SCH_COLOR_ADAM)):
        for sch in SCHEDULES:
            c = cols[sch]
            for R, ls in ((5, ":"), (20, "-"), (50, "--")):
                ss = [s for s in runs if s["config"]["schedule"] == sch
                      and abs(s["config"]["radius"] - R) < 1e-9]
                if not ss:
                    continue
                x, m, _, _ = mean_curve(ss, y="theta_norm")
                axs[0].plot(x, m / R, color=c, ls=ls, label="%s %s R=%g" % (fam, sch, R))
                x, m, _, _ = mean_curve(ss, y="cos_prev")
                axs[1].plot(x, m, color=c, ls=ls)
                x, m, _, _ = mean_curve(ss, y="gap_rel")
                axs[2].plot(x, m, color=c, ls=ls)
    axs[0].set_ylabel("||theta_i|| / R")
    axs[1].set_ylabel("cos(LMO input k, k-1)")
    axs[2].set_ylabel("relative FW gap  V_hat / (R ||F_hat||)")
    for ax in axs:
        ax.set_xlabel("env steps")
    axs[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fw_diagnostics.png"), dpi=130)
    plt.close(fig)
    # 6. FW-Adam vs FW vs baselines, as a function of R (eta1 = 1) + best curves
    if fwa_grid:
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
        ax = axs[0]
        for sch in SCHEDULES:
            c = SCH_COLOR[sch]
            rs = [R for R in RADII if fwa_grid.get((sch, 1.0, R))]
            ax.plot(rs, [_q(fwa_grid[(sch, 1.0, R)], .5) for R in rs], "s-", color=c,
                    label="FW-Adam %s" % sch)
            ax.fill_between(rs, [_q(fwa_grid[(sch, 1.0, R)], .25) for R in rs],
                            [_q(fwa_grid[(sch, 1.0, R)], .75) for R in rs], color=c, alpha=.12)
            ax.plot(RADII, [_q(grid.get((sch, R), []), .5) for R in RADII], "o:", color=c,
                    alpha=.6, label="FW %s" % sch)
        for opt, ls in (("adam", "--"), ("eg", "-.")):
            ss = [s[METRIC] for s in base if s["config"]["optimizer"] == opt]
            if ss:
                ax.axhline(_q(ss, .5), ls=ls, color="gray", label=opt)
        if first:
            ax.axhline(np.mean(first), color="k", lw=.8, alpha=.5, label="untrained policy")
        ax.set_xlabel("radius R"); ax.set_ylabel(LABEL)
        ax.set_title("eta1 = 1 (paper's gamma_1)")
        ax.legend(fontsize=7)
        # learning curves: best FW-Adam cell, best FW cell, adam, eg
        ax = axs[1]
        allfw = dict(eta_grid)
        allfw.update({(sch, 1.0, R): v for (sch, R), v in grid.items()})
        kb = max(fwa_grid, key=lambda c: _q(fwa_grid[c], .5))
        kf = max((c for c in allfw if allfw[c]), key=lambda c: _q(allfw[c], .5))

        def pick(group, opt, c):
            return [s for s in group if s["config"]["optimizer"] == opt
                    and s["config"]["schedule"] == c[0]
                    and abs(s["config"]["eta1"] - c[1]) < 1e-12
                    and abs(s["config"]["radius"] - c[2]) < 1e-9]
        curves = [("FW-Adam %s eta1=%g R=%g" % kb, pick(fwa, "fw_adam", kb)),
                  ("FW %s eta1=%g R=%g" % kf, pick(abl + eta, "fw", kf))]
        for opt in ("adam", "eg"):
            curves.append((opt, [s for s in base if s["config"]["optimizer"] == opt]))
        for name, ss in curves:
            if ss:
                x, m, _, _ = mean_curve(ss)
                ax.plot(x, m, lw=1.3, ls="-" if name.startswith("FW") else "--", label=name)
        ax.set_xlabel("env steps"); ax.set_ylabel("train %s (smoothed, median)" % CURVE_Y)
        ax.set_title("best cells")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "fw_adam.png"), dpi=130)
        plt.close(fig)

    # 7. env-specific pictures ------------------------------------------------ #
    fwa_best = {}
    for sch in SCHEDULES:
        cand = [c for c in fwa_grid if c[0] == sch and fwa_grid[c]]
        if cand:
            fwa_best[sch] = max(cand, key=lambda c: _q(fwa_grid[c], .5))

    def method_sets():
        """name -> runs: every baseline + best FW / FW-Adam cell per schedule."""
        out = []
        for opt in BASELINES:
            ss = [s for s in base if s["config"]["optimizer"] == opt]
            if ss:
                out.append((opt, ss))
        for sch in SCHEDULES:
            rs = [R for R in RADII if grid.get((sch, R))]
            if rs:
                Rb = max(rs, key=lambda R: _q(grid[(sch, R)], .5))
                out.append(("FW %s R=%g" % (sch, Rb),
                            [s for s in abl if s["config"]["schedule"] == sch
                             and abs(s["config"]["radius"] - Rb) < 1e-9]))
            if sch in fwa_best:
                c = fwa_best[sch]
                out.append(("FW-Adam %s eta1=%g R=%g" % c,
                            [s for s in fwa if s["config"]["schedule"] == c[0]
                             and abs(s["config"]["eta1"] - c[1]) < 1e-12
                             and abs(s["config"]["radius"] - c[2]) < 1e-9]))
        return out

    if a.env in ("rps", "biased_rps"):
        # final mixed strategy of player 0 at the first move (obs = "none"), on
        # the probability simplex; the star is the Nash equilibrium
        nash = (np.array([0.25, 0.5, 0.25]) if a.env == "biased_rps"
                else np.full(3, 1.0 / 3.0))
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])

        def xy(p):
            return np.asarray(p) @ corners
        sets = method_sets()
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        ax.plot(*np.vstack([corners, corners[:1]]).T, color="k", lw=.8)
        for (lab, pos) in zip(("Rock", "Paper", "Scissors"), corners):
            ax.annotate(lab, pos, textcoords="offset points",
                        xytext=(0, -14 if pos[1] == 0 else 6), ha="center", fontsize=9)
        ax.plot(*xy(np.full(3, 1 / 3)), "+", color="gray", ms=12, label="uniform")
        ax.plot(*xy(nash), "*", color="gold", mec="k", ms=18, label="Nash", zorder=5)
        cmap = plt.get_cmap("tab20")
        for j, (name, ss) in enumerate(sets):
            pts = np.array([xy(np.array(s["policy_table_last"])[0, 3]) for s in ss
                            if "policy_table_last" in s])
            if len(pts):
                mk = "s" if name.startswith("FW") else "o"
                ax.scatter(pts[:, 0], pts[:, 1], s=55 if mk == "s" else 30, marker=mk,
                           color=cmap(j % 20), edgecolor="k", lw=.4, label=name, zorder=4)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title("%s: final strategy of player 0 (first move), one point per seed" % a.env)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "strategy_simplex.png"), dpi=130,
                    bbox_inches="tight")
        plt.close(fig)

    if a.env == "simple_tag":
        sets = method_sets()
        names = [n for n, _ in sets]
        pred = [[s["pred_vs_ref"] for s in ss] for _, ss in sets]
        prey = [[s["prey_vs_ref"] for s in ss] for _, ss in sets]
        y = np.arange(len(names))
        fig, axs = plt.subplots(1, 2, figsize=(12, 0.35 * len(names) + 1.8), sharey=True)
        for ax, vals, title in ((axs[0], pred, "predators vs untrained prey (higher = better)"),
                                (axs[1], prey, "prey vs untrained predators (higher = better)")):
            med = [_q(v, .5) for v in vals]
            err = np.array([[m - _q(v, .25), _q(v, .75) - m] for m, v in zip(med, vals)]).T
            cols = ["#d62728" if n.startswith("FW") else "#7f7f7f" for n in names]
            ax.barh(y, med, xerr=err, color=cols, alpha=.8)
            ax.set_title(title, fontsize=9)
        ref = init_reference_parts(a.env, range(1, a.seeds + 1))
        if ref:
            axs[0].axvline(ref[0], color="k", lw=.8, ls="--", label="untrained")
            axs[1].axvline(ref[1], color="k", lw=.8, ls="--", label="untrained")
            axs[0].legend(fontsize=7)
        axs[0].set_yticks(y); axs[0].set_yticklabels(names, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "tag_cross_play.png"), dpi=130)
        plt.close(fig)

    # 5. eta1 sweep
    if eta_grid:
        fig, axs = plt.subplots(1, len(ETA_SCHEDULES), figsize=(13, 4), sharey=True)
        xs = (1.0,) + ETA1S
        for ax, sch in zip(axs, ETA_SCHEDULES):
            for R, c in zip(ETA_RADII, ("#2ca02c", "#1f77b4", "#d62728")):
                med = [_q(eta_grid.get((sch, e, R), []), .5) for e in xs]
                lo = [_q(eta_grid.get((sch, e, R), []), .25) for e in xs]
                hi = [_q(eta_grid.get((sch, e, R), []), .75) for e in xs]
                ax.plot(xs, med, "o-", color=c, label="FW R=%g" % R)
                ax.fill_between(xs, lo, hi, color=c, alpha=.15)
                fx = [e for e in xs if fwa_grid.get((sch, e, R))]
                if fx:                                   # FW-Adam on the same cells
                    ax.plot(fx, [_q(fwa_grid[(sch, e, R)], .5) for e in fx], "s--",
                            color=c, mfc="white", label="FW-Adam R=%g" % R)
            for opt, ls in (("adam", "--"), ("gda", ":")):
                ss = [s[METRIC] for s in base if s["config"]["optimizer"] == opt]
                if ss:
                    ax.axhline(_q(ss, .5), ls=ls, color="gray", label=opt)
            if first:
                ax.axhline(np.mean(first), color="k", lw=.8, alpha=.5, label="untrained policy")
            ax.set_xscale("log")
            ax.set_xlabel("eta1 = gamma_1")
            ax.set_title("FW %s%s" % (sch, " (outside theorem)" if sch == "constant" else ""))
        axs[0].set_ylabel(LABEL)
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "fw_eta1_sweep.png"), dpi=130)
        plt.close(fig)
    print("figures -> %s" % figdir)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("tune", "ablation", "baselines", "extra", "eta", "fwadam",
                                       "report", "all"))
    ap.add_argument("--env", default="simple_spread")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--tune-steps", type=int, default=100_000)
    ap.add_argument("--radii", type=float, nargs="*", default=None,
                    help="subset of R for the ablation stage")
    ap.add_argument("--lr-from", default=None,
                    help="baselines stage: take the tuned lr of this env instead")
    a = ap.parse_args()
    set_env(a.env)
    if a.stage in ("tune", "all"):
        stage_tune(a)
    if a.stage in ("ablation", "all"):
        stage_ablation(a)
    if a.stage in ("baselines", "all"):
        stage_baselines(a)
    if a.stage in ("extra", "all"):
        stage_extra(a)
    if a.stage in ("eta", "all"):
        stage_eta(a)
    if a.stage == "fwadam":                      # extension, not part of "all"
        stage_fwadam(a)
    if a.stage in ("report", "all"):
        stage_report(a)


if __name__ == "__main__":
    main()
