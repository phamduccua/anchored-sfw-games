"""Direction 2 analysis: reads RAW run files only, checks integrity, writes tables + figures.

    python direction2/analyze.py            -> direction2_gpu/analysis/

Inputs : direction2_gpu/runs/<run_id>/{summary.json, metrics.csv, evals/*.json}, manifest.csv,
         direction2_gpu/exploratory/recenter/runs (exploratory section only).
Outputs: checks.json, tables (*.csv, *.md, *.tex), figures (*.pdf, *.png), dist_theta0.csv.

Statistics (protocol v1 section 8): IQM = 25% trimmed mean (scipy.stats.trim_mean(x, 0.25));
95% percentile bootstrap over seeds, 10,000 resamples, numpy seed 0; paired over seeds for D_s.
NashConv = expl0 + expl1 = 2 * exploitability (reported in separate columns, never mixed).
"""

import csv
import glob
import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "direction2_gpu")
RUNS = os.path.join(OUT, "runs")
XRUNS = os.path.join(OUT, "exploratory", "recenter", "runs")
AN = os.path.join(OUT, "analysis")
B = 10_000
REPORT_SEEDS = list(range(31, 41))
TUNE_SEEDS = [101, 102, 103]
CELL = (0.25, 1.0)
LABEL = {"ppo_sgfw": "PPO-SGFW", "ppo_projected": "PPO-projected", "ppo_adam": "PPO-Adam", "mmd": "MMD"}
COLOR = {"ppo_sgfw": "#d62728", "ppo_projected": "#1f77b4", "ppo_adam": "#2ca02c", "mmd": "#9467bd"}


# ----------------------------------------------------------------------------- stats
def trim_mean(x, p=0.25):
    x = np.sort(np.asarray(x, float))
    k = int(p * len(x))
    return float(x[k:len(x) - k].mean())


def boot_ci(x, stat=trim_mean, b=B, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(b, len(x)))
    vals = np.array([stat(x[i]) for i in idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fmt(v, d=3):
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"


# ----------------------------------------------------------------------------- loading
def parse_id(rid):
    parts = rid.split("__")
    d = dict(run_id=rid, game=parts[0], method=parts[1], hp=parts[2],
             seed=int(parts[3][1:]), steps=int(parts[4][1:]), version=parts[5])
    d["r"] = d["eta1"] = None
    d["recenter"] = 0
    if d["hp"].startswith("ctheta0"):
        for tok in d["hp"].split("_")[1:]:
            if tok.startswith("r") and not tok.startswith("rc"):
                d["r"] = float(tok[1:])
            elif tok.startswith("eta"):
                d["eta1"] = float(tok[3:])
            elif tok.startswith("rc"):
                d["recenter"] = int(tok[2:])
    return d


def load_run(path):
    rid = os.path.basename(path)
    d = parse_id(rid)
    d["dir"] = path
    sp = os.path.join(path, "summary.json")
    d["summary"] = json.load(open(sp)) if os.path.exists(sp) else None
    mp = os.path.join(path, "metrics.csv")
    d["metrics"] = list(csv.DictReader(open(mp))) if os.path.exists(mp) else []
    d["evals"] = {}
    for f in glob.glob(os.path.join(path, "evals", "*.json")):
        j = json.load(open(f))
        d["evals"][os.path.basename(f)[:-5]] = j
    return d


def nc(run, ms):
    """NashConv at milestone ms (0 -> raw init theta_raw_0)."""
    key = "step_0_raw_actor" if ms == 0 else f"step_{ms}"
    e = run["evals"].get(key)
    return None if e is None else e["nashconv"]


def ex(run, ms):
    key = "step_0_raw_actor" if ms == 0 else f"step_{ms}"
    e = run["evals"].get(key)
    return None if e is None else e["exploitability"]


def select(runs, game, method, seeds, steps, cell=None, recenter=0):
    out = {}
    for r in runs:
        if r["game"] != game or r["method"] != method or r["steps"] != steps or r["recenter"] != recenter:
            continue
        if r["seed"] not in seeds:
            continue
        if cell is not None and (r["r"], r["eta1"]) != cell:
            continue
        out[r["seed"]] = r
    return out


# ----------------------------------------------------------------------------- checks
def integrity(runs, manifest):
    checks = dict(errors=[], warnings=[])
    ids = [r["run_id"] for r in runs]
    checks["n_runs"] = len(runs)
    checks["unique_run_ids"] = len(ids) == len(set(ids))
    ev = [e for e in manifest]
    checks["manifest_events"] = {k: sum(1 for e in ev if e["event"] == k) for k in
                                 ("planned", "running", "completed", "failed")}
    for r in runs:
        s = r["summary"]
        if s is None or s.get("status") != "completed":
            checks["errors"].append(f"{r['run_id']}: not completed")
            continue
        if s["env_step"] < r["steps"]:
            checks["errors"].append(f"{r['run_id']}: env_step {s['env_step']} < {r['steps']}")
        need = ["step_0_raw_actor", f"step_{r['steps']}"]
        for k in need:
            if k not in r["evals"]:
                checks["errors"].append(f"{r['run_id']}: missing eval {k}")
        for k, e in r["evals"].items():
            vals = [e["nashconv"], e["exploitability"], e["expl0"], e["expl1"]]
            if not all(math.isfinite(v) for v in vals):
                checks["errors"].append(f"{r['run_id']}/{k}: non-finite metric")
            if abs(e["nashconv"] - 2 * e["exploitability"]) > 1e-9 or abs(e["nashconv"] - e["expl0"] - e["expl1"]) > 1e-9:
                checks["errors"].append(f"{r['run_id']}/{k}: NashConv != 2*exploitability")
            if e["nashconv"] < -1e-6:
                checks["errors"].append(f"{r['run_id']}/{k}: NashConv < 0")
        # final checkpoint evaluated == final network trained
        fin = r["evals"].get(f"step_{r['steps']}")
        if fin and fin["actor_hash"] != s["final_actor_hash"]:
            checks["errors"].append(f"{r['run_id']}: final eval hash != final actor hash")
        # theta_0 projected == theta_raw_0 for c = theta0
        if r["method"] in ("ppo_sgfw", "ppo_projected") and "step_0_actor" in r["evals"]:
            if r["evals"]["step_0_actor"]["actor_hash"] != r["evals"]["step_0_raw_actor"]["actor_hash"]:
                checks["errors"].append(f"{r['run_id']}: projection changed theta0 (c=theta0)")
    # per-phase seed counts
    phases = {
        "pttt_tuning": [(m, s, 2_000_000) for m in ("ppo_sgfw", "ppo_projected") for s in TUNE_SEEDS],
    }
    v1 = [r for r in runs if r["version"] == "v1"]
    cnt = {}
    for r in v1:
        key = (r["game"], r["method"], r["steps"], r["r"], r["eta1"])
        cnt.setdefault(key, set()).add(r["seed"])
    checks["seed_counts"] = {"|".join(str(x) for x in k): len(v) for k, v in sorted(cnt.items(), key=str)}
    for (g, m, st, rr, ee), seeds in cnt.items():
        want = 3 if st == 2_000_000 else 10
        if len(seeds) != want:
            checks["errors"].append(f"{g}/{m}/{st}/r{rr}/eta{ee}: {len(seeds)} seeds, expected {want}")
    # same init across the three PPO branches + identical counters SGFW vs projected
    for g, st in (("pttt", 10_000_000), ("dh3", 5_000_000)):
        sg = select(runs, g, "ppo_sgfw", REPORT_SEEDS, st, CELL)
        pj = select(runs, g, "ppo_projected", REPORT_SEEDS, st, CELL)
        ad = select(runs, g, "ppo_adam", REPORT_SEEDS, st)
        for s in REPORT_SEEDS:
            if s in sg and s in pj:
                a, b = sg[s], pj[s]
                for k in ("env_step", "rollouts", "ppo_learn_calls", "minibatch_backward", "actor_updates",
                          "critic_updates"):
                    if a["summary"][k] != b["summary"][k]:
                        checks["errors"].append(f"{g} s{s}: counter {k} differs SGFW/projected")
                h = {a["evals"]["step_0_raw_actor"]["actor_hash"], b["evals"]["step_0_raw_actor"]["actor_hash"]}
                if s in ad:
                    h.add(ad[s]["evals"]["step_0_raw_actor"]["actor_hash"])
                if len(h) != 1:
                    checks["errors"].append(f"{g} s{s}: PPO branches do not share theta_raw_0")
                if a["metrics"] and [m["milestone"] for m in a["metrics"]] != [m["milestone"] for m in b["metrics"]]:
                    checks["errors"].append(f"{g} s{s}: checkpoint milestones differ")
    checks["ok"] = not checks["errors"]
    return checks


# ----------------------------------------------------------------------------- distance to theta0
def dist_theta0(runs):
    """||theta_actor - theta_raw_0|| at each milestone. Ball runs: logged (c = theta0); Adam/MMD:
    computed from checkpoints if present, else read from the cached CSV."""
    path = os.path.join(AN, "dist_theta0.csv")
    cache = {}
    if os.path.exists(path):
        for row in csv.DictReader(open(path)):
            cache[(row["run_id"], int(row["milestone"]))] = float(row["dist_theta0"])
    rows = []
    for r in runs:
        if r["version"] != "v1" or r["steps"] == 2_000_000:
            continue
        for m in r["metrics"]:
            ms = int(m["milestone"])
            if r["method"] in ("ppo_sgfw", "ppo_projected"):
                d = float(m["dist_to_centre"])
            elif (r["run_id"], ms) in cache:
                d = cache[(r["run_id"], ms)]
            else:
                ck = os.path.join(r["dir"], "checkpoints", f"step_{ms}.pt")
                c0 = os.path.join(r["dir"], "checkpoints", "step_0_raw_actor.pt")
                if not (os.path.exists(ck) and os.path.exists(c0)):
                    continue
                import torch
                a = torch.load(ck, map_location="cpu", weights_only=False)["actor"]
                b = torch.load(c0, map_location="cpu", weights_only=False)["actor"]
                d = float(torch.sqrt(sum(((a[k].double() - b[k].double()) ** 2).sum() for k in b)))
            rows.append(dict(run_id=r["run_id"], game=r["game"], method=r["method"], seed=r["seed"],
                             milestone=ms, dist_theta0=d, R=m["R"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "game", "method", "seed", "milestone", "dist_theta0", "R"])
        w.writeheader()
        w.writerows(rows)
    return rows


# ----------------------------------------------------------------------------- tables
def write_table(name, header, rows, caption=""):
    with open(os.path.join(AN, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    txt = (f"**{caption}**\n\n" if caption else "") + "\n".join(md) + "\n"
    open(os.path.join(AN, name + ".md"), "w").write(txt)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("–", "--")  # noqa: E731
    tex = ["\\begin{tabular}{" + "l" * len(header) + "}", "\\hline",
           " & ".join(esc(h) for h in header) + " \\\\", "\\hline"]
    tex += [" & ".join(esc(c) for c in row) + " \\\\" for row in rows]
    tex += ["\\hline", "\\end{tabular}"]
    open(os.path.join(AN, name + ".tex"), "w").write("\n".join(tex) + "\n")
    return txt


def final_table(runs, game, steps, methods, name, caption):
    rows = []
    for m in methods:
        sel = select(runs, game, m, REPORT_SEEDS, steps, CELL if m in ("ppo_sgfw", "ppo_projected") else None)
        seeds = sorted(sel)
        f = np.array([nc(sel[s], steps) for s in seeds])
        e = f / 2
        i0 = np.array([nc(sel[s], 0) for s in seeds])
        lo, hi = boot_ci(f)
        elo, ehi = boot_ci(e)
        th = np.array([sel[s]["summary"]["time_train_s"] for s in seeds]) / 3600
        bw = sel[seeds[0]]["summary"]["minibatch_backward"]
        au = sel[seeds[0]]["summary"]["actor_updates"]
        rows.append([LABEL[m], len(seeds),
                     f"{trim_mean(f):.3f} [{lo:.3f}, {hi:.3f}]", f"{np.median(f):.3f}",
                     f"{f.min():.3f}–{f.max():.3f}",
                     f"{trim_mean(e):.3f} [{elo:.3f}, {ehi:.3f}]",
                     f"{np.median(i0):.3f}", f"{np.median(f / i0):.3f}",
                     f"{np.median(th):.2f}", bw, au])
    header = ["method", "n seeds", "NashConv IQM [95% CI]", "NashConv median", "NashConv min–max",
              "exploitability IQM [95% CI]", "NashConv init (median)", "final/init (median)",
              "train time h (median)", "minibatch backward", "actor updates"]
    return write_table(name, header, rows, caption)


def contrast(runs, game, steps, name, caption, cell=CELL, recenter=0, seeds=REPORT_SEEDS):
    sg = select(runs, game, "ppo_sgfw", seeds, steps, cell, recenter)
    pj = select(runs, game, "ppo_projected", seeds, steps, cell, recenter)
    common = sorted(set(sg) & set(pj))
    D = np.array([nc(sg[s], steps) - nc(pj[s], steps) for s in common])
    lo, hi = boot_ci(D)
    rows = [[s, f"{nc(sg[s], steps):.4f}", f"{nc(pj[s], steps):.4f}", f"{d:+.4f}"] for s, d in zip(common, D)]
    rows.append(["IQM [95% CI]", "", "", f"{trim_mean(D):+.4f} [{lo:+.4f}, {hi:+.4f}]"])
    rows.append(["median", "", "", f"{np.median(D):+.4f}"])
    rows.append(["seeds with D<0 (favours SGFW)", "", "", f"{int((D < 0).sum())}/{len(D)}"])
    txt = write_table(name, ["seed", "NashConv SGFW", "NashConv projected", "D_s = SGFW - projected"], rows, caption)
    return txt, dict(n=len(D), iqm=trim_mean(D), ci=[lo, hi], median=float(np.median(D)),
                     n_negative=int((D < 0).sum()), D=D.tolist())


def curve_table(runs, game, steps, methods, mss, name, caption):
    rows = []
    for m in methods:
        sel = select(runs, game, m, REPORT_SEEDS, steps, CELL if m in ("ppo_sgfw", "ppo_projected") else None)
        row = [LABEL[m]]
        for ms in mss:
            v = [nc(sel[s], ms) for s in sel if nc(sel[s], ms) is not None]
            row.append(f"{trim_mean(v):.3f} ({np.median(v):.3f})" if v else "-")
        rows.append(row)
    return write_table(name, ["method"] + [f"{ms / 1e6:g}M" for ms in mss], rows, caption)


def tuning_table(runs):
    rows = []
    rs = sorted({r["r"] for r in runs if r["version"] == "v1" and r["steps"] == 2_000_000})
    es = sorted({r["eta1"] for r in runs if r["version"] == "v1" and r["steps"] == 2_000_000})
    for rr in rs:
        for ee in es:
            row = [f"{rr:g}", f"{ee:g}"]
            meds = []
            for m in ("ppo_sgfw", "ppo_projected"):
                sel = select(runs, "pttt", m, TUNE_SEEDS, 2_000_000, (rr, ee))
                v = [nc(sel[s], 2_000_000) for s in sorted(sel)]
                meds.append(float(np.median(v)))
                row.append(", ".join(f"{x:.3f}" for x in v))
                row.append(f"{np.median(v):.3f}")
            row.append(f"{sum(meds):.3f}" + (" (selected)" if (rr, ee) == CELL else ""))
            rows.append(row)
    return write_table("table_tuning_pttt", ["r", "eta1", "SGFW per seed", "SGFW median", "projected per seed",
                                             "projected median", "sum of medians"], rows,
                       "PTTT tuning (seeds 101-103, 2M steps, exact NashConv); frozen rule: min sum of medians")


def exploratory_table(xruns, runs):
    rows = []
    allr = runs + xruns
    combos = [("ppo_sgfw", (0.25, 1.0)), ("ppo_projected", (0.25, 1.0)), ("ppo_sgfw", (1.0, 0.3))]
    for m, cell in combos:
        for k in (0, 500, 2000):
            sel = select(allr, "pttt", m, TUNE_SEEDS, 2_000_000, cell, k)
            if len(sel) < 3:
                continue
            v = [nc(sel[s], 2_000_000) for s in TUNE_SEEDS]
            if any(x is None for x in v):
                continue
            dist = []
            for s in TUNE_SEEDS:
                last = sel[s]["metrics"][-1]
                dd = float(last.get("dist_to_theta0") or last["dist_to_centre"])
                dist.append(f"{dd / float(last['R']):.2f}")
            rows.append([LABEL[m], f"{cell[0]:g}", f"{cell[1]:g}", "fixed (v1)" if k == 0 else k,
                         ", ".join(f"{x:.3f}" for x in v), f"{np.median(v):.3f}", ", ".join(dist),
                         sum(int(sel[s]["summary"]["zero_direction_count"]) for s in TUNE_SEEDS)])
    t1 = write_table("table_exploratory_recenter",
                     ["method", "r", "eta1", "K (recenter)", "NashConv @2M (s101, s102, s103)", "median",
                      "||theta - theta0|| / R", "zero-direction steps (sum)"], rows,
                     "EXPLORATORY (post hoc, outside protocol v1): moving anchor c <- theta every K actor steps")
    prow = []
    for k in (0, 500, 2000):
        sg = select(allr, "pttt", "ppo_sgfw", TUNE_SEEDS, 2_000_000, (0.25, 1.0), k)
        pj = select(allr, "pttt", "ppo_projected", TUNE_SEEDS, 2_000_000, (0.25, 1.0), k)
        if len(sg) == 3 and len(pj) == 3:
            D = [nc(sg[s], 2_000_000) - nc(pj[s], 2_000_000) for s in TUNE_SEEDS]
            prow.append(["fixed (v1)" if k == 0 else k, ", ".join(f"{d:+.3f}" for d in D),
                         f"{sum(d < 0 for d in D)}/3"])
    t2 = write_table("table_exploratory_recenter_paired", ["K", "D_s = SGFW - projected (s101, s102, s103)",
                                                            "seeds favouring SGFW"], prow,
                     "EXPLORATORY paired contrast at r = 0.25, eta1 = 1 (3 tuning seeds; no CI reported)")
    return t1 + "\n" + t2


# ----------------------------------------------------------------------------- figures
def figures(runs, dist_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def curves(game, steps, methods, mss, fname, title):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for m in methods:
            sel = select(runs, game, m, REPORT_SEEDS, steps, CELL if m in ("ppo_sgfw", "ppo_projected") else None)
            for s in sel:
                y = [nc(sel[s], ms) for ms in mss]
                ax.plot(np.array(mss) / 1e6, y, color=COLOR[m], alpha=0.18, lw=0.9)
            iq = [trim_mean([nc(sel[s], ms) for s in sel]) for ms in mss]
            ax.plot(np.array(mss) / 1e6, iq, color=COLOR[m], lw=2.4, marker="o", ms=4, label=LABEL[m])
        ax.set_xlabel("environment steps (millions)")
        ax.set_ylabel("exact NashConv (= 2 x exploitability)")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(AN, f"{fname}.{ext}"), dpi=160)
        plt.close(fig)

    pm = [0, 1_000_000, 2_000_000, 5_000_000, 10_000_000]
    curves("pttt", 10_000_000, ["ppo_sgfw", "ppo_projected", "ppo_adam", "mmd"], pm, "fig_curves_pttt",
           "Phantom TTT: 10 seeds (faint), IQM (bold); r=1/4, eta1=1")
    curves("dh3", 5_000_000, ["ppo_sgfw", "ppo_projected"], pm[:-1], "fig_curves_dh3",
           "Dark Hex 3: transfer of the PTTT cell, 10 seeds (faint), IQM (bold)")

    # wall-clock
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in ["ppo_sgfw", "ppo_projected", "ppo_adam", "mmd"]:
        sel = select(runs, "pttt", m, REPORT_SEEDS, 10_000_000, CELL if m in ("ppo_sgfw", "ppo_projected") else None)
        xs, ys = [0.0], [trim_mean([nc(sel[s], 0) for s in sel])]
        for ms in pm[1:]:
            t = [float(next(r for r in sel[s]["metrics"] if int(r["milestone"]) == ms)["time_train_s"]) / 3600
                 for s in sel]
            xs.append(float(np.median(t)))
            ys.append(trim_mean([nc(sel[s], ms) for s in sel]))
        ax.plot(xs, ys, color=COLOR[m], marker="o", lw=2, label=LABEL[m])
    ax.set_xlabel("training wall-clock (hours, median over seeds; 6 runs in parallel, 1 CPU thread each)")
    ax.set_ylabel("exact NashConv (IQM)")
    ax.set_title("Phantom TTT: NashConv vs training time")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(AN, f"fig_wallclock_pttt.{ext}"), dpi=160)
    plt.close(fig)

    # paired contrast dots
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4), sharey=False)
    for ax, (g, st, t) in zip(axs, (("pttt", 10_000_000, "PTTT (primary), 10M"), ("dh3", 5_000_000, "DH3 (transfer), 5M"))):
        sg = select(runs, g, "ppo_sgfw", REPORT_SEEDS, st, CELL)
        pj = select(runs, g, "ppo_projected", REPORT_SEEDS, st, CELL)
        s_ = sorted(set(sg) & set(pj))
        D = np.array([nc(sg[s], st) - nc(pj[s], st) for s in s_])
        lo, hi = boot_ci(D)
        ax.axhline(0, color="k", lw=0.8)
        ax.scatter(range(len(D)), D, color="#444", s=18, label="per seed")
        ax.axhspan(lo, hi, color="#d62728", alpha=0.15, label="95% bootstrap CI of IQM")
        ax.axhline(trim_mean(D), color="#d62728", lw=2, label=f"IQM = {trim_mean(D):+.3f}")
        ax.set_xticks(range(len(D)))
        ax.set_xticklabels(s_, fontsize=7)
        ax.set_xlabel("seed")
        ax.set_title(t)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("D_s = NashConv SGFW - projected")
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(AN, f"fig_contrast.{ext}"), dpi=160)
    plt.close(fig)

    # distance to theta0
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in ["ppo_sgfw", "ppo_projected", "ppo_adam", "mmd"]:
        rr = [d for d in dist_rows if d["game"] == "pttt" and d["method"] == m]
        if not rr:
            continue
        mss = sorted({d["milestone"] for d in rr})
        y = [np.median([d["dist_theta0"] for d in rr if d["milestone"] == ms]) for ms in mss]
        ax.plot(np.array(mss) / 1e6, y, color=COLOR[m], marker="o", lw=2, label=LABEL[m])
    R = float(next(d["R"] for d in dist_rows if d["method"] == "ppo_sgfw" and d["game"] == "pttt"))
    ax.axhline(R, color="k", ls="--", lw=1, label=f"R (r=1/4) = {R:.1f}")
    ax.axhline(4 * R, color="gray", ls=":", lw=1, label=f"R (r=1) = {4 * R:.1f}")
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("||theta_actor - theta_0|| (median over seeds)")
    ax.set_title("Phantom TTT: distance travelled from the anchor")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(AN, f"fig_distance_pttt.{ext}"), dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(AN, exist_ok=True)
    runs = [load_run(p) for p in sorted(glob.glob(os.path.join(RUNS, "*"))) if os.path.isdir(p)]
    xruns = [load_run(p) for p in sorted(glob.glob(os.path.join(XRUNS, "*"))) if os.path.isdir(p)]
    manifest = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"))))
    checks = integrity(runs, manifest)
    xchecks = integrity(xruns, list(csv.DictReader(open(os.path.join(OUT, "exploratory", "recenter",
                                                                     "manifest.csv")))))
    xchecks["errors"] = [e for e in xchecks["errors"] if "seeds, expected" not in e]
    xchecks["ok"] = not xchecks["errors"]
    dist_rows = dist_theta0(runs)

    parts = []
    parts.append(final_table(runs, "pttt", 10_000_000, ["ppo_sgfw", "ppo_projected", "ppo_adam", "mmd"],
                             "table_final_pttt", "PTTT, 10M env steps, seeds 31-40 (exact, last iterate)"))
    parts.append(final_table(runs, "dh3", 5_000_000, ["ppo_sgfw", "ppo_projected"],
                             "table_final_dh3", "DH3 transfer, 5M env steps, seeds 31-40 (cell chosen on PTTT)"))
    t, cp = contrast(runs, "pttt", 10_000_000, "table_contrast_pttt",
                     "PRIMARY contrast, PTTT, c = theta0, r = 1/4, eta1 = 1, 10M steps")
    parts.append(t)
    t, cd = contrast(runs, "dh3", 5_000_000, "table_contrast_dh3",
                     "Secondary contrast, DH3 transfer, 5M steps")
    parts.append(t)
    parts.append(curve_table(runs, "pttt", 10_000_000, ["ppo_sgfw", "ppo_projected", "ppo_adam", "mmd"],
                             [0, 1_000_000, 2_000_000, 5_000_000, 10_000_000], "table_curves_pttt",
                             "PTTT learning curve, NashConv IQM (median)"))
    parts.append(curve_table(runs, "dh3", 5_000_000, ["ppo_sgfw", "ppo_projected"],
                             [0, 1_000_000, 2_000_000, 5_000_000], "table_curves_dh3",
                             "DH3 learning curve, NashConv IQM (median)"))
    parts.append(tuning_table(runs))
    drows = []
    for m in ["ppo_sgfw", "ppo_projected", "ppo_adam", "mmd"]:
        rr = [d for d in dist_rows if d["game"] == "pttt" and d["method"] == m]
        row = [LABEL[m]]
        for ms in (1_000_000, 2_000_000, 5_000_000, 10_000_000):
            v = [d["dist_theta0"] for d in rr if d["milestone"] == ms]
            row.append(f"{np.median(v):.1f}" if v else "-")
        drows.append(row)
    parts.append(write_table("table_distance_pttt", ["method", "1M", "2M", "5M", "10M"], drows,
                             "PTTT: median ||theta - theta0|| (R = 11.9 for r = 1/4; ||theta0|| = 47.6)"))
    parts.append(exploratory_table(xruns, runs))
    figures(runs, dist_rows)

    res = dict(checks=checks, exploratory_checks=xchecks, primary_contrast_pttt=cp, contrast_dh3=cd)
    json.dump(res, open(os.path.join(AN, "checks_and_contrasts.json"), "w"), indent=2)
    open(os.path.join(AN, "ALL_TABLES.md"), "w").write("\n\n".join(parts))
    print("\n\n".join(parts))
    print("\nintegrity v1:", "OK" if checks["ok"] else checks["errors"][:20])
    print("integrity exploratory:", "OK" if xchecks["ok"] else xchecks["errors"][:20])
    print("manifest events:", checks["manifest_events"])
    sys.exit(0 if checks["ok"] else 1)


if __name__ == "__main__":
    main()
