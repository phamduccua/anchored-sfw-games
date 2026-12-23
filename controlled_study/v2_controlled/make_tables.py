"""Tables and figure of the controlled anchor study (reads <results>/Controlled_v2/*.jsonl).

    python make_tables.py [--out DIR] [--results-dir DIR]
        writes DIR/tables/ctrl_*.tex, DIR/figures/ctrl_phase*.pdf and DIR/ctrl_summary.json
        (default DIR: <repo>/paper_outputs; <results>: --results-dir, $SFW_RESULTS or
        <repo>/results).  The Zenodo copy of ctrl_summary.json is left unchanged.
Statistics: IQM over seeds, 95% percentile bootstrap CI of the IQM (5000 resamples, seed 0),
probability of improvement P(X < Y) (lower NashConv is better; Mann-Whitney estimate, ties 1/2).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(os.environ.get("SFW_RESULTS") or os.path.join(REPO, "results"), "Controlled_v2")
METHODS = [("fw_adam", "SGFW (FW-Adam)"), ("fw_avg", "SGFW-avg ($\\rho_k=k^{-2/3}$)"),
           ("fw", "FW (Hough)"), ("pgd", "Projected SGD (same balls)"),
           ("adam_anc", "Adam + anchor penalty"), ("adamw", "AdamW (decay to 0)"),
           ("adam_ent", "Adam + entropy (to uniform)"), ("adam", "Adam")]
NAME = dict(METHODS)


def iqm(x):
    return float(stats.trim_mean(np.asarray(x, float), 0.25))


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [iqm(rng.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def p_improve(x, y):
    """P(X < Y) for independent draws (lower is better)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.mean([(xi < yj) + 0.5 * (xi == yj) for xi in x for yj in y]))


def fmt(v):
    if not np.isfinite(v):
        return "--"
    if v >= 1:
        return "%.2f" % v
    if v >= 0.01:
        return "%.3f" % v
    if v >= 0.001:
        return "%.4f" % v
    e = int(np.floor(np.log10(v)))
    return "$%.1f{\\cdot}10^{%d}$" % (v / 10 ** e, e)


def tv(beta):
    p = np.array([1, beta, 1]) / (beta + 2)
    return 0.5 * np.abs(p - 1 / 3).sum()


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def matrix_tables(out, gain=2.0, sfx=""):
    rep = [r for r in load(os.path.join(R, "matrix_report.jsonl")) if r["gain"] == gain]
    sel = json.load(open(os.path.join(R, "matrix_selected.json")))
    betas = sorted({r["beta"] for r in rep})
    S = {}
    for b in betas:
        for m, _ in METHODS:
            v = [r["nashconv"] for r in rep if r["beta"] == b and r["method"] == m]
            k = "%g|%g|%s" % (b, gain, m)
            if len(v) < 10 or k not in sel or json.dumps(sel[k]["cfg"], sort_keys=True) not in \
                    {json.dumps(r["cfg"], sort_keys=True) for r in rep if r["beta"] == b and r["method"] == m}:
                continue
            v = [r["nashconv"] for r in rep if r["beta"] == b and r["method"] == m
                 and json.dumps(r["cfg"], sort_keys=True) == json.dumps(sel[k]["cfg"], sort_keys=True)]
            lo, hi = boot_ci(v)
            pol = np.mean([r["policy"][0] for r in rep if r["beta"] == b and r["method"] == m
                           and json.dumps(r["cfg"], sort_keys=True) == json.dumps(sel[k]["cfg"], sort_keys=True)], axis=0)
            S[(b, m)] = dict(vals=v, iqm=iqm(v), lo=lo, hi=hi, median=float(np.median(v)),
                             tune_median=sel[k]["tune_median"],
                             cfg=sel[k]["cfg"], edge=sel[k]["on_edge"], n_cfg=sel[k]["n_configs"],
                             mean_policy=pol.tolist())
    # main table
    L = ["\\begin{tabular}{l" + "c" * len(betas) + "}", "\\toprule",
         "& \\multicolumn{%d}{c}{$\\beta$ (TV distance of $p^\\star$ from uniform play)}\\\\" % len(betas),
         "Method & " + " & ".join("%g (%.2f)" % (b, tv(b)) for b in betas) + "\\\\", "\\midrule"]
    best = {b: min((S[(b, m)]["iqm"], m) for m, _ in METHODS if (b, m) in S) for b in betas}
    for m, nm in METHODS:
        cells = []
        for b in betas:
            if (b, m) not in S:
                cells.append("--")
                continue
            s = S[(b, m)]
            bv, bm = best[b]
            txt = fmt(s["iqm"])
            if m == bm:
                txt = ("$\\mathbf{%s}$" % txt.strip("$")) if txt.startswith("$") else "\\textbf{%s}" % txt
            elif s["lo"] <= S[(b, bm)]["hi"]:
                txt = "\\underline{%s}" % txt
            cells.append("\\begin{tabular}[t]{@{}c@{}}%s\\\\[-1pt]{\\scriptsize[%s, %s]}\\end{tabular}"
                         % (txt, fmt(s["lo"]), fmt(s["hi"])))
        L.append(nm + " & " + " & ".join(cells) + "\\\\")
        if m == "fw":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "tables", "ctrl_matrix%s.tex" % sfx), "w").write("\n".join(L) + "\n")
    # probability of improvement of SGFW over each control
    L = ["\\begin{tabular}{l" + "c" * len(betas) + "}", "\\toprule",
         "$P(\\text{SGFW}<X)$ & " + " & ".join("$\\beta=%g$" % b for b in betas) + "\\\\", "\\midrule"]
    pim = {}
    for m, nm in METHODS[1:]:
        cells = []
        for b in betas:
            if (b, m) in S and (b, "fw_adam") in S:
                p = p_improve(S[(b, "fw_adam")]["vals"], S[(b, m)]["vals"])
                pim["%g|%s" % (b, m)] = p
                cells.append(("\\textbf{%.2f}" if p >= 0.75 else "%.2f") % p)
            else:
                cells.append("--")
        L.append(nm + " & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "tables", "ctrl_pimprove%s.tex" % sfx), "w").write("\n".join(L) + "\n")
    # selected configurations
    def num(x):
        if x == 0:
            return "0"
        e = int(np.floor(np.log10(abs(x)) + 1e-9))
        m_ = x / 10 ** e
        if -2 <= e <= 3:
            return ("%g" % x)
        return ("%g{\\cdot}10^{%d}" % (round(m_, 3), e)) if abs(m_ - 1) > 1e-9 else "10^{%d}" % e

    def cfgtxt(m, c):
        if m.startswith("fw"):
            return "$c=%s$, %s, $R=%g$" % ("0" if c["centre"] == "0" else "\\theta_0",
                                          "$1/k$" if c["schedule"] == "harmonic" else "$1/(m\\log m)$", c["R"])
        if m == "pgd":
            return "lr $%s$, $c=%s$, $R=%g$" % (num(c["lr"]), "0" if c["centre"] == "0" else "\\theta_0", c["R"])
        extra = {"adamw": ("decay", "wd"), "adam_anc": ("$\\lambda$", "lam"), "adam_ent": ("$\\alpha$", "alpha")}
        t = "lr $%s$" % num(c["lr"])
        if m in extra:
            t += ", %s $%s$" % (extra[m][0], num(c[extra[m][1]]))
        return t
    L = ["\\begin{table*}[!htbp]", "\\centering\\scriptsize",
         "\\caption{Controlled study: configuration selected on seeds 100--102 for every game $\\beta$ "
         "(init gain %g), and number of configurations tried. $^\\dagger$: on the edge of a numeric grid.}" % gain,
         "\\label{tab:ctrl-sel%s}" % sfx.replace("_", "-"), "\\setlength{\\tabcolsep}{2pt}",
         "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.3cm}c" + ">{\\raggedright\\arraybackslash}p{2.45cm}" * len(betas) + "}", "\\toprule",
         "Method & \\#cfg & " + " & ".join("$\\beta=%g$" % b for b in betas) + "\\\\", "\\midrule"]
    for m, nm in METHODS:
        cells = []
        n = ""
        for b in betas:
            if (b, m) in S:
                s = S[(b, m)]
                n = str(s["n_cfg"])
                cells.append(cfgtxt(m, s["cfg"]) + ("$^\\dagger$" if s["edge"] else ""))
            else:
                cells.append("--")
        L.append(nm + " & " + n + " & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(out, "tables", "ctrl_selected%s.tex" % sfx), "w").write("\n".join(L) + "\n")
    return S, pim, betas


def phase_figure(out, S, betas, sfx=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})
    sty = {"fw_adam": ("tab:blue", "-", "o"), "fw_avg": ("tab:cyan", "--", "s"),
           "fw": ("tab:gray", "-.", "x"), "pgd": ("tab:purple", "-", "v"),
           "adam_anc": ("tab:green", "--", "D"), "adamw": ("tab:red", "-", "^"),
           "adam_ent": ("tab:orange", ":", "P"), "adam": ("black", ":", "*")}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
    xs = [tv(b) for b in betas]
    for m, nm in METHODS:
        y = [S[(b, m)]["iqm"] if (b, m) in S else np.nan for b in betas]
        lo = [S[(b, m)]["lo"] if (b, m) in S else np.nan for b in betas]
        hi = [S[(b, m)]["hi"] if (b, m) in S else np.nan for b in betas]
        c, ls, mk = sty[m]
        lab = nm.replace("$\\rho_k=k^{-2/3}$", r"$\rho_k=k^{-2/3}$")
        ax[0].plot(xs, y, color=c, ls=ls, marker=mk, ms=3.5, lw=1, label=lab)
        ax[0].fill_between(xs, lo, hi, color=c, alpha=0.10, lw=0)
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"TV distance of $p^\star(\beta)$ from uniform play")
    ax[0].set_ylabel("NashConv (IQM, 10 seeds)")
    ax[0].set_title("final NashConv", fontsize=8)
    # distance of the learned policy of player 1 from uniform play vs from the equilibrium
    for m in ("fw_adam", "adamw", "adam_anc", "pgd", "adam"):
        c, ls, mk = sty[m]
        d_eq = [0.5 * np.abs(np.array(S[(b, m)]["mean_policy"]) - np.array([1, b, 1]) / (b + 2)).sum()
                if (b, m) in S else np.nan for b in betas]
        ax[1].plot(xs, d_eq, color=c, ls=ls, marker=mk, ms=3.5, lw=1)
    ax[1].plot(xs, xs, color="0.5", lw=0.8, ls=(0, (1, 1)))
    ax[1].text(0.72 * xs[-1], 0.78 * xs[-1], "policy = uniform play", fontsize=6, rotation=33, color="0.4")
    ax[1].set_xlabel(r"TV distance of $p^\star(\beta)$ from uniform play")
    ax[1].set_ylabel("TV(mean learned policy, $p^\\star$)")
    ax[1].set_title("where the policy ends", fontsize=8)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(out, "figures", "ctrl_phase%s.pdf" % sfx))
    plt.close(fig)


def kuhn_table(out):
    rows = load(os.path.join(R, "kuhn_anchor.jsonl"))
    if not rows or not os.path.exists(os.path.join(R, "kuhn_selected.json")):
        return {}
    sel = json.load(open(os.path.join(R, "kuhn_selected.json")))
    names = [("sgfw_ma", "SGFW-MA"), ("sgfw", "SGFW (FW-Adam)"), ("adam_anc", "Adam + anchor penalty"),
             ("adamw", "AdamW (decay to 0)"), ("adam", "Adam"), ("mmd", "MMD (specialized)")]
    K = {}
    for n, _ in names:
        v = [r["nashconv"] for r in rows if r["name"] == n and r["seed"] <= 10]
        if len(v) == 10:
            lo, hi = boot_ci(v)
            K[n] = dict(vals=v, iqm=iqm(v), lo=lo, hi=hi)
    L = ["\\begin{tabular}{lccc}", "\\toprule",
         "Method & NashConv (IQM [95\\% CI]) & $P(\\text{SGFW}<X)$ & $P(\\text{SGFW-MA}<X)$\\\\", "\\midrule"]
    for n, nm in names:
        if n not in K:
            continue
        s = K[n]
        p1 = "--" if n == "sgfw" or "sgfw" not in K else "%.2f" % p_improve(K["sgfw"]["vals"], s["vals"])
        p2 = "--" if n == "sgfw_ma" or "sgfw_ma" not in K else "%.2f" % p_improve(K["sgfw_ma"]["vals"], s["vals"])
        L.append("%s & %s [%s, %s] & %s & %s\\\\" % (nm, fmt(s["iqm"]), fmt(s["lo"]), fmt(s["hi"]), p1, p2))
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "tables", "ctrl_kuhn.tex"), "w").write("\n".join(L) + "\n")
    K["_selected"] = sel
    return K


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "paper_outputs"))
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: $SFW_RESULTS or "
                         "<repo>/results)")
    a = ap.parse_args()
    if a.results_dir:
        R = os.path.join(os.path.abspath(a.results_dir), "Controlled_v2")
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    summ = {}
    for gain, sfx in ((2.0, ""), (0.01, "_g001")):
        if not any(r["gain"] == gain for r in load(os.path.join(R, "matrix_report.jsonl"))):
            continue
        S, pim, betas = matrix_tables(a.out, gain, sfx)
        if S:
            phase_figure(a.out, S, betas, sfx)
        summ["matrix_gain%g" % gain] = {"%g|%s" % k: v for k, v in S.items()}
        summ["pimprove_gain%g" % gain] = pim
        rat = np.array([v["median"] / v["tune_median"] for v in S.values() if v["tune_median"] > 0])
        summ["selection_noise_gain%g" % gain] = dict(
            n_cells=int(len(rat)), median_ratio=float(np.median(rat)), frac_above_1p5=float(np.mean(rat > 1.5)),
            max_ratio=float(rat.max()), min_ratio=float(rat.min()),
            n_edge=int(sum(1 for v in S.values() if v["edge"])))
    K = kuhn_table(a.out)
    summ["kuhn"] = K
    json.dump(summ, open(os.path.join(a.out, "ctrl_summary.json"), "w"), indent=1, default=float)
    print("written", [k for k in summ], len([k for k in K if not k.startswith("_")]), "kuhn rows")
