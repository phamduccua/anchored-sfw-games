"""Tables and summary of the v3 attribution study (controlled study on A_beta).

    python make_tables_v3.py [--out DIR] [--results-dir DIR]
        -> DIR/tables/attr_*.tex, DIR/attr_summary.json, DIR/attr_cells.csv
           (default DIR: <repo>/paper_outputs; the Zenodo copies are left unchanged)

Reads Controlled_v2/matrix_report.jsonl (v2 runs, seeds 1-10, old methods),
Controlled_v2/matrix_selected.json, Attribution_v3/attr_report.jsonl (new methods, seeds 1-10),
Attribution_v3/rep_report.jsonl (all methods, fresh seeds 11-20), Attribution_v3/attr_selected.json,
all under <results> = --results-dir, $SFW_RESULTS or <repo>/results.
Statistics as in make_tables.py: IQM = 25% trimmed mean, 95% percentile bootstrap CI of the IQM
(5000 resamples, seed 0), P(X<Y) = Mann-Whitney estimate with ties 1/2.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.environ.get("SFW_RESULTS") or os.path.join(REPO, "results")
R2, R3 = os.path.join(RESULTS, "Controlled_v2"), os.path.join(RESULTS, "Attribution_v3")
OUTDIR = os.path.join(REPO, "paper_outputs")
T = os.path.join(OUTDIR, "tables")
BETAS = (1.0, 1.5, 2.0, 3.0, 5.0)
GAINS = (2.0, 0.01)
GROUPS = [
    ("Reference", [("untrained", "Untrained policy (no update)"), ("adam", "Adam")]),
    ("SGFW and its parts removed one at a time", [
        ("fw_adam", "SGFW: normalized Adam step + decay to $c$ + decaying $\\gamma_k$"),
        ("fw_nonorm", "\\quad without normalization"),
        ("fw_noanc", "\\quad without decay to the anchor"),
        ("adam_sched", "\\quad without both (Adam, schedule $\\gamma_k$)"),
        ("fw_ma", "\\quad with a moving anchor (SGFW-MA)")]),
    ("Anchor mechanisms with a constant step", [
        ("adamw", "AdamW, decay to $0$"),
        ("adamw_anc", "AdamW, decay to $\\theta_0$"),
        ("adam_anc", "Adam + penalty to $\\theta_0$"),
        ("pgd", "Projected SGD (same balls)"),
        ("proj_adam", "Projected Adam (same balls)"),
        ("adam_ent", "Adam + entropy (to uniform)")]),
    ("Iterate averaging", [("adam_polyak", "Adam, uniform average of iterates")]),
    ("Other FW members", [("fw_avg", "SGFW-avg ($\\rho_k=k^{-2/3}$)"), ("fw", "FW (Hough)")]),
]
METHODS = [m for _, g in GROUPS for m, _ in g]
NAME = {m: n for _, g in GROUPS for m, n in g}
OLD = ("fw", "fw_avg", "fw_adam", "adam", "adamw", "adam_anc", "pgd", "adam_ent")


def iqm(x):
    return float(stats.trim_mean(np.asarray(x, float), 0.25))


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [iqm(rng.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def p_improve(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.mean((x[:, None] < y[None]) + 0.5 * (x[:, None] == y[None])))


def fmt(v):
    if not np.isfinite(v):
        return "--"
    if v >= 1:
        return "%.2f" % v
    if v >= 0.01:
        return "%.3f" % v
    if v >= 0.001:
        return "%.4f" % v
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(v)))
    return "$%.1f{\\cdot}10^{%d}$" % (v / 10 ** e, e)


def tv(beta):
    p = np.array([1, beta, 1]) / (beta + 2)
    return 0.5 * np.abs(p - 1 / 3).sum()


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def ck(c):
    return json.dumps(c, sort_keys=True)


def collect():
    sel2 = json.load(open(os.path.join(R2, "matrix_selected.json")))
    sel3 = json.load(open(os.path.join(R3, "attr_selected.json")))
    sel = dict(sel2, **sel3)
    v2 = load(os.path.join(R2, "matrix_report.jsonl"))
    a3 = load(os.path.join(R3, "attr_report.jsonl"))
    rep = load(os.path.join(R3, "rep_report.jsonl"))
    V = {}          # (seedset, gain, beta, method) -> values

    def add(rows, seedset, methods):
        for r in rows:
            m = r["method"]
            if m not in methods:
                continue
            k = "%g|%g|%s" % (r["beta"], r["gain"], m)
            if k not in sel or ck(r["cfg"]) != ck(sel[k]["cfg"]):
                continue                       # superseded selections of v1 stay out
            V.setdefault((seedset, r["gain"], r["beta"], m), {})[r["seed"]] = r
    add(v2, "s1-10", OLD)
    add(a3, "s1-10", tuple(m for m in METHODS if m not in OLD + ("untrained",)))
    add(rep, "s11-20", tuple(METHODS))
    # untrained: NashConv of the initial policy, read from the Adam runs of the same seeds
    for ss in ("s1-10", "s11-20"):
        for g in GAINS:
            for b in BETAS:
                runs = V.get((ss, g, b, "adam"), {})
                V[(ss, g, b, "untrained")] = {s: dict(nashconv=r["nashconv_init"]) for s, r in runs.items()}
    return V, sel


def summarise(V, sel):
    S = {}
    for (ss, g, b, m), runs in V.items():
        vals = [runs[s]["nashconv"] for s in sorted(runs)]
        if not vals:
            continue
        lo, hi = boot_ci(vals)
        k = "%g|%g|%s" % (b, g, m)
        S[(ss, g, b, m)] = dict(n=len(vals), vals=vals, iqm=iqm(vals), lo=lo, hi=hi,
                                median=float(np.median(vals)),
                                cfg=sel.get(k, {}).get("cfg"), edge=sel.get(k, {}).get("on_edge"),
                                n_cfg=sel.get(k, {}).get("n_configs"))
    return S


def table(S, ss, g, path):
    L = ["\\begin{tabular}{l" + "c" * len(BETAS) + "}", "\\toprule",
         "& \\multicolumn{%d}{c}{$\\beta$ (TV distance of $p^\\star$ from uniform play)}\\\\" % len(BETAS),
         "Method & " + " & ".join("%g (%.2f)" % (b, tv(b)) for b in BETAS) + "\\\\"]
    trained = [m for m in METHODS if m != "untrained"]
    best = {b: min((S[(ss, g, b, m)]["iqm"], m) for m in trained if (ss, g, b, m) in S) for b in BETAS}
    for head, grp in GROUPS:
        L += ["\\midrule", "\\multicolumn{%d}{l}{\\emph{%s}}\\\\" % (len(BETAS) + 1, head)]
        for m, nm in grp:
            cells = []
            for b in BETAS:
                s = S.get((ss, g, b, m))
                if s is None:
                    cells.append("--")
                    continue
                txt = fmt(s["iqm"])
                bm = best[b][1]
                if m == bm:
                    txt = ("$\\mathbf{%s}$" % txt.strip("$")) if txt.startswith("$") else "\\textbf{%s}" % txt
                elif m != "untrained" and s["lo"] <= S[(ss, g, b, bm)]["hi"]:
                    txt = "\\underline{%s}" % txt
                edge = "$^\\dagger$" if s.get("edge") else ""
                cells.append("\\begin{tabular}[t]{@{}c@{}}%s%s\\\\[-1pt]{\\scriptsize[%s, %s]}\\end{tabular}"
                             % (txt, edge, fmt(s["lo"]), fmt(s["hi"])))
            L.append(nm + " & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def pimp_table(S, ss, g, path):
    L = ["\\begin{tabular}{l" + "c" * len(BETAS) + "}", "\\toprule",
         "$P(\\text{SGFW}<X)$ & " + " & ".join("$\\beta=%g$" % b for b in BETAS) + "\\\\", "\\midrule"]
    P = {}
    for m in METHODS:
        if m == "fw_adam":
            continue
        cells = []
        for b in BETAS:
            a, x = S.get((ss, g, b, "fw_adam")), S.get((ss, g, b, m))
            if a is None or x is None:
                cells.append("--")
                continue
            p = p_improve(a["vals"], x["vals"])
            P["%g|%s" % (b, m)] = p
            cells.append(("\\textbf{%.2f}" if p >= 0.75 or p <= 0.25 else "%.2f") % p)
        L.append(NAME[m].replace("\\quad ", "SGFW ") + " & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")
    return P


def replication(S):
    """Old and new methods: seeds 1-10 vs fresh seeds 11-20 with the same frozen selection."""
    out = {}
    for g in GAINS:
        for b in BETAS:
            a = [(m, S[("s1-10", g, b, m)]["iqm"], S[("s11-20", g, b, m)]["iqm"]) for m in METHODS
                 if m != "untrained" and ("s1-10", g, b, m) in S and ("s11-20", g, b, m) in S]
            if len(a) < 3:
                continue
            x, y = np.array([t[1] for t in a]), np.array([t[2] for t in a])
            rho = stats.spearmanr(x, y).statistic
            ratio = y / np.maximum(x, 1e-12)
            best1, best2 = a[int(np.argmin(x))][0], a[int(np.argmin(y))][0]
            out["%g|%g" % (g, b)] = dict(n_methods=len(a), spearman=float(rho),
                                         median_ratio=float(np.median(ratio)),
                                         max_ratio=float(np.max(ratio)), min_ratio=float(np.min(ratio)),
                                         best_s1_10=best1, best_s11_20=best2)
    return out


def main():
    os.makedirs(T, exist_ok=True)
    V, sel = collect()
    S = summarise(V, sel)
    P = {}
    for g in GAINS:
        sfx = "g2" if g == 2.0 else "g001"
        for ss in ("s1-10", "s11-20"):
            tag = ss.replace("-", "_")
            table(S, ss, g, os.path.join(T, "attr_matrix_%s_%s.tex" % (sfx, tag)))
            P["%s|%g" % (ss, g)] = pimp_table(S, ss, g, os.path.join(T, "attr_pimprove_%s_%s.tex" % (sfx, tag)))
    rep = replication(S)
    summ = {"%s|%g|%g|%s" % k: {kk: vv for kk, vv in v.items()} for k, v in S.items()}
    json.dump(dict(cells=summ, pimprove=P, replication=rep), open(os.path.join(OUTDIR, "attr_summary.json"), "w"), indent=1)
    with open(os.path.join(OUTDIR, "attr_cells.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seeds", "gain", "beta", "method", "n", "iqm", "ci_lo", "ci_hi", "median", "cfg", "edge"])
        for (ss, g, b, m), s in sorted(S.items(), key=lambda kv: (kv[0][0], -kv[0][1], kv[0][2], METHODS.index(kv[0][3]))):
            w.writerow([ss, g, b, m, s["n"], "%.6g" % s["iqm"], "%.6g" % s["lo"], "%.6g" % s["hi"],
                        "%.6g" % s["median"], ck(s["cfg"]) if s["cfg"] else "", ";".join(s["edge"] or [])])
    return S, P, rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUTDIR, help="output folder (default: <repo>/paper_outputs)")
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: $SFW_RESULTS or <repo>/results)")
    a = ap.parse_args()
    if a.results_dir:
        RESULTS = os.path.abspath(a.results_dir)
        R2, R3 = os.path.join(RESULTS, "Controlled_v2"), os.path.join(RESULTS, "Attribution_v3")
    OUTDIR = os.path.abspath(a.out)
    T = os.path.join(OUTDIR, "tables")
    S, P, rep = main()
    for k, v in rep.items():
        print(k, v)
