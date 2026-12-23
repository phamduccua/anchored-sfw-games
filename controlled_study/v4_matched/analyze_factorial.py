"""Independent summaries of the fresh-seed v3 controls and matched v4 factorial."""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from run_factorial import BETAS, GAINS, RADII, SCHEDULES, CENTRES, UPDATES, SEEDS, OUT, RESULTS, REPO

HERE = Path(__file__).resolve().parent
# inputs: <results>/Attribution_v3/rep_report.jsonl and <results>/Factorial_v4/factorial_runs.jsonl
V3 = RESULTS / "Attribution_v3" / "rep_report.jsonl"
# outputs: <out>/tables/*.tex and <out>/factorial_summary.json (default <repo>/paper_outputs)
OUTDIR = REPO / "paper_outputs"
MANUSCRIPT = OUTDIR / "tables"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def iqm(x):
    return float(stats.trim_mean(np.asarray(x, dtype=float), 0.25))


def ci_iqm(x, seed=0, n=5000):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, size=(n, len(x)), replace=True)
    ordered = np.sort(samples, axis=1)
    cut = int(len(x) * 0.25)
    vals = ordered[:, cut:len(x) - cut].mean(axis=1)
    return tuple(np.quantile(vals, [0.025, 0.975]).tolist())


def fmt(v):
    if v == 0:
        return "0"
    if abs(v) < 0.001:
        exponent = math.floor(math.log10(abs(v)))
        mantissa = v / 10 ** exponent
        return f"${mantissa:.2g}\\times 10^{{{exponent}}}$"
    if abs(v) < 0.01:
        return f"{v:.4f}"
    return f"{v:.3f}"


def cell(vals):
    lo, hi = ci_iqm(vals)
    return "\\begin{tabular}[t]{@{}c@{}}%s\\\\[-2pt]{\\scriptsize[%s, %s]}\\end{tabular}" % (
        fmt(iqm(vals)), fmt(lo), fmt(hi))


def make_v3_table(gain, rows):
    labels = {
        "untrained": "Untrained", "adam": "Adam", "fw_adam": "SGFW",
        "fw": "FW (Hough)", "fw_avg": "SGFW-avg",
        "fw_nonorm": "SGFW without normalization",
        "fw_noanc": "SGFW without anchor decay",
        "adam_sched": "Adam with $\\gamma_k$ schedule",
        "adam_polyak": "Adam, parameter average",
        "adam_anc": "Adam + penalty to $\\theta_0$",
        "adamw": "AdamW", "adamw_anc": "AdamW decay to $\\theta_0$",
        "adam_ent": "Adam + entropy", "pgd": "Projected SGD",
        "proj_adam": "Projected Adam", "fw_ma": "SGFW-MA",
    }
    by = {(r["beta"], r["method"], r["seed"]): r for r in rows if r["gain"] == gain}
    assert len(by) == 750, (gain, len(by))
    selected = ("untrained", "adam", "fw_adam", "fw_nonorm", "fw_noanc",
                "adam_sched", "adam_polyak", "adam_anc", "proj_adam", "fw_ma")
    cells = {}
    summary = {}
    for method in labels:
        vals = {}
        for beta in BETAS:
            if method == "untrained":
                xs = [by[(beta, "adam", s)]["nashconv_init"] for s in range(11, 21)]
            else:
                xs = [by[(beta, method, s)]["nashconv"] for s in range(11, 21)]
            assert len(xs) == 10 and all(math.isfinite(x) for x in xs)
            vals[beta] = xs
            summary[f"{gain}|{beta}|{method}"] = {"iqm": iqm(xs), "ci": ci_iqm(xs)}
        cells[method] = labels[method] + " & " + " & ".join(cell(vals[b]) for b in BETAS) + "\\\\"
    name = "attr_fresh_g001.tex" if gain == 0.01 else "attr_fresh_g2.tex"
    for methods, filename in ((selected, name), (tuple(labels), name.replace(".tex", "_all.tex"))):
        L = ["\\begin{tabular}{lccc}", "\\toprule", "Method & $\\beta=1$ & $\\beta=2$ & $\\beta=5$\\\\", "\\midrule"]
        for method in methods:
            L.append(cells[method])
            if method in ("untrained", "adam", "fw_adam", "fw_noanc"):
                L.append("\\addlinespace[2pt]")
        L += ["\\bottomrule", "\\end{tabular}"]
        (MANUSCRIPT / filename).write_text("\n".join(L) + "\n", encoding="utf-8")
    return summary


def primary(v4):
    by = {(r["beta"], r["gain"], r["radius"], r["schedule"], r["centre"], r["update"], r["seed"]): r for r in v4}
    L = ["\\begin{tabular}{llccc}", "\\toprule", "Anchor & Update & $\\beta=1$ & $\\beta=2$ & $\\beta=5$\\\\", "\\midrule"]
    E = ["\\begin{tabular}{lccc}", "\\toprule", "Anchor & $\\beta=1$ & $\\beta=2$ & $\\beta=5$\\\\", "\\midrule"]
    summary = {}
    for centre in CENTRES:
        clabel = "$0$" if centre == "0" else "$\\theta_0$"
        for update in UPDATES:
            vals = {}
            for beta in BETAS:
                xs = [by[(beta, 0.01, 2.0, "shifted", centre, update, s)]["nashconv_final"] for s in SEEDS]
                assert len(xs) == 10 and all(math.isfinite(x) for x in xs)
                vals[beta] = xs
                summary[f"{beta}|{centre}|{update}"] = {"iqm": iqm(xs), "ci": ci_iqm(xs)}
            label = "FW" if update == "fw" else "Projected normalized Adam"
            L.append(clabel + " & " + label + " & " + " & ".join(cell(vals[b]) for b in BETAS) + "\\\\")
        L.append("\\addlinespace[2pt]")
        deltas = {}
        for beta in BETAS:
            diffs = [by[(beta, 0.01, 2.0, "shifted", centre, "fw", s)]["nashconv_final"] -
                     by[(beta, 0.01, 2.0, "shifted", centre, "projected", s)]["nashconv_final"] for s in SEEDS]
            deltas[beta] = diffs
            summary[f"{beta}|{centre}|delta"] = {"iqm": iqm(diffs), "ci": ci_iqm(diffs)}
        E.append(clabel + " & " + " & ".join(cell(deltas[b]) for b in BETAS) + "\\\\")
    for beta in BETAS:
        origin_projection = [by[(beta, 0.01, 2.0, "shifted", "0", "fw", s)]["nashconv_post_projection"] -
                             by[(beta, 0.01, 2.0, "shifted", "0", "fw", s)]["nashconv_pre"] for s in SEEDS]
        interactions = [
            (by[(beta, 0.01, 2.0, "shifted", "theta0", "fw", s)]["nashconv_final"] -
             by[(beta, 0.01, 2.0, "shifted", "theta0", "projected", s)]["nashconv_final"]) -
            (by[(beta, 0.01, 2.0, "shifted", "0", "fw", s)]["nashconv_final"] -
             by[(beta, 0.01, 2.0, "shifted", "0", "projected", s)]["nashconv_final"])
            for s in SEEDS]
        summary[f"{beta}|origin_projection_delta"] = {"iqm": iqm(origin_projection), "ci": ci_iqm(origin_projection)}
        summary[f"{beta}|update_anchor_interaction"] = {"iqm": iqm(interactions), "ci": ci_iqm(interactions)}
    L += ["\\bottomrule", "\\end{tabular}"]
    E += ["\\bottomrule", "\\end{tabular}"]
    (MANUSCRIPT / "factorial_primary.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    (MANUSCRIPT / "factorial_effect.tex").write_text("\n".join(E) + "\n", encoding="utf-8")
    return summary


def make_sensitivity_table(effects):
    L = ["\\begin{tabular}{lllcccccc}", "\\toprule",
         "$\\beta$ & Gain & Anchor & \\multicolumn{2}{c}{$R=0.5$} & \\multicolumn{2}{c}{$R=2$} & \\multicolumn{2}{c}{$R=5$}\\\\",
         " & & & shifted & harmonic & shifted & harmonic & shifted & harmonic\\\\", "\\midrule"]
    for beta in BETAS:
        for gain in GAINS:
            for centre in CENTRES:
                values = []
                for radius, schedule in itertools.product(RADII, SCHEDULES):
                    z = effects[f"{beta}|{gain}|{radius}|{schedule}|{centre}"]
                    v = z["iqm"]
                    f = f"{v:+.4f}" if abs(v) < 0.001 else f"{v:+.3f}"
                    if z["ci"][1] < 0 or z["ci"][0] > 0:
                        f += "\\textsuperscript{$\\dagger$}"
                    values.append(f)
                anchor = "$0$" if centre == "0" else "$\\theta_0$"
                L.append(f"{beta:g} & {gain:g} & {anchor} & " + " & ".join(values) + "\\\\")
        L.append("\\midrule" if beta != BETAS[-1] else "\\bottomrule")
    L.append("\\end{tabular}")
    (MANUSCRIPT / "factorial_sensitivity.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    global V3, OUT, OUTDIR, MANUSCRIPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUTDIR), help="output folder (default: <repo>/paper_outputs)")
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: $SFW_RESULTS or <repo>/results)")
    a = ap.parse_args()
    if a.results_dir:
        res = Path(a.results_dir).resolve()
        V3 = res / "Attribution_v3" / "rep_report.jsonl"
        OUT = res / "Factorial_v4" / "factorial_runs.jsonl"
    OUTDIR = Path(a.out).resolve()
    MANUSCRIPT = OUTDIR / "tables"
    MANUSCRIPT.mkdir(parents=True, exist_ok=True)
    v3 = read_jsonl(V3)
    assert len(v3) == 1500
    assert len({(r["gain"], r["beta"], r["method"], r["seed"]) for r in v3}) == 1500
    assert all(not r["diverged"] and math.isfinite(r["nashconv"]) for r in v3)
    summary = {"v3": {}}
    for gain in GAINS:
        summary["v3"].update(make_v3_table(gain, v3))
    frozen = json.loads((V3.parent / "attr_summary.json").read_text(encoding="utf-8"))["cells"]
    checked = 0
    by_v3 = collections.defaultdict(list)
    for r in v3:
        by_v3[(r["gain"], r["beta"], r["method"])].append((r["seed"], r["nashconv"]))
    for (gain, beta, method), seed_vals in by_v3.items():
        vals = [v for _, v in sorted(seed_vals)]
        key = f"s11-20|{gain:g}|{beta:g}|{method}"
        assert key in frozen
        assert abs(iqm(vals) - frozen[key]["iqm"]) < 1e-12
        lo, hi = ci_iqm(vals)
        assert abs(lo - frozen[key]["lo"]) < 1e-12
        assert abs(hi - frozen[key]["hi"]) < 1e-12
        checked += 1
    summary["v3_checked_iqms"] = checked
    v4 = read_jsonl(OUT)
    keys = [r["key"] for r in v4]
    assert len(keys) == len(set(keys)), "duplicate v4 jobs"
    assert all(not r["diverged"] and math.isfinite(r["nashconv_final"]) for r in v4)
    expected = set(itertools.product(BETAS, GAINS, RADII, SCHEDULES, CENTRES, UPDATES, SEEDS))
    observed = {(r["beta"], r["gain"], r["radius"], r["schedule"],
                 r["centre"], r["update"], r["seed"]) for r in v4}
    assert observed <= expected
    assert all(set(r["curve"]) == {"0", "1", "10", "100", "500", "2000"} and
               abs(r["curve"]["2000"] - r["nashconv_final"]) < 1e-12 and
               abs(r["curve"]["0"] - r["nashconv_post_projection"]) < 1e-12
               for r in v4), "incomplete trajectory"
    paired_initials = 0
    by_pair = collections.defaultdict(dict)
    for r in v4:
        key = (r["beta"], r["gain"], r["radius"], r["schedule"], r["centre"], r["seed"])
        by_pair[key][r["update"]] = r
    for pair in by_pair.values():
        if set(pair) == set(UPDATES):
            assert pair["fw"]["nashconv_pre"] == pair["projected"]["nashconv_pre"]
            assert pair["fw"]["nashconv_post_projection"] == pair["projected"]["nashconv_post_projection"]
            paired_initials += 1
    summary["v4_counts"] = {"rows": len(v4), "expected": 1440}
    summary["v4_paired_initials_checked"] = paired_initials
    primary_keys = [(b, 0.01, 2.0, "shifted", c, u, s) for b in BETAS for c in CENTRES for u in UPDATES for s in SEEDS]
    present = {(r["beta"], r["gain"], r["radius"], r["schedule"], r["centre"], r["update"], r["seed"]) for r in v4}
    if all(k in present for k in primary_keys):
        summary["primary"] = primary(v4)
    else:
        summary["primary_missing"] = sum(k not in present for k in primary_keys)
    if len(v4) == 1440:
        assert observed == expected and paired_initials == 720
        by = {(r["beta"], r["gain"], r["radius"], r["schedule"], r["centre"], r["update"], r["seed"]): r for r in v4}
        effects = {}
        for b, g, R, sch, c in itertools.product(BETAS, GAINS, RADII, SCHEDULES, CENTRES):
            diffs = [by[(b, g, R, sch, c, "fw", s)]["nashconv_final"] -
                     by[(b, g, R, sch, c, "projected", s)]["nashconv_final"] for s in SEEDS]
            effects[f"{b}|{g}|{R}|{sch}|{c}"] = {"iqm": iqm(diffs), "ci": ci_iqm(diffs)}
        summary["all_effects"] = effects
        make_sensitivity_table(effects)
        summary["effect_counts"] = {
            "fw_lower_iqm": sum(v["iqm"] < 0 for v in effects.values()),
            "proj_lower_iqm": sum(v["iqm"] > 0 for v in effects.values()),
            "equal_iqm": sum(v["iqm"] == 0 for v in effects.values()),
            "fw_ci_below_zero": sum(v["ci"][1] < 0 for v in effects.values()),
            "proj_ci_above_zero": sum(v["ci"][0] > 0 for v in effects.values()),
            "total_cells": len(effects),
        }
        summary["effects_by_game_anchor"] = {}
        for b, c in itertools.product(BETAS, CENTRES):
            subset = [effects[f"{b}|{g}|{R}|{sch}|{c}"]
                      for g, R, sch in itertools.product(GAINS, RADII, SCHEDULES)]
            summary["effects_by_game_anchor"][f"{b}|{c}"] = {
                "fw_lower_iqm": sum(z["iqm"] < 0 for z in subset),
                "projected_lower_iqm": sum(z["iqm"] > 0 for z in subset),
                "total": len(subset),
            }
    (OUTDIR / "factorial_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"counts": summary["v4_counts"], "primary": summary.get("primary", "missing"),
                      "effect_counts": summary.get("effect_counts")}, indent=2))


if __name__ == "__main__":
    main()
