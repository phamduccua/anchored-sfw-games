"""LaTeX tables of the paper, generated from results/runs/*/summary.json.

    python make_tables.py          -> paper_outputs/tables/*.tex

Every number in the paper comes from here; rerun after new runs finish.
"""

from __future__ import annotations

import os

import numpy as np

import run_experiments as rq

OUT = os.path.join(rq.HERE, "paper_outputs", "tables")
os.makedirs(OUT, exist_ok=True)

NAMES = {"V3": r"\textbf{SGFW} (FW-Adam)", "V0": "FW (Hough)", "V2": r"SGFW-$\ell_\infty$ (avg.)",
         "V3MA": r"SGFW-MA (moving anchor)",
         "adam": "Adam", "adamw": "AdamW", "oadam": "Optimistic Adam", "eadam": "Extra-Adam",
         "la_adam": "Lookahead-Adam", "la_gda": "Lookahead-GDA", "gda": "GDA (SGD)",
         "pgd": "Projected GDA", "lion": "Lion", "muon": "Muon", "mmd": "MMD (poker only)"}
ORDER = ["V3", "V3MA", "V0", "V2", "adam", "adamw", "oadam", "eadam", "la_adam", "la_gda", "gda",
         "pgd", "lion", "muon", "mmd"]
ENV_HEAD = {"kuhn": "Kuhn", "leduc": "Leduc", "rps": "RPS", "biased_rps": "Biased RPS",
            "simple_spread": "Spread", "simple_tag": "Tag",
            "ring8": "Ring-8", "grid25": "Grid-25"}


def method_of(d: str) -> str:
    """Method of a run dir; AdamW runs carry their weight decay in the variant tag."""
    m = d.split("variant")[-1].split("__")[0]
    return "adamw" if m.startswith("adamw") else m


def collect(group: str, envs, key=None):
    """{env: {method: np.array}} of the env's metric (or of `key`)."""
    runs = rq.load(group)
    out = {}
    for env in envs:
        m = key or rq.metric(env)
        by = {}
        for r in runs:
            if r["_dir"].startswith(env + "__"):
                name = method_of(r["_dir"])
                by.setdefault(name, []).append(rq._val(r, m))
        if by:
            out[env] = {k: np.array(v, dtype=float) for k, v in by.items()}
    return out


def _cell(v: str, lo: float, hi: float) -> str:
    """Value with its 95% CI on a second, smaller line (keeps every table at one font size)."""
    return (r"\begin{tabular}[t]{@{}c@{}}%s\\[-1pt]{\scriptsize[%.3g, %.3g]}\end{tabular}"
            % (v, lo, hi))


def main_table(envs, group="exp_main", fname="main.tex", caption="", label="tab:main",
               sign=None):
    """IQM [95% CI]; best per column bold, methods whose CI overlaps the best underlined."""
    data = collect(group, envs)
    envs = [e for e in envs if e in data]
    if not envs:                             # stage not run yet
        return ""
    sign = sign or {e: (-1.0 if rq.metric(e).startswith("neg_") else 1.0) for e in envs}
    lines = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\caption{%s}" % caption,
             r"\label{%s}" % label, r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{l" + "c" * len(envs) + "}", r"\toprule",
             "Method & " + " & ".join(ENV_HEAD.get(e, e) for e in envs) + r" \\", r"\midrule"]
    stats = {}
    for e in envs:
        for name, x in data[e].items():
            v = sign[e] * x                                   # reported scale
            iqm = sign[e] * rq._iqm(x)
            lo, hi = sorted(sign[e] * np.array(rq._boot_ci(x)))
            stats[(e, name)] = (iqm, lo, hi)
    best = {}
    for e in envs:
        lower_better = sign[e] < 0
        cands = [(stats[(e, n)][0], n) for n in data[e]]
        best[e] = (min if lower_better else max)(cands)[1]
    for name in ORDER:
        if not any((e, name) in stats for e in envs):
            continue
        cells = []
        for e in envs:
            if (e, name) not in stats:
                cells.append("--")
                continue
            iqm, lo, hi = stats[(e, name)]
            b = stats[(e, best[e])]
            s = "%.3g" % iqm
            if name == best[e]:
                s = r"\textbf{%s}" % s
            elif lo <= b[2] and hi >= b[1]:
                s = r"\underline{%s}" % s
            cells.append(_cell(s, lo, hi))
        lines.append(NAMES.get(name, name) + " & " + " & ".join(cells) + r" \\")
        if name == "V2":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, fname), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def pimprove_table(envs, group="exp_main", fname="pimprove.tex", lead="V3"):
    """Probability that the lead method improves on each baseline, per env."""
    data = collect(group, envs)
    envs = [e for e in envs if e in data and lead in data[e]]
    lines = [r"\begin{tabular}{l" + "c" * len(envs) + "}", r"\toprule",
             "vs. & " + " & ".join(ENV_HEAD.get(e, e) for e in envs) + r" \\", r"\midrule"]
    for name in ORDER:
        if name == lead or not any(name in data[e] for e in envs):
            continue
        cells = []
        for e in envs:
            if name not in data[e]:
                cells.append("--")
                continue
            p = rq._p_improve(data[e][lead], data[e][name])
            cells.append((r"\textbf{%.2f}" if p >= 0.75 else "%.2f") % p)
        lines.append(NAMES.get(name, name) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, fname), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def multi_table(group: str, env: str, cols, fname: str, caption: str, label: str):
    """One game, several metrics: IQM [95% CI] per method; best per column bold.
    cols: list of (header, fn(run) -> float, lower_is_better)."""
    runs = [r for r in rq.load(group) if r["_dir"].startswith(env + "__")]
    if not runs:
        return ""
    by = {}
    for r in runs:
        by.setdefault(method_of(r["_dir"]), []).append(r)
    stats = {}
    for name, rs in by.items():
        for j, (_, fn, _) in enumerate(cols):
            x = np.array([fn(r) for r in rs], dtype=float)
            x = x[np.isfinite(x)]
            if len(x):
                stats[(name, j)] = (rq._iqm(x),) + tuple(sorted(rq._boot_ci(x)))
    best = {}
    for j, (_, _, low) in enumerate(cols):
        c = [(stats[(n, j)][0], n) for n in by if (n, j) in stats]
        best[j] = None if low is None else (min if low else max)(c)[1]
    lines = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\caption{%s}" % caption,
             r"\label{%s}" % label, r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Method & " + " & ".join(h for h, _, _ in cols) + r" \\", r"\midrule"]
    for name in ORDER:
        if name not in by:
            continue
        cells = []
        for j in range(len(cols)):
            if (name, j) not in stats:
                cells.append("--")
                continue
            m, lo, hi = stats[(name, j)]
            v = "%.3g" % m
            cells.append(_cell(r"\textbf{%s}" % v if name == best[j] else v, lo, hi))
        lines.append(NAMES.get(name, name) + " & " + " & ".join(cells) + r" \\")
        if name == "V2":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, fname), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


def sens_table(fname="sens.tex"):
    """NashConv (IQM over seeds 1-5) vs. the last-layer init gain."""
    sens, main = rq.load("exp_sens"), rq.load("exp_main")
    gains = list(rq.SENS_GAINS) + [2.0]
    lines = [r"\begin{tabular}{l" + "c" * (2 * len(gains)) + "}", r"\toprule",
             r" & \multicolumn{%d}{c}{RPS} & \multicolumn{%d}{c}{Biased RPS} \\"
             % (len(gains), len(gains)),
             r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (len(gains) + 1, len(gains) + 2,
                                                        2 * len(gains) + 1),
             "Gain & " + " & ".join("%g" % g for g in gains * 2) + r" \\", r"\midrule"]
    for name in ORDER:
        if name not in rq.SENS_METHODS:
            continue
        cells = []
        for env in rq.SENS_ENVS:
            for g in gains:
                src = main if g == 2.0 else sens
                v = [-rq._val(r, "neg_nashconv") for r in src
                     if r["_dir"].startswith(env + "__")
                     and method_of(r["_dir"]) == name
                     and int(r["_dir"].rsplit("__s", 1)[-1]) in rq.SENS_SEEDS
                     and (g == 2.0 or abs(float(r["config"].get("actor_out_std", 0)) - g) < 1e-9)]
                v = np.array([x for x in v if np.isfinite(x)])
                cells.append("%.3f" % rq._iqm(v) if len(v) else "--")
        lines.append(NAMES.get(name, name) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, fname), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _sci(x: float) -> str:
    m, e = ("%.0e" % x).split("e")
    e = int(e)
    if -2 <= e <= 0:
        return "%g" % x
    return ("$10^{%d}$" % e) if m == "1" else (r"$%s{\cdot}10^{%d}$" % (m, e))


def lr_table(fname="hp_lr.tex"):
    """Learning rate of every baseline actually used in the report runs (read from the runs)."""
    envs = list(rq.MAIN_ENVS + rq.LATE_ENVS) + list(rq.GAN2D_ENVS) + list(rq.GANIMG_ENVS)
    cfg: Dict = {}
    for g in ("exp_main", "exp_gan_main"):
        for r in rq.load(g):
            c, env = r["config"], r["_dir"].split("__")[0]
            name = "mmd" if c.get("mmd_alpha", 0) else c["optimizer"]
            if name in ("fw", "fw_adam"):
                continue
            cfg.setdefault((env, name), set()).add(_sci(float(c["lr"])))
            if name == "pgd":
                cfg.setdefault((env, "pgd_R"), set()).add("%g" % float(c["radius"]))
            if name == "adamw":
                cfg.setdefault((env, "adamw_wd"), set()).add("%g" % float(c["weight_decay"]))
            if name == "mmd":
                cfg.setdefault((env, "mmd_a"), set()).add("%g" % float(c["mmd_alpha"]))
    head = dict(ENV_HEAD, mnist="MNIST")
    extra = {"adamw_wd": r"\quad weight decay $\lambda$",
             "pgd_R": r"\quad radius $R$", "mmd_a": r"\quad magnet weight $\alpha$"}
    rows = [n for name in ORDER for n in [name] + {"adamw": ["adamw_wd"], "pgd": ["pgd_R"], "mmd": ["mmd_a"]}.get(name, [])]
    lines = [r"\begin{tabular}{l" + "c" * len(envs) + "}", r"\toprule",
             "Method & " + " & ".join(head[e] for e in envs) + r" \\", r"\midrule"]
    for name in rows:
        if not any((e, name) in cfg for e in envs):
            continue
        cells = []
        for e in envs:
            s = cfg.get((e, name))
            assert s is None or len(s) == 1, (e, name, s)   # one config per method and game
            cells.append(next(iter(s)) if s else "--")
        lines.append(extra.get(name, NAMES.get(name, name)).replace(" (poker only)", "") + " & "
                     + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, fname), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


ABL_ENVS = ("kuhn", "leduc", "rps", "biased_rps", "simple_spread")


def ablation_table(fname="ablation.tex"):
    """Component ablation from the pilot (tuning seeds 100-102): each cell is the median over
    the seeds of the best configuration (radius, schedule) of that row."""
    runs = rq.load("exp_pilot")
    by: Dict = {}
    for r in runs:
        c, env = r["config"], r["_dir"].split("__")[0]
        if env not in ABL_ENVS:
            continue
        v = "adam" if c["optimizer"] == "adam" else rq._variant_of(c)
        key = (env, v, bool(c.get("fw_center", False)), c.get("schedule"), c.get("radius"),
               c.get("lr"), c.get("fw_recenter"))
        by.setdefault(key, []).append(rq._val(r, rq.metric(env)))

    def best(env, v, centre=None, schedule=None, radius=None):
        cand = [np.median(x) for k, x in by.items() if k[0] == env and k[1] == v
                and (centre is None or k[2] == centre) and (schedule is None or k[3] == schedule)
                and (radius is None or k[4] == radius) and np.all(np.isfinite(x))]
        return max(cand) if cand else None      # metrics are "higher is better" (neg_nashconv)

    groups = [
        (r"\emph{C1 estimator} ($\ell_2$ ball, anchor at the origin)", [
            (r"none (FW, Hough)", "V0", False, None),
            (r"averaging, $\rho_k=k^{-2/3}$", "V1", False, None),
            (r"averaging, $\rho_k=k^{-1/2}$", "V1b", False, None),
            (r"averaging, $\rho_k=k^{-1/3}$", "V1c", False, None),
            (r"Adam preconditioner (SGFW)", "V3", False, None)]),
        (r"\emph{C2 oracle geometry} (averaging, $\rho_k=k^{-2/3}$, origin)", [
            (r"$\ell_2$ ball", "V1", False, None),
            (r"$\ell_\infty$ ball", "V2", False, None),
            (r"spectral-norm ball", "V4", False, None)]),
        (r"\emph{C3 step} (SGFW, best anchor)", [
            (r"harmonic $\gamma_k=1/k$", "V3", None, "harmonic"),
            (r"$1/(m\log m)$ (Hough)", "V3", None, "mlogm")]),
        (r"\emph{C4 anchor} (SGFW)", [
            (r"origin", "V3", False, None),
            (r"initial weights $\theta_0$", "V3", True, None),
            (r"moving anchor (SGFW-MA)", "V3MA", True, None)]),
        (r"\emph{Radius} $R$ (SGFW, best anchor and schedule)",
         [(r"$R=%g$" % R, "V3", None, None, R) for R in (5.0, 20.0, 50.0, 100.0, 200.0)]),
    ]
    sign = {e: (-1.0 if rq.metric(e).startswith("neg_") else 1.0) for e in ABL_ENVS}
    lines = [r"\begin{tabular}{l" + "c" * len(ABL_ENVS) + "}", r"\toprule",
             "Configuration & " + " & ".join(ENV_HEAD[e] for e in ABL_ENVS) + r" \\"]
    for title, rows in groups:
        lines += [r"\midrule", r"\multicolumn{%d}{l}{%s} \\" % (len(ABL_ENVS) + 1, title)]
        vals = {(i, e): best(e, *row[1:]) for i, row in enumerate(rows) for e in ABL_ENVS}
        top = {e: max((x for (i, f), x in vals.items() if f == e and x is not None),
                      default=None) for e in ABL_ENVS}
        for i, (lab, *_r) in enumerate(rows):
            cells = []
            for e in ABL_ENVS:
                x = vals[(i, e)]
                if x is None:
                    cells.append("--")
                    continue
                s = "%.3g" % (sign[e] * x)
                cells.append(r"\textbf{%s}" % s if x == top[e] else s)
            lines.append(r"\quad " + lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule",
              "Adam (reference) & " + " & ".join(
                  "%.3g" % (sign[e] * best(e, "adam")) if best(e, "adam") is not None else "--"
                  for e in ABL_ENVS) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, fname), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    envs = list(rq.MAIN_ENVS + rq.LATE_ENVS)
    main_table(envs, caption=(
        "Main results over 10 report seeds: IQM and 95\\% bootstrap CI. Kuhn, Leduc, RPS and "
        "Biased RPS report exact NashConv of the last iterate (lower is better); Spread "
        "reports the evaluation return and Tag the tag score, i.e.\\ the return of each team "
        "against fixed randomly initialized opponents, summed (higher is better). Bold: best; "
        "underlined: CI overlaps "
        "the best. Hyper-parameters of every method were tuned on separate seeds (100--102)."))
    pimprove_table(envs)
    gan = list(rq.GAN2D_ENVS)
    main_table(gan, group="exp_gan_main", fname="gan.tex", label="tab:gan",
               caption=r"GAN on 2-D mixtures: modes covered $+$ high-quality fraction (higher is "
                       r"better), 10 seeds.")
    v = rq._val
    multi_table("exp_main", "simple_tag", [
        (r"Tag score $\uparrow$", lambda r: r.get("tag_score"), False),
        (r"Exploit.\ $\downarrow$", lambda r: r.get("exploitability"), True),
        (r"BR gain pred.\ $\downarrow$", lambda r: r.get("br_gain_pred"), True),
        (r"BR gain prey $\downarrow$", lambda r: r.get("br_gain_prey"), True),
        (r"Self-play pred.", lambda r: r.get("sp_pred"), None)],
        "tag.tex", r"simple\_tag over 10 seeds (IQM [95\% CI]). Exploitability is the sum of the "
        r"best-response gains of the two teams against the other one frozen (approximate "
        r"NashConv); self-play pred.\ is the predators' return against their own prey.",
        "tab:tag")
    for env, lab in (("ring8", "Ring-8"), ("grid25", "Grid-25")):
        multi_table("exp_gan_main", env, [
            (r"Modes $\uparrow$", lambda r: r.get("modes"), False),
            (r"HQ $\uparrow$", lambda r: r.get("hq"), False),
            (r"DG $\downarrow$", lambda r: r.get("dg"), True),
            (r"DG$_G$ $\downarrow$", lambda r: r.get("dg_g"), True),
            (r"Frac.\ bal.\ $\uparrow$", lambda r: r.get("frac_bal"), False)],
            "gan_%s.tex" % env, r"GAN on %s over 10 seeds (IQM [95\%% CI]): modes covered, "
            r"high-quality fraction, final duality gap (DG) and its generator part, and fraction "
            r"of the checkpoints (every 1000 steps) with DG $<0.5$." % lab, "tab:gan-%s" % env)
    multi_table("exp_gan_main", "mnist", [
        (r"FD $\downarrow$", lambda r: -v(r, "neg_fd"), True),
        (r"DG $\downarrow$", lambda r: r.get("dg"), True),
        (r"DG$_D$ $\downarrow$", lambda r: r.get("dg_d"), True),
        (r"DG$_G$ $\downarrow$", lambda r: r.get("dg_g"), True)],
        "gan_mnist.tex", r"DCGAN on MNIST over 3 seeds (IQM [95\% CI]). FD: Fr\'echet distance "
        r"in the feature space of a classifier trained on MNIST.", "tab:gan-mnist")
    sens_table()
    lr_table()
    ablation_table()
    print("tables written to", os.path.normpath(OUT))
