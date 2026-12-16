"""Figures of the paper, generated from the saved runs (summary.json, CSV logs, model.pt).

    python make_figures.py            -> paper_outputs/figures/*.pdf (+ .png previews)
    python make_figures.py pareto     -> only the named figure(s)

Reads results only, never trains (the toy locality figure is an exact simulation, < 1 s).
Every figure whose runs are missing is skipped with a message; rerun after new runs finish.
"""

from __future__ import annotations

import os
import sys

import numpy as np

import plot_style as ps
import run_experiments as rq

OUT = os.path.join(rq.HERE, "paper_outputs", "figures")

LABEL = {"V3": "SGFW", "V3MA": "SGFW-MA", "V0": "FW (Hough)", "V2": r"SGFW-$\ell_\infty$",
         "adam": "Adam", "adamw": "AdamW", "oadam": "OAdam", "eadam": "Extra-Adam", "la_adam": "LA-Adam",
         "la_gda": "LA-GDA", "gda": "GDA", "pgd": "PGD", "lion": "Lion", "muon": "Muon",
         "mmd": "MMD"}
ORDER = ["V3", "V3MA", "V2", "V0", "adam", "oadam", "eadam", "la_adam", "la_gda", "gda", "pgd",
         "lion", "muon", "mmd", "adamw"]   # adamw last: the colours of the others stay as before
PROPOSED = ("V3", "V3MA", "V2", "V0")


def method_of(d: str) -> str:
    m = d.split("variant")[-1].split("__")[0]
    return "adamw" if m.startswith("adamw") else m      # AdamW tags carry the weight decay


def seed_of(d: str) -> int:
    return int(d.rsplit("__s", 1)[-1])


def runs_by_method(group: str, env: str):
    out = {}
    for r in rq.load(group):
        if r["_dir"].startswith(env + "__"):
            out.setdefault(method_of(r["_dir"]), []).append(r)
    return out


def _skip(name, why):
    print("  skip %-12s (%s)" % (name, why))


# --------------------------------------------------------------------------- #
# 1. Teaser: score vs. distance to equilibrium, one panel per game
PANELS = [  # env, group, x key (balance, lower better), x label, y fn, y label
    ("simple_tag", "exp_main", "exploitability", "exploitability", lambda r: r.get("tag_score"),
     "tag score"),
    ("ring8", "exp_gan_main", "dg", "duality gap", lambda r: rq._val(r, "modes_hq"),
     "modes + hq"),
    ("grid25", "exp_gan_main", "dg", "duality gap", lambda r: rq._val(r, "modes_hq"),
     "modes + hq"),
    ("mnist", "exp_gan_main", "dg", "duality gap", lambda r: -rq._val(r, "neg_fd"),
     r"FD ($\downarrow$)"),
]
TITLE = {"simple_tag": "Tag (MARL)", "ring8": "GAN Ring-8", "grid25": "GAN Grid-25",
         "mnist": "GAN MNIST"}


def fig_pareto():
    panels = [p for p in PANELS if runs_by_method(p[1], p[0])]
    if not panels:
        return _skip("pareto", "no runs")
    nc = 2 if len(panels) > 2 else len(panels)
    nr = int(np.ceil(len(panels) / nc))
    fig, axes = ps.figure("article", rows=nr, ncols=nc, height=2.3 * nr + 0.7)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax, (env, group, xk, xl, yf, yl) in zip(axes.ravel(), panels):
        by = runs_by_method(group, env)
        names = [m for m in ORDER if m in by]
        xs = [ps.iqm([float(r.get(xk, np.nan)) for r in by[m]]) for m in names]
        ys = [ps.iqm([float(yf(r)) for r in by[m]]) for m in names]
        higher = env != "mnist"
        ps.pareto(ax, xs, ys, names, lower_x=True, higher_y=higher,
                  labels=LABEL, annotate=False)
        ps.log_axis(ax, "x")
        if env == "mnist":
            ps.log_axis(ax, "y")
            ax.invert_yaxis()
        ax.set_xlabel(xl + r" ($\downarrow$)")
        ax.set_ylabel(yl)
        ax.set_title(TITLE[env])
    ps.legend_below(fig, axes, ncol=5)
    ps.save(fig, os.path.join(OUT, "pareto"))
    print("  pareto      ok (%s)" % ", ".join(p[0] for p in panels))


# --------------------------------------------------------------------------- #
# 2. Locality of FW iterates (exact simulation on a 2-D monotone game)
def _fw(F, theta0, R, steps, recenter=0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    th, c = theta0.copy(), theta0.copy()
    traj = [th.copy()]
    for k in range(1, steps + 1):
        if recenter and k % recenter == 0:
            c = th.copy()
        g = F(th) + noise * rng.standard_normal(2)
        s = c - R * g / (np.linalg.norm(g) + 1e-12)
        th = th + (1.0 / (k + 1)) * (s - th)
        traj.append(th.copy())
    return np.array(traj)


def fig_locality():
    steps, R = 4000, 1.0
    fig, axes = ps.figure("article", ncols=2, height=2.5)
    # (a) distance from the anchor: coherent vs incoherent operator, with R*sqrt(gamma)
    ax = axes[0][0]
    k = np.arange(steps + 1)
    coh = _fw(lambda t: np.array([-1.0, -0.3]), np.zeros(2), R, steps)
    incs = np.array([np.linalg.norm(_fw(lambda t: np.zeros(2), np.zeros(2), R, steps,
                                        noise=1.0, seed=s), axis=1) for s in range(20)])
    ax.plot(k[1:], np.linalg.norm(coh, axis=1)[1:], color="k", lw=1.4,
            label="coherent operator")
    ps.line_band(ax, k[1:], incs[:, 1:], "V3", label="incoherent (noise)", markevery=10**9)
    ax.plot(k[1:], R / np.sqrt(k[1:] + 1), "k:", lw=1.0, label=r"$R\sqrt{\gamma_k}$")
    ps.log_axis(ax, "both")
    ax.set_xlabel("step $k$"); ax.set_ylabel(r"$\|\theta_k-c\|$")
    ax.set_title("(a) distance from the anchor")
    ax.legend(loc="lower left")
    # (b) equilibrium far from the initialization: fixed vs moving anchor
    ax = axes[0][1]
    star = np.array([3.0, 2.0])
    A = np.array([[0.1, 1.0], [-1.0, 0.1]])            # monotone: rotation + weak contraction
    F = lambda t: A @ (t - star)                        # noqa: E731
    for name, rec, Rb in (("V3", 0, 4.0), ("V3MA", 200, 4.0)):
        d = np.array([np.linalg.norm(_fw(F, np.zeros(2), Rb, steps, recenter=rec, noise=0.5,
                                         seed=s) - star, axis=1) for s in range(20)])
        ps.line_band(ax, k[1:], d[:, 1:], name,
                     label="fixed anchor" if not rec else "moving anchor ($K=200$)",
                     markevery=10**9)
    ps.log_axis(ax, "both")
    ax.set_xlabel("step $k$"); ax.set_ylabel(r"$\|\theta_k-\theta^\star\|$")
    ax.set_title(r"(b) equilibrium at $\|\theta^\star-\theta_0\|=3.6$")
    ax.legend(loc="lower left")
    ps.save(fig, os.path.join(OUT, "locality"))
    print("  locality    ok")


# --------------------------------------------------------------------------- #
# 3. GAN balance over training (duality gap every 1000 steps)
DYN_METHODS = ("V3", "V3MA", "adam", "oadam", "la_adam")


def _read_csv(path):
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return rows


def fig_gan_dynamics():
    envs = [e for e in ("ring8", "grid25") if runs_by_method("exp_gan_main", e)]
    if not envs:
        return _skip("gan_dg", "no runs")
    fig, axes = ps.figure("article", ncols=len(envs), height=2.4)
    for ax, env in zip(axes[0], envs):
        by = runs_by_method("exp_gan_main", env)
        for m in DYN_METHODS:
            curves, steps = [], None
            for r in by.get(m, []):
                p = os.path.join(rq.RUNS, "exp_gan_main", r["_dir"], "balance.csv")
                if not os.path.exists(p):
                    continue
                rows = _read_csv(p)
                steps = [int(x["step"]) for x in rows]
                curves.append([max(float(x["dg"]), 1e-2) for x in rows])
            if curves:
                n = min(map(len, curves))
                ps.line_band(ax, np.array(steps[:n]), np.array([c[:n] for c in curves]), m,
                             label=LABEL[m])
        ax.axhline(rq.GAN_MAIN_FLAGS.get("bal_tau", 0.5), color="k", lw=0.7, ls=":")
        ps.log_axis(ax, "y"); ps.sci_x(ax)
        ax.set_xlabel("training step")
        ax.set_ylabel("duality gap")
        ax.set_title(TITLE[env])
    ps.legend_below(fig, axes, ncol=5)
    ps.save(fig, os.path.join(OUT, "gan_dg"))
    print("  gan_dg      ok")


# --------------------------------------------------------------------------- #
# 4. Samples of the 2-D GANs (seed with the median score of each method)
SAMPLE_METHODS = ("adam", "oadam", "la_adam", "V0", "V3", "V3MA")


def _median_run(runs, key):
    vals = [key(r) for r in runs]
    order = np.argsort(vals)
    return runs[int(order[len(order) // 2])]


def _typical_run(runs, keys):
    """Seed closest to the median on every key at once (sum of rank distances to the median
    rank), so that the plotted seed is representative of both score and duality gap."""
    n = len(runs)
    dist = np.zeros(n)
    for key in keys:
        rank = np.argsort(np.argsort([key(r) for r in runs], kind="stable"), kind="stable")
        dist += np.abs(rank - (n - 1) / 2)
    order = sorted(range(n), key=lambda i: (dist[i], seed_of(runs[i]["_dir"])))
    return runs[order[0]]


def fig_gan_samples():
    import torch
    import gan
    envs = [e for e in ("ring8", "grid25") if runs_by_method("exp_gan_main", e)]
    if not envs:
        return _skip("gan_samples", "no runs")
    cols = [m for m in SAMPLE_METHODS]
    fig, axes = ps.figure("article", rows=len(envs), ncols=len(cols),
                          height=1.35 * len(envs) + 0.2)
    z = torch.randn(2000, gan.Args.z_dim, generator=torch.Generator().manual_seed(7))
    for i, env in enumerate(envs):
        by = runs_by_method("exp_gan_main", env)
        real = gan.toy_centers(env)
        for j, m in enumerate(cols):
            ax = axes[i][j]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True); s.set_linewidth(0.4)
            if m not in by:
                continue
            r = _typical_run(by[m], (lambda r: rq._val(r, "modes_hq"), lambda r: r["dg"]))
            G = gan.MLPG(gan.Args.z_dim)
            G.load_state_dict(torch.load(os.path.join(rq.RUNS, "exp_gan_main", r["_dir"],
                                                      "model.pt"), map_location="cpu")["G"])
            with torch.no_grad():
                x = G(z).numpy()
            ax.scatter(real[:, 0], real[:, 1], s=14, c="none", edgecolors="#D55E00", lw=0.6)
            ax.scatter(x[:, 0], x[:, 1], s=0.6, c="#0072B2", alpha=0.35, rasterized=True)
            lim = 1.35 * np.abs(real).max()
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
            ax.set_title("%s\n%d modes\ndg %.2g" % (LABEL[m], r["modes"], r["dg"]),
                         fontsize=6, linespacing=1.1)
            if j == 0:
                ax.set_ylabel(TITLE[env], fontsize=7)
    ps.save(fig, os.path.join(OUT, "gan_samples"))
    print("  gan_samples ok")


# --------------------------------------------------------------------------- #
# 5. MNIST samples (same noise for every method, median-FD seed)
MNIST_METHODS = ("la_adam", "adam", "V3", "V3MA")


def fig_mnist_samples():
    import torch
    import gan
    by = runs_by_method("exp_gan_main", "mnist")
    cols = [m for m in MNIST_METHODS if m in by]
    if not cols:
        return _skip("mnist", "no runs")
    fig, axes = ps.figure("article", ncols=len(cols), height=1.9)
    z = torch.randn(36, gan.Args.z_dim, generator=torch.Generator().manual_seed(7))
    for ax, m in zip(axes[0], cols):
        r = _median_run(by[m], lambda r: -rq._val(r, "neg_fd"))
        G = gan.ConvG(gan.Args.z_dim)
        G.load_state_dict(torch.load(os.path.join(rq.RUNS, "exp_gan_main", r["_dir"], "model.pt"),
                                     map_location="cpu")["G"])
        G.eval()
        with torch.no_grad():
            x = G(z).numpy()[:, 0]
        grid = np.ones((6 * 29 - 1, 6 * 29 - 1))
        for t in range(36):
            a, b = divmod(t, 6)
            grid[a * 29:a * 29 + 28, b * 29:b * 29 + 28] = (x[t] + 1) / 2
        ax.imshow(grid, cmap="gray_r" if False else "gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title("%s (FD %.0f)" % (LABEL[m], -rq._val(r, "neg_fd")), fontsize=7)
    ps.save(fig, os.path.join(OUT, "mnist_samples"))
    print("  mnist       ok")


# --------------------------------------------------------------------------- #
# 6. NashConv during training on the games with exact equilibria
CURVE_ENVS = ("rps", "biased_rps", "kuhn", "leduc")
CURVE_METHODS = ("V3", "V3MA", "V0", "V2", "adam", "adamw", "eadam", "la_adam", "pgd")


def fig_nashconv_curves():
    envs = [e for e in CURVE_ENVS if runs_by_method("exp_main", e)]
    if not envs:
        return _skip("nashconv", "no runs")
    fig, axes = ps.figure("article", rows=2, ncols=2, height=4.6)
    for ax in axes.ravel()[len(envs):]:
        ax.set_visible(False)
    for ax, env in zip(axes.ravel(), envs):
        by = runs_by_method("exp_main", env)
        xkey = "step" if env in rq.POKER_ENVS else "global_step"
        for m in CURVE_METHODS:
            curves, xs = [], None
            for r in by.get(m, []):
                rows = _read_csv(os.path.join(rq.RUNS, "exp_main", r["_dir"], "log.csv"))
                rows = [x for x in rows if x.get("nashconv") not in (None, "", "nan")]
                if rows:
                    xs = [float(x[xkey]) for x in rows]
                    curves.append([max(float(x["nashconv"]), 1e-4) for x in rows])
            if curves:
                n = min(map(len, curves))
                ps.line_band(ax, np.array(xs[:n]), np.array([c[:n] for c in curves]), m,
                             label=LABEL[m])
        ps.log_axis(ax, "y"); ps.sci_x(ax)
        ax.set_ylabel(r"NashConv ($\downarrow$)")
        ax.set_xlabel("environment steps" if xkey == "global_step" else "updates")
        ax.set_title({"rps": "RPS", "biased_rps": "Biased RPS", "kuhn": "Kuhn",
                      "leduc": "Leduc"}[env])
    ps.legend_below(fig, axes, ncol=4)
    ps.save(fig, os.path.join(OUT, "nashconv"))
    print("  nashconv    ok")


# --------------------------------------------------------------------------- #
# 7. Sensitivity to the last-layer initialization gain
def fig_sensitivity():
    sens, main = rq.load("exp_sens"), rq.load("exp_main")
    if not sens:
        return _skip("sens", "exp_sens not run yet")
    gains = list(rq.SENS_GAINS) + [2.0]
    fig, axes = ps.figure("article", ncols=len(rq.SENS_ENVS), height=2.2)
    for ax, env in zip(axes[0], rq.SENS_ENVS):
        for m in [x for x in ORDER if x in rq.SENS_METHODS]:
            ys, lo, hi = [], [], []
            for g in gains:
                src = main if g == 2.0 else sens
                v = [-rq._val(r, "neg_nashconv") for r in src
                     if r["_dir"].startswith(env + "__") and method_of(r["_dir"]) == m
                     and seed_of(r["_dir"]) in rq.SENS_SEEDS
                     and (g == 2.0 or abs(float(r["config"].get("actor_out_std", 0)) - g) < 1e-9)]
                v = [x for x in v if np.isfinite(x)]
                ys.append(ps.iqm(v) if v else np.nan)
            if np.all(np.isnan(ys)):
                continue
            st = ps.style(m)
            ax.plot(gains, ys, color=st["color"], marker=st["marker"], ls=st["linestyle"],
                    lw=st["linewidth"], label=LABEL[m], zorder=st["zorder"])
        ps.log_axis(ax, "both")
        ax.set_xlabel("last-layer init gain")
        ax.set_title({"rps": "RPS", "biased_rps": "Biased RPS"}[env])
    axes[0][0].set_ylabel(r"NashConv ($\downarrow$)")
    ps.legend_below(fig, axes, ncol=5)
    ps.save(fig, os.path.join(OUT, "sensitivity"))
    print("  sensitivity ok")


FIGS = {"pareto": fig_pareto, "locality": fig_locality, "gan_dg": fig_gan_dynamics,
        "gan_samples": fig_gan_samples, "mnist": fig_mnist_samples,
        "nashconv": fig_nashconv_curves, "sens": fig_sensitivity}

if __name__ == "__main__":
    ps.setup()
    ps.register(ORDER, highlight=PROPOSED, labels=LABEL)
    # AdamW was added last (12/10/2026): own style so the existing ones stay unchanged
    ps._STYLE["adamw"] = dict(color="#661100", marker="d", linestyle="--", linewidth=1.2,
                              zorder=2, label=LABEL["adamw"])
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
    print("figures in", os.path.normpath(OUT))
