"""Tables and figure for the large sequential-game study (Section 6.2, Appendix E).

Usage:  python tools/make_direction2_outputs.py [PKG] [--out DIR]
        PKG contains direction2_gpu/ (default: <repo>/results/large_games, i.e. the Zenodo
        archive large_games_direction2.zip unzipped into results/); DIR defaults to
        <repo>/paper_outputs.
Reads only the raw per-run files (runs/*/evals/*.json, analysis/dist_theta0.csv,
exploratory/recenter/runs/*/evals/*.json) and writes, under DIR,
  tables/large_final.tex, tables/large_tuning.tex, tables/large_recenter.tex,
  figures/large_seq_games.pdf, review/v5_direction2_numbers.json
Statistics follow the frozen protocol: IQM = 25% trimmed mean; 95% percentile
bootstrap over seeds, 10,000 resamples, numpy default_rng(0) for every interval.
"""
import argparse, json, sys, glob, os, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser()
_ap.add_argument("pkg", nargs="?", default=str(REPO / "results" / "large_games"),
                 help="folder that contains direction2_gpu/ (default: <repo>/results/large_games)")
_ap.add_argument("--out", default=str(REPO / "paper_outputs"), help="output folder")
_args = _ap.parse_args()
PKG = Path(_args.pkg); G = PKG / "direction2_gpu"; HERE = Path(_args.out)
if not G.is_dir():
    sys.exit(f"{G} not found: unzip large_games_direction2.zip from Zenodo into results/")
for _d in ("tables", "figures", "review"):
    (HERE / _d).mkdir(parents=True, exist_ok=True)
RX = re.compile(r"^(?P<game>\w+?)__(?P<method>[a-z_]+)__(?P<cell>.*?)__s(?P<seed>\d+)__n(?P<n>\d+)__(?P<v>\w+)$")

def trim_mean(x, p=0.25):
    x = np.sort(np.asarray(x, float)); k = int(np.floor(p * len(x)))
    return float(x[k:len(x) - k].mean())

def boot_ci(x, b=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(b, len(x)))
    v = np.array([trim_mean(x[i]) for i in idx])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def load(runs_dir):
    rows = []
    for f in glob.glob(str(runs_dir / "*" / "evals" / "*.json")):
        run = Path(f).parts[-3]; m = RX.match(run); e = json.load(open(f))
        rows.append(dict(run=run, **m.groupdict(), kind=e["kind"], milestone=e.get("milestone"),
                         nc=e["nashconv"], expl=e["exploitability"]))
    d = pd.DataFrame(rows); d["seed"] = d.seed.astype(int); d["n"] = d.n.astype(int)
    d.loc[d.kind == "theta_0_after_projection", "milestone"] = 0
    return d[d.kind.isin(["milestone", "theta_0_after_projection"])]

ev = load(G / "runs")
assert ev.run.nunique() == 120, ev.run.nunique()
REPORT = range(31, 41); TUNE = (101, 102, 103); CELL = "ctheta0_r0.25_eta1"
LBL = {"ppo_sgfw": "PPO--SGFW", "ppo_projected": "PPO--projected", "ppo_adam": "PPO--Adam$^\\dagger$", "mmd": "MMD$^\\dagger$"}
rep = ev[ev.seed.isin(REPORT)]
fin = rep[rep.milestone == rep.n]
init = rep[rep.milestone == 0].set_index(["game", "method", "seed"]).nc
out = {"final": {}, "contrast": {}}

def fmt(v): return f"{v:.3f}"
lines = []
for game, gname, steps, meths in [("pttt", "Phantom TTT", "10M", ["ppo_sgfw", "ppo_projected", "ppo_adam", "mmd"]),
                                  ("dh3", "Dark Hex $3{\\times}3$", "5M", ["ppo_sgfw", "ppo_projected"])]:
    for j, m in enumerate(meths):
        d = fin[(fin.game == game) & (fin.method == m)].sort_values("seed"); assert len(d) == 10
        x = d.nc.values; lo, hi = boot_ci(x); e = d.expl.values; elo, ehi = boot_ci(e)
        ratio = float(np.median(x / init.loc[[(game, m, s) for s in d.seed]].values))
        out["final"][f"{game}/{m}"] = dict(iqm=trim_mean(x), ci=[lo, hi], median=float(np.median(x)), min=float(x.min()),
                                          max=float(x.max()), ratio_median=ratio, expl_iqm=trim_mean(e), expl_ci=[elo, ehi],
                                          init_median=float(np.median(init.loc[[(game, m, s) for s in d.seed]].values)))
        g = f"\\multirow{{{len(meths)}}}{{*}}{{\\begin{{tabular}}[c]{{@{{}}l@{{}}}}{gname}\\\\({steps} steps)\\end{{tabular}}}}" if j == 0 else ""
        lines.append(f"{g} & {LBL[m]} & {fmt(trim_mean(x))} {{\\scriptsize[{fmt(lo)}, {fmt(hi)}]}} & {fmt(np.median(x))} & "
                     f"{fmt(x.min())}--{fmt(x.max())} & {ratio:.2f} & {fmt(trim_mean(e))} {{\\scriptsize[{fmt(elo)}, {fmt(ehi)}]}}\\\\")
    lines.append("\\midrule")
for game, gname in [("pttt", "Phantom TTT"), ("dh3", "Dark Hex $3{\\times}3$")]:
    f = fin[fin.game == game].pivot(index="seed", columns="method", values="nc")
    D = (f.ppo_sgfw - f.ppo_projected).values; lo, hi = boot_ci(D)
    out["contrast"][game] = dict(iqm=trim_mean(D), ci=[lo, hi], median=float(np.median(D)), n_negative=int((D < 0).sum()),
                                 min=float(D.min()), max=float(D.max()))
    lines.append(f"{gname} & \\multicolumn{{6}}{{l}}{{paired difference SGFW $-$ projected: IQM {fmt(trim_mean(D))} "
                 f"{{\\scriptsize[{fmt(lo)}, {fmt(hi)}]}}; negative (favours SGFW) on {(D < 0).sum()} of 10 seeds}}\\\\")
fp = fin[fin.game == "pttt"].pivot(index="seed", columns="method", values="nc")
for a, b in [("ppo_projected", "ppo_adam"), ("ppo_adam", "mmd")]:
    D = (fp[a] - fp[b]).values; lo, hi = boot_ci(D)
    out["contrast"][f"pttt/{a}-{b}"] = dict(iqm=trim_mean(D), ci=[lo, hi], n_negative=int((D < 0).sum()))
(HERE / "tables" / "large_final.tex").write_text(
    "\\begin{tabular}{llccccc}\n\\toprule\nGame & Method & NashConv IQM [95\\% CI] & Median & Min--max & Final/initial & Exploitability IQM [95\\% CI]\\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
curves = rep.groupby(["game", "method", "milestone"]).nc.apply(trim_mean).unstack()
out["curves_iqm"] = {f"{g}/{m}": {str(int(k)): float(v) for k, v in r.dropna().items()} for (g, m), r in curves.iterrows()}

# ---- tuning table (Appendix E)
tun = ev[(ev.game == "pttt") & ev.seed.isin(TUNE) & (ev.milestone == 2000000)]
med = tun.groupby(["cell", "method"]).nc.median().unstack()
def rk(c): r = float(re.search(r"_r([\d.]+)_", c).group(1)); e = float(re.search(r"_eta([\d.]+)", c).group(1)); return r, e
tl = []
for c in sorted(med.index, key=rk):
    r, e = rk(c); s = med.loc[c, "ppo_sgfw"] + med.loc[c, "ppo_projected"]
    rs = {0.015625: "1/64", 0.0625: "1/16", 0.25: "1/4", 1.0: "1", 4.0: "4"}[r]
    mark = " (selected)" if c == CELL else ""
    tl.append(f"{rs} & {e:g} & {med.loc[c,'ppo_sgfw']:.3f} & {med.loc[c,'ppo_projected']:.3f} & {s:.3f}{mark}\\\\")
out["tuning_median"] = {c: {k: float(v) for k, v in med.loc[c].items()} for c in med.index}
(HERE / "tables" / "large_tuning.tex").write_text(
    "\\begin{tabular}{ccccl}\n\\toprule\n$r$ & $\\eta_1$ & SGFW & projected & Sum\\\\\n\\midrule\n" + "\n".join(tl) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- exploratory moving centre (Appendix E)
ex = load(G / "exploratory" / "recenter" / "runs")
ex["K"] = ex.cell.str.extract(r"_rc(\d+)").astype(int); ex["cell0"] = ex.cell.str.replace(r"_rc\d+", "", regex=True)
fx = tun.assign(K=0, cell0=tun.cell)
allx = pd.concat([ex[ex.milestone == 2000000], fx[fx.cell0.isin(ex.cell0.unique()) & fx.method.isin(ex.method.unique())]])
xl = []; out["recenter"] = {}
for (cell0, m), d in allx.groupby(["cell0", "method"]):
    for K, dk in d.groupby("K"):
        v = dk.sort_values("seed").nc.values
        r, e = rk(cell0 + "_"); rs = {0.25: "1/4", 1.0: "1"}[r]
        xl.append((r, m, K, f"{LBL[m]} & {rs} & {e:g} & {'fixed' if K == 0 else K} & " + ", ".join(f"{u:.3f}" for u in v) + f" & {np.median(v):.3f}\\\\"))
        out["recenter"][f"{cell0}/{m}/K{K}"] = [float(u) for u in v]
xl.sort(key=lambda t: (t[0], t[1] != "ppo_sgfw", t[2]))
(HERE / "tables" / "large_recenter.tex").write_text(
    "\\begin{tabular}{lcccccc}\n\\toprule\nMethod & $r$ & $\\eta_1$ & $K$ & NashConv at 2M (seeds 101, 102, 103) & Median\\\\\n\\midrule\n"
    + "\n".join(t[3] for t in xl) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- figure
dist = pd.read_csv(G / "analysis" / "dist_theta0.csv"); dist = dist[(dist.game == "pttt") & dist.seed.isin(REPORT)]
R = float(dist.R.dropna().median()); out["R_pttt"] = R
out["dist_median"] = {m: {str(int(k)): float(v) for k, v in g.groupby("milestone").dist_theta0.median().items()} for m, g in dist.groupby("method")}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titlelocation": "left", "savefig.bbox": "tight"})
meth = ["ppo_sgfw", "ppo_projected", "ppo_adam", "mmd"]
name = {"ppo_sgfw": "PPO–SGFW", "ppo_projected": "PPO–projected", "ppo_adam": "PPO–Adam", "mmd": "MMD"}
col = {"ppo_sgfw": "#C0392B", "ppo_projected": "#1F5F9E", "ppo_adam": "#5E8F4E", "mmd": "#7B5EA7"}
mk = {"ppo_sgfw": "o", "ppo_projected": "s", "ppo_adam": "^", "mmd": "D"}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw=dict(hspace=0.55, wspace=0.45))
def draw(ax, game, ms, title):
    d = rep[rep.game == game].assign(M=lambda z: z.milestone / 1e6)
    for m in ms:
        dm = d[d.method == m]
        for _, ds in dm.groupby("seed"):
            ds = ds.sort_values("M"); ax.plot(ds.M, ds.nc, color=col[m], lw=0.6, alpha=0.25, zorder=1)
        g = dm.groupby("M").nc.apply(trim_mean)
        ax.plot(g.index, g.values, color=col[m], lw=1.8, marker=mk[m], ms=4, zorder=3, label=name[m])
    ax.set_xlabel("environment steps (millions)"); ax.set_ylabel("exact NashConv"); ax.set_title(title)
    ax.set_ylim(0, 2.0); ax.margins(x=0.04)
draw(axs[0, 0], "pttt", meth, "Phantom TTT: SGFW 1.50, proj. 0.71")
draw(axs[0, 1], "dh3", meth[:2], "Dark Hex 3×3: SGFW 0.46, proj. 0.26")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 1.02), frameon=False, handlelength=2.2)
ax = axs[1, 0]
for i, g in enumerate(["pttt", "dh3"]):
    f = fin[fin.game == g].pivot(index="seed", columns="method", values="nc"); D = (f.ppo_sgfw - f.ppo_projected).values
    ax.scatter(i + np.random.default_rng(1).uniform(-0.09, 0.09, len(D)), D, s=14, color="#555555", alpha=0.75, edgecolor="none", zorder=2)
    ax.hlines(trim_mean(D), i - 0.22, i + 0.22, color="black", lw=2, zorder=3)
ax.axhline(0, color="#6B6B6B", lw=0.8, ls="--", zorder=1)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Phantom TTT\n(10M steps)", "Dark Hex 3×3\n(5M steps)"])
ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.1, 1.0); ax.set_ylabel("NashConv difference\n(SGFW − projected)")
ax.set_title("SGFW higher on 10/10 seeds per game")
ax.text(1.45, -0.07, "below 0: SGFW better", ha="right", va="bottom", fontsize=7, color="#6B6B6B")
ax = axs[1, 1]
for m in meth:
    g = dist[dist.method == m].groupby("milestone").dist_theta0.median()
    ax.plot(g.index / 1e6, g.values, color=col[m], lw=1.8, marker=mk[m], ms=4)
ax.axhline(R, color="black", lw=0.8, ls=":"); ax.text(10.4, R + 1.2, f"ball radius R = {R:.1f}", ha="right", va="bottom", fontsize=7)
ax.set_xlabel("environment steps (millions)"); ax.set_ylabel(r"distance from anchor $\|\theta-\theta_0\|_2$")
ax.set_title("Phantom TTT: SGFW at median 0.4R"); ax.set_ylim(0, 56); ax.set_xlim(0.5, 10.5)
for a, lt in zip(axs.flat, "abcd"):
    a.text(-0.24, 1.02, lt, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")
fig.savefig(HERE / "figures" / "large_seq_games.pdf"); plt.close(fig)
(HERE / "review" / "v5_direction2_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ["final", "contrast"]}, indent=1)); print("R", R)
