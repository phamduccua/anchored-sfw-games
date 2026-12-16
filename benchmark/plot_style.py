"""Paper-figure helpers (matplotlib only).  Copy next to the experiment code and import.

    import plot_style as ps
    ps.setup()                                    # fonts, sizes, vector output
    fig, ax = ps.figure(cols=1)                   # 1 = single column, 2 = full width
    ps.line_band(ax, x, runs, "Adam")             # mean/IQM line + CI band over seeds
    ps.pareto(ax, xs, ys, names, lower_x=True)    # scatter + Pareto front
    ps.save(fig, "figures/main")                  # -> main.pdf (paper) + main.png (preview)

Rules it enforces: every method has a fixed colour AND marker AND line style (readable in
grayscale), text >= 8 pt at print size, vector PDF, tight bounding box.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# column widths of common templates (inches): article 11pt a4 ~ 6.3 full; two-column ~3.3 / 6.9
WIDTH = {1: 3.3, 2: 6.9, "article": 6.3}

# colour-blind-safe palette (Okabe-Ito) + markers + dashes: cycle through all three
_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442",
           "#000000", "#999999", "#882255", "#44AA99", "#117733", "#AA4499"]
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*", "p", "8"]
_DASHES = ["-", "--", "-.", ":"]
_STYLE: Dict[str, Dict] = {}


def setup(base: float = 8.5) -> None:
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base + 0.5, "axes.labelsize": base,
        "legend.fontsize": base - 1, "xtick.labelsize": base - 1, "ytick.labelsize": base - 1,
        "font.family": "serif", "mathtext.fontset": "cm",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.4,
        "lines.markersize": 4.5, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
    })


def register(names: Sequence[str], highlight: Iterable[str] = (),
             labels: Optional[Dict[str, str]] = None) -> None:
    """Fix the style of each method once, so it is identical in every figure.
    Methods in `highlight` (the proposed ones) get thicker lines and come first in colour."""
    hl = [n for n in names if n in set(highlight)]
    for i, n in enumerate(hl + [n for n in names if n not in set(highlight)]):
        _STYLE[n] = dict(color=_COLORS[i % len(_COLORS)], marker=_MARKERS[i % len(_MARKERS)],
                         linestyle=_DASHES[(i // len(_COLORS)) % len(_DASHES)] if n not in hl else "-",
                         linewidth=2.0 if n in hl else 1.2, zorder=3 if n in hl else 2,
                         label=(labels or {}).get(n, n))


def style(name: str) -> Dict:
    if name not in _STYLE:
        register(list(_STYLE) + [name])
    st = dict(_STYLE[name])
    st.pop("label", None)
    return st


def figure(cols=1, rows: int = 1, ncols: int = 1, height: Optional[float] = None, **kw):
    w = WIDTH.get(cols, cols) if not isinstance(cols, float) else cols
    h = height or (w / ncols) * 0.78 * rows
    kw.setdefault("layout", "constrained")        # no overlapping labels between panels
    return plt.subplots(rows, ncols, figsize=(w, h), squeeze=False, **kw)


def log_axis(ax, which: str = "y") -> None:
    """Log scale with clean labels at 1, 2, 5 x 10^k (also readable when the data span less
    than one decade); no labels on the other minor ticks."""
    from matplotlib import ticker
    fmt = ticker.FuncFormatter(lambda v, _: "%g" % v if 1e-3 <= v < 1e4 else
                               r"$%g	imes10^{%d}$" % (v / 10 ** np.floor(np.log10(v)),
                                                       np.floor(np.log10(v))))
    for a in (["x", "y"] if which == "both" else [which]):
        axis = ax.xaxis if a == "x" else ax.yaxis
        (ax.set_xscale if a == "x" else ax.set_yscale)("log")
        lo, hi = (ax.get_xlim() if a == "x" else ax.get_ylim())
        span = np.log10(max(hi, 1e-300) / max(lo, 1e-300)) if lo > 0 else 9
        subs = (1.0, 2.0, 5.0) if span <= 2.5 else (1.0,)   # few labels on long axes
        axis.set_major_locator(ticker.LogLocator(base=10, subs=subs, numticks=8))
        axis.set_major_formatter(fmt)
        axis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
        axis.set_minor_formatter(ticker.NullFormatter())


def sci_x(ax) -> None:
    """Large linear x values (steps): 2e5 shown as 2 with a x10^5 offset."""
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))


def legend_below(fig, axes, ncol: int = 5) -> None:
    """One shared legend under all panels (unique labels, in drawing order)."""
    seen, hs, ls = set(), [], []
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l); hs.append(h); ls.append(l)
    rank = {st.get("label", n): i for i, (n, st) in enumerate(_STYLE.items())}
    lab_rank = lambda l: min([i for n, i in rank.items() if n == l] + [len(rank)])  # noqa: E731
    order = sorted(range(len(ls)), key=lambda i: (lab_rank(ls[i]), i))
    hs, ls = [hs[i] for i in order], [ls[i] for i in order]
    fig.legend(hs, ls, loc="outside lower center", ncol=ncol, handlelength=2.2,
               columnspacing=1.2)


def iqm(x) -> float:
    x = np.sort(np.asarray(x, float)[~np.isnan(np.asarray(x, float))])
    if len(x) == 0:
        return np.nan
    lo, hi = int(np.floor(0.25 * len(x))), int(np.ceil(0.75 * len(x)))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def boot_ci(x, stat=iqm, n: int = 2000, seed: int = 0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [stat(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def line_band(ax, x, runs, name: str, stat: str = "iqm", label: Optional[str] = None,
              markevery: Optional[int] = None):
    """runs: array (seeds, len(x)). Line = IQM (or mean), band = 25-75% across seeds."""
    runs = np.asarray(runs, float)
    mid = np.apply_along_axis(iqm, 0, runs) if stat == "iqm" else np.nanmean(runs, 0)
    lo, hi = np.nanpercentile(runs, 25, 0), np.nanpercentile(runs, 75, 0)
    st = style(name)
    ax.plot(x, mid, label=label or name, color=st["color"], linestyle=st["linestyle"],
            linewidth=st["linewidth"], marker=st["marker"],
            markevery=markevery or max(1, len(x) // 6), zorder=st["zorder"])
    ax.fill_between(x, lo, hi, color=st["color"], alpha=0.15, linewidth=0)


def pareto(ax, xs, ys, names, lower_x: bool = True, higher_y: bool = True,
           xerr=None, yerr=None, labels: Optional[Dict[str, str]] = None, annotate: bool = True):
    """Scatter of methods on two criteria + their Pareto front (dashed)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    for i, n in enumerate(names):
        st = style(n)
        ax.errorbar(xs[i], ys[i],
                    xerr=None if xerr is None else np.array(xerr[i]).reshape(2, 1),
                    yerr=None if yerr is None else np.array(yerr[i]).reshape(2, 1),
                    fmt=st["marker"], color=st["color"], ms=6 if st["linewidth"] > 1.5 else 4.5,
                    mec="k" if st["linewidth"] > 1.5 else st["color"], mew=0.6,
                    elinewidth=0.6, capsize=0, zorder=st["zorder"] + 1,
                    label=(labels or {}).get(n, n))
        if annotate:
            ax.annotate((labels or {}).get(n, n), (xs[i], ys[i]), fontsize=6.5,
                        xytext=(3, 3), textcoords="offset points")
    sx = xs if lower_x else -xs
    sy = -ys if higher_y else ys
    front = [i for i in range(len(xs)) if not np.isnan(sx[i] + sy[i]) and not any(
        (sx[j] <= sx[i] and sy[j] <= sy[i] and (sx[j] < sx[i] or sy[j] < sy[i]))
        for j in range(len(xs)) if not np.isnan(sx[j] + sy[j]))]
    front.sort(key=lambda i: xs[i])
    ax.plot(xs[front], ys[front], "k--", lw=0.8, alpha=0.6, zorder=1)
    return front


def bars(ax, groups: Sequence[str], values: Dict[str, Sequence[float]],
         err: Optional[Dict[str, Sequence]] = None, width: float = 0.8):
    """Grouped bars, y-axis from zero; values[method][group]."""
    names = list(values)
    w = width / len(names)
    for k, n in enumerate(names):
        st = style(n)
        x = np.arange(len(groups)) + (k - (len(names) - 1) / 2) * w
        ax.bar(x, values[n], w, color=st["color"], edgecolor="k", linewidth=0.4,
               hatch=["", "//", "..", "xx", "\\\\"][k % 5], label=n,
               yerr=None if err is None else np.array(err[n]).T, capsize=1.5,
               error_kw={"elinewidth": 0.6})
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.set_ylim(bottom=0)


def save(fig, path: str, png: bool = True) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path + ".pdf")
    if png:
        fig.savefig(path + ".png", dpi=200)
    plt.close(fig)
