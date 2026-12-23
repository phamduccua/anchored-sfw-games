from __future__ import annotations

import argparse
import json
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
BENCH = pathlib.Path(os.environ.get("SFW_RESULTS") or REPO / "results") / "Benchmark_v3"
# Aggregate JSON: --aggregate, else the one written by aggregate_benchmark_v3.py
# (<repo>/paper_outputs/benchmark_v3), else the Zenodo copy in <results>/Benchmark_v3.
def default_aggregate() -> pathlib.Path:
    fresh = REPO / "paper_outputs" / "benchmark_v3" / "benchmark_v3_aggregate.json"
    return fresh if fresh.is_file() else BENCH / "benchmark_v3_aggregate.json"
SOURCE = None
OUT = REPO / "paper_outputs" / "tables"
METHODS = ("V3", "V0", "V3MA", "adam", "adamw", "la_adam", "gda", "pgd")
LABELS = {
    "V3": "SGFW (FW-Adam)",
    "V0": "FW (Hough)",
    "V3MA": "SGFW-MA",
    "adam": "Adam",
    "adamw": "AdamW",
    "la_adam": "Lookahead-Adam",
    "gda": "GDA",
    "pgd": "Projected GDA",
}
END = r" \\"


def number(value: float) -> str:
    return f"{value:.3g}"


def config_number(value: float) -> str:
    rendered = number(value)
    if "e" in rendered:
        mantissa, exponent = rendered.split("e")
        return mantissa + r"\times10^{" + str(int(exponent)) + "}"
    return rendered


def cell(item: dict) -> str:
    return (r"\begin{tabular}[t]{@{}c@{}}" + number(item["iqm"])
            + r"\\[-1pt]{\scriptsize["
            + number(item["ci"][0]) + ", " + number(item["ci"][1])
            + r"]}\end{tabular}")


def table(data: dict, key: str) -> str:
    rows = {(r["env"], r["method"]): r for r in data["rows"]}
    title = "last iterate" if key == "last" else "time-averaged policy"
    label = "last" if key == "last" else "avg"
    lines = [
        "% Generated from benchmark_v3_aggregate.json. Lower is better.",
        r"\begin{table*}[t]",
        r"\centering\footnotesize",
        r"\caption{Repeated matrix-game MAPPO benchmark at actor last-layer gain $0.01$: "
        + title + r" NashConv (IQM over 10 report seeds, 95\% bootstrap CI). "
        + r"The quick subset was tuned on seeds 100--102; $P(\mathrm{SGFW}<X)$ "
        + r"uses all cross-method report-seed pairs and is descriptive.}",
        r"\label{tab:bench-g001-" + label + "}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & RPS & $P(\mathrm{SGFW}<X)$ & Biased RPS & $P(\mathrm{SGFW}<X)$" + END,
        r"\midrule",
    ]
    if key == "last":
        rps = data["untrained"]["g0p01"]["rps"]
        biased = data["untrained"]["g0p01"]["biased_rps"]
        lines.append("Untrained policy (Adam, lr=0) & " + cell(rps)
                     + " & -- & " + cell(biased) + " & --" + END)
        lines.append(r"\midrule")
    for method in METHODS:
        a, b = rows[("rps", method)][key], rows[("biased_rps", method)][key]
        pa = "--" if method == "V3" else number(a["p_vs_v3"])
        pb = "--" if method == "V3" else number(b["p_vs_v3"])
        lines.append(LABELS[method] + " & " + cell(a) + " & " + pa
                     + " & " + cell(b) + " & " + pb + END)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def config_text(row: dict) -> str:
    cfg = row["config"]
    if row["method"] in ("V3", "V0", "V3MA"):
        center = r"\theta_0" if cfg.get("fw_center") else "0"
        parts = [r"$c=" + center + r"$", "$R=" + number(cfg["radius"]) + "$",
                 (r"$1/(m\log m)$" if cfg["schedule"] == "mlogm" else cfg["schedule"])]
        if row["method"] == "V3MA":
            parts.append(r"\mbox{$K=" + str(cfg["fw_recenter"]) + "$}")
    else:
        parts = [r"$\eta=" + config_number(cfg["lr"]) + "$"]
        if row["method"] == "pgd":
            parts.append("$R=" + number(cfg["radius"]) + "$")
        if row["method"] == "adamw":
            parts.append(r"$\lambda=" + number(cfg["weight_decay"]) + "$")
    return ", ".join(parts)


def selected_table(data: dict) -> str:
    rows = {(r["env"], r["method"]): r for r in data["rows"]}
    lines = [
        "% Generated from benchmark_v3_aggregate.json.",
        r"\begin{table*}[t]",
        r"\centering\footnotesize",
        r"\caption{Selected configurations for the gain-$0.01$ quick benchmark. "
        + r"A grid-edge flag denotes a selected endpoint of a numeric tuning grid; "
        + r"the SGFW-MA period grid has only two values.}",
        r"\label{tab:bench-g001-selected}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llp{4.2cm}p{3.3cm}}",
        r"\toprule",
        "Game & Method & Selected configuration & Grid edge" + END,
        r"\midrule",
    ]
    for env in ("rps", "biased_rps"):
        for method in METHODS:
            row = rows[(env, method)]
            flags = ", ".join(row["edge_flags"]) or "--"
            lines.append(("RPS" if env == "rps" else "Biased RPS")
                         + " & " + LABELS[method] + " & " + config_text(row)
                         + " & " + flags + END)
        if env == "rps":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def main() -> None:
    global BENCH, SOURCE, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate", default=None, help="benchmark_v3_aggregate.json to read")
    ap.add_argument("--results-dir", default=None,
                    help="folder with the Zenodo results (default: $SFW_RESULTS or <repo>/results)")
    ap.add_argument("--out", default=str(OUT), help="folder for the .tex tables "
                    "(default: <repo>/paper_outputs/tables)")
    a = ap.parse_args()
    if a.results_dir:
        BENCH = pathlib.Path(a.results_dir).resolve() / "Benchmark_v3"
    SOURCE = pathlib.Path(a.aggregate) if a.aggregate else default_aggregate()
    OUT = pathlib.Path(a.out)
    print("aggregate:", SOURCE)
    if not SOURCE.is_file():
        raise SystemExit("Aggregate JSON not ready: wait for both benchmark parts to finish.")
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    assert data["counts"]["g0p01"]["exp_main"] == 160
    assert data["counts"]["g2"]["exp_untrained"] == 20
    assert len(data["rows"]) == 16
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "benchmark_g001_last.tex": table(data, "last"),
        "benchmark_g001_avg.tex": table(data, "average"),
        "benchmark_g001_selected.tex": selected_table(data),
    }
    for name, content in outputs.items():
        path = OUT / name
        path.write_text(content, encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()

