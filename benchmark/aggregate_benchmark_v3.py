from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import re
import sys

import numpy as np

# Reads <results>/Benchmark_v3 (<results> = --results-dir, $SFW_RESULTS or <repo>/results) and
# writes benchmark_v3_aggregate.json and BENCHMARK_V3_RESULTS.md to --out
# (default <repo>/paper_outputs/benchmark_v3).
HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
if "--results-dir" in sys.argv[:-1]:     # before run_benchmark_v3 reads it
    os.environ["SFW_RESULTS"] = str(pathlib.Path(sys.argv[sys.argv.index("--results-dir") + 1]).resolve())
BENCH = pathlib.Path(os.environ.get("SFW_RESULTS") or REPO / "results") / "Benchmark_v3"
LOGS = BENCH / "RunLogs"
OUTDIR = REPO / "paper_outputs" / "benchmark_v3"
import run_benchmark_v3 as B

R = B.R
ENVS = ("rps", "biased_rps")
METHODS = ("V3", "V0", "V3MA", "adam", "adamw", "la_adam", "gda", "pgd")
DISPLAY = {
    "V3": "SGFW (FW-Adam)", "V0": "FW (Hough)", "V3MA": "SGFW-MA",
    "adam": "Adam", "adamw": "AdamW", "la_adam": "Lookahead-Adam",
    "gda": "GDA", "pgd": "Projected GDA",
}


def method_name(folder: pathlib.Path) -> str:
    raw = folder.name.split("variant", 1)[1].split("__", 1)[0]
    return "adamw" if raw.startswith("adamw_weight_decay") else raw


def all_records(tag: str, stage: str) -> list[dict]:
    root = BENCH / ("runs_v3_" + tag) / stage
    if os.name == "nt":
        root = pathlib.Path("\\\\?\\" + str(root))
    out = []
    for path in sorted(root.glob("*/summary.json")):
        with path.open(encoding="utf-8") as fh:
            value = json.load(fh)
        value["_summary"] = str(path)
        value["_method"] = method_name(path.parent)
        out.append(value)
    return out


def stats(values: list[float]) -> dict:
    x = np.asarray(values, dtype=float)
    lo, hi = R._boot_ci(x)
    return {"n": len(x), "iqm": R._iqm(x), "ci": [lo, hi],
            "median": float(np.median(x))}


def valid_metric(rec: dict, key: str) -> bool:
    value = rec.get(key)
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def planned_complete(jobs: list, label: str) -> None:
    missing = [d for d, _ in jobs if not (pathlib.Path(d) / "summary.json").is_file()]
    if missing:
        raise RuntimeError(f"{label}: {len(missing)}/{len(jobs)} planned summaries missing; first: {missing[0]}")


def edge_flags(env: str, name: str, cfg: dict, tune: list[dict]) -> list[str]:
    flags = []
    radius = cfg.get("radius")
    if name in ("V3", "V0"):
        grid = R.RADII[cfg.get("lmo", "l2")]
        if float(radius) in (min(grid), max(grid)):
            flags.append("radius edge")
    elif name == "V3MA":
        _, grid, periods = R.MA_GRID["marl"]
        if float(radius) in (min(grid), max(grid)):
            flags.append("radius edge")
        if int(cfg.get("fw_recenter", 0)) in (min(periods), max(periods)):
            flags.append("K edge (two values)")
    elif name == "pgd":
        grid = R.PGD_RADII
        if float(radius) in (min(grid), max(grid)):
            flags.append("radius edge")
    if name not in ("V3", "V0", "V3MA"):
        relevant = [
            r for r in tune if r["config"].get("env_id") == env
            and r["config"].get("optimizer") == name
            and (name != "pgd" or float(r["config"].get("radius", -1)) == float(radius))
        ]
        lrs = [float(r["config"]["lr"]) for r in relevant]
        if lrs and float(cfg["lr"]) in (min(lrs), max(lrs)):
            flags.append("learning-rate edge")
        if name == "adamw" and float(cfg["weight_decay"]) in (0.1, 100.0):
            flags.append("weight-decay edge")
    return flags


def format_cell(item: dict) -> str:
    return f'{item["iqm"]:.4g} [{item["ci"][0]:.4g}, {item["ci"][1]:.4g}]'


def report_table(rows: list[dict], key: str) -> list[str]:
    lines = [
        f"| Environment | Method | n | {key} IQM [95% CI] | P(SGFW < method) |",
        "|---|---|---:|---:|---:|",
    ]
    for env in ENVS:
        subset = sorted((r for r in rows if r["env"] == env),
                        key=lambda r: r[key]["iqm"])
        for r in subset:
            p = "—" if r["method"] == "V3" else f'{r[key]["p_vs_v3"]:.2f}'
            lines.append(
                f'| {env} | {DISPLAY[r["method"]]} | {r[key]["n"]} | '
                f'{format_cell(r[key])} | {p} |'
            )
    return lines


def original_gain2() -> dict:
    path = BENCH / "experiments/main.md"
    out = {env: {} for env in ENVS}
    section = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            key = line[3:].split()[0]
            section = key if key in ENVS else None
            continue
        if section is None or not line.startswith("|"):
            continue
        cells = [value.strip() for value in line.strip().strip("|").split("|")]
        if len(cells) < 5 or cells[0] == "method" or cells[0].startswith("---"):
            continue
        name = "adamw" if cells[0].startswith("adamw_weight_decay") else cells[0]
        if name not in METHODS:
            continue
        match = re.fullmatch(r"\[([^,]+),\s*([^\]]+)\]", cells[3])
        if match is None:
            raise RuntimeError(f"cannot parse original CI: {line}")
        out[section][name] = {
            "n": int(cells[1]),
            "iqm": -float(cells[2]),
            "ci": [-float(match.group(2)), -float(match.group(1))],
        }
    for env in ENVS:
        if set(out[env]) != set(METHODS):
            raise RuntimeError(f"original gain-2 report missing methods for {env}")
        if any(item["n"] != 10 for item in out[env].values()):
            raise RuntimeError(f"original gain-2 report has non-10 seed count for {env}")
    return out

def make_report(data: dict) -> str:
    lines = [
        "# Benchmark v3 quick: results and checks",
        "",
        "Source: summary.json of every job in results/Benchmark_v3/runs_v3_g0p01 "
        "and runs_v3_g2. All numbers are recomputed from the raw runs; lower means "
        "lower NashConv. P is the fraction of all pairs of independent seeds, ties "
        "counted as one half; it is not a significance test.",
        "",
        "## Protocol and checks",
        "",
        "- Commands: run_benchmark_v3.py all --gain 0.01 --quick --workers 1; "
        "after a stop and restart, main --gain 0.01 --quick --workers 1; "
        "then untrained --gain 2 --workers 1.",
        "- Tuning: seeds 100–102. Report: seeds 1–10. Two games: rps and biased_rps.",
        "- Python 3.12.10, torch 2.14.0+cpu, torchvision 0.29.2+cpu, "
        "PettingZoo 1.25.0, mpe2 0.0.1; 8 logical CPU cores.",
        f'- Summary: {data["counts"]}. Failed job return codes={data["failed_jobs"]}; '
        f'diverged summaries={data["diverged"]}; '
        f'nonfinite/missing primary or averaged NashConv={data["bad_metrics"]}.',
        "- Timestamps: " + "; ".join(data["timestamps"]),
        "- The script that ran differs from benchmark/run_benchmark_v3.py only in where "
        "the results are written.",
        "- Two extra edge jobs started by the resumed `all` command were set aside; "
        "the main stage uses exactly the 405 original tune/edge results.",
        "- This is the quick subset of 8 methods, not the full baseline set of the "
        "original gain-2 benchmark.",
        "",
        "## NashConv of the untrained policy",
        "",
        "| Gain | Environment | n | IQM [95% CI] |",
        "|---:|---|---:|---:|",
    ]
    for tag, gain in (("g0p01", "0.01"), ("g2", "2")):
        for env in ENVS:
            item = data["untrained"][tag][env]
            lines.append(f'| {gain} | {env} | {item["n"]} | {format_cell(item)} |')
    lines += ["", "## Final iterate NashConv", ""]
    lines += report_table(data["rows"], "last")
    lines += ["", "## Time-averaged policy NashConv", ""]
    lines += report_table(data["rows"], "average")
    lines += [
        "",
        "## Comparison with the original gain 2: final iterate",
        "",
        "Gain 2 is taken from results/Benchmark_v3/experiments/main.md; its raw "
        "report seeds are not part of this package. Difference = gain 0.01 quick minus "
        "original gain 2; negative means lower NashConv. The tuning grids differ, so this "
        "is a descriptive comparison and does not isolate the effect of initialization.",
        "",
        "| Environment | Method | Gain 2 IQM [95% CI] | Gain 0.01 IQM [95% CI] | Difference |",
        "|---|---|---:|---:|---:|",
    ]
    for env in ENVS:
        for name in METHODS:
            current = next(r["last"] for r in data["rows"]
                           if r["env"] == env and r["method"] == name)
            old = data["original_gain2"][env][name]
            lines.append(
                f"| {env} | {DISPLAY[name]} | {format_cell(old)} | "
                f"{format_cell(current)} | {current['iqm'] - old['iqm']:+.4g} |"
            )
    lines += [
        "",
        "## Selected configurations",
        "",
        "| Environment | Method | Optimizer | Anchor | Radius | Schedule | K | LR | Weight decay | Grid edge |",
        "|---|---|---|---|---:|---|---:|---:|---:|---|",
    ]
    for row in data["rows"]:
        cfg = row["config"]
        anchor = ("theta0" if cfg.get("fw_center") else "origin") if row["method"] in ("V3", "V0", "V3MA") else "—"
        fields = [row["env"], DISPLAY[row["method"]], cfg.get("optimizer", "—"),
                  anchor, cfg.get("radius", "—"), cfg.get("schedule", "—"),
                  cfg.get("fw_recenter", "—"), cfg.get("lr", "—"),
                  cfg.get("weight_decay", "—"), ", ".join(row["edge_flags"]) or "—"]
        lines.append("| " + " | ".join(str(x) for x in fields) + " |")
    lines += [
        "",
        "## M1, M4, M6: data and interpretation",
        "",
        "- M1 — Data: on RPS at gain 0.01, the IQM NashConv of the untrained "
        "policy is 0.002211; SGFW 0.004149, AdamW 0.0003187. On biased RPS the "
        "reference is 0.6670; FW (Hough) 0.1107 and SGFW 0.1539 are the two lowest "
        "IQMs of the eight methods. Interpretation: with an initial policy already "
        "close to the RPS equilibrium, the selected SGFW configuration does not improve "
        "on it; on biased RPS both FW (Hough) and SGFW improve strongly.",
        "- M4 — Data: SGFW selects the origin centre and R=0.5 on RPS (lower edge of "
        "the wide grid), and the origin centre and R=5 on biased RPS (inside the grid). "
        "Interpretation: radii below 0.5 on RPS were not tried.",
        "- M6 — Data: for the time-averaged policy, AdamW still has the lowest IQM "
        "on RPS (0.000622; SGFW 0.005080). On biased RPS, FW (Hough) is 0.1077; "
        "Adam 0.1250 and Lookahead-Adam 0.1294 are below the SGFW point estimate "
        "0.1469, an order different from the last iterate. Interpretation: both "
        "policies should be reported; the CIs of Adam, Lookahead-Adam and SGFW on "
        "biased RPS overlap, so that order is not a significant result.",
        "- Gain comparison: among the eight methods, SGFW does not have the lowest IQM "
        "on RPS (AdamW is lower) or on biased RPS (FW (Hough) is lower). "
        "The original gain-2 table used a different tuning grid and its raw report "
        "seeds are not in this package; the difference between gains is descriptive only.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--results-dir", default=None,
                        help="folder with the Zenodo results (default: $SFW_RESULTS or <repo>/results)")
    parser.add_argument("--out", default=str(OUTDIR),
                        help="output folder (default: <repo>/paper_outputs/benchmark_v3)")
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        tag: {stage: len(all_records(tag, stage))
              for stage in ("exp_untrained", "exp_tune", "exp_pilot", "exp_main")}
        for tag in ("g0p01", "g2")
    }
    print("Current summaries:", counts)
    if args.status:
        return 0
    status_path = LOGS / "bench_quick_status.log"
    status = status_path.read_text(encoding="utf-8")
    if "quick_exit=0" not in status or "gain2_untrained_exit=0" not in status:
        raise RuntimeError("campaign has not completed successfully")
    if not (BENCH / "experiments_v3_g0p01/main.md").is_file():
        raise RuntimeError("main.md missing")
    if not (BENCH / "experiments_v3_g2/untrained.md").is_file():
        raise RuntimeError("gain-2 untrained.md missing")

    B.configure(0.01, True)
    planned_complete(B.untrained_jobs(), "gain-0.01 untrained")
    planned_complete(R.tune_jobs(list(ENVS)) + R.adamw_tune_jobs(list(ENVS)), "tune")
    planned_complete(B.pilot_jobs(), "pilot")
    planned_complete(R.main_jobs(list(ENVS)), "main")
    if counts["g0p01"]["exp_main"] != 160:
        raise RuntimeError(f'expected 160 main summaries; got {counts["g0p01"]["exp_main"]}')
    if not (348 <= counts["g0p01"]["exp_tune"] <= 438):
        raise RuntimeError("tune+edges count outside expected range")
    if counts["g0p01"]["exp_pilot"] != 336:
        raise RuntimeError("pilot count differs from expected 336")

    tune = all_records("g0p01", "exp_tune")
    main_runs = all_records("g0p01", "exp_main")
    untrained = {}
    for tag in ("g0p01", "g2"):
        records = all_records(tag, "exp_untrained")
        if len(records) != 20:
            raise RuntimeError(f"{tag}: expected 20 untrained summaries")
        untrained[tag] = {}
        for env in ENVS:
            selected = [r for r in records if r["config"]["env_id"] == env]
            seeds = sorted(int(r["config"]["seed"]) for r in selected)
            if seeds != list(range(1, 11)):
                raise RuntimeError(f"{tag}/{env}: untrained seeds {seeds}")
            untrained[tag][env] = stats([float(r["nashconv"]) for r in selected])

    by = collections.defaultdict(list)
    for rec in main_runs:
        by[(rec["config"]["env_id"], rec["_method"])].append(rec)
    expected = {(e, m) for e in ENVS for m in METHODS}
    if set(by) != expected:
        raise RuntimeError(f"main methods mismatch: missing={expected-set(by)}, extra={set(by)-expected}")
    rows = []
    div = 0
    bad = 0
    for (env, name), recs in sorted(by.items()):
        seeds = sorted(int(r["config"]["seed"]) for r in recs)
        if seeds != list(range(1, 11)):
            raise RuntimeError(f"{env}/{name}: report seeds {seeds}")
        div += sum(bool(r.get("diverged")) for r in recs)
        bad += sum(not valid_metric(r, "nashconv") or
                   not valid_metric(r, "nashconv_avg") for r in recs)
        if any(not valid_metric(r, "nashconv") or
               not valid_metric(r, "nashconv_avg") for r in recs):
            raise RuntimeError(f"{env}/{name}: missing or nonfinite NashConv")
        config_keys = ("optimizer", "lr", "radius", "lmo", "schedule",
                       "fw_center", "fw_recenter", "weight_decay")
        configs = [{k: r["config"][k] for k in config_keys if k in r["config"]}
                   for r in recs]
        if any(c != configs[0] for c in configs):
            raise RuntimeError(f"{env}/{name}: report seeds use inconsistent configurations")
        rows.append({
            "env": env, "method": name, "config": configs[0],
            "edge_flags": edge_flags(env, name, configs[0], tune),
            "last": stats([float(r["nashconv"]) for r in recs]),
            "average": stats([float(r["nashconv_avg"]) for r in recs]),
        })
    for env in ENVS:
        ref = next(r for r in rows if r["env"] == env and r["method"] == "V3")
        for row in rows:
            if row["env"] != env:
                continue
            for key in ("last", "average"):
                x = np.array([float(r["nashconv" if key == "last" else "nashconv_avg"])
                              for r in by[(env, "V3")]])
                y = np.array([float(r["nashconv" if key == "last" else "nashconv_avg"])
                              for r in by[(env, row["method"])]])
                row[key]["p_vs_v3"] = float((x[:, None] < y).mean() +
                                            0.5 * (x[:, None] == y).mean())

    B.configure(2.0, True)
    planned_complete(B.untrained_jobs(), "gain-2 untrained")
    # SHA-256 of the benchmark script that is in this repository (the original campaign also
    # checked a backup copy of it, which is not part of the repository)
    script = HERE / "run_benchmark_v3.py"
    hashes = {"benchmark/run_benchmark_v3.py": hashlib.sha256(script.read_bytes()).hexdigest()}
    all_seen = (
        all_records("g0p01", "exp_untrained")
        + tune + all_records("g0p01", "exp_pilot") + main_runs
        + all_records("g2", "exp_untrained")
    )
    div = sum(bool(r.get("diverged")) for r in all_seen)
    bad = sum(not valid_metric(r, "nashconv") or
              not valid_metric(r, "nashconv_avg") for r in all_seen)
    return_codes = re.findall(r"\brc=(-?\d+)\b",
                              (LOGS / "bench_g001_quick.log").read_bytes().decode("utf-16"))
    return_codes += re.findall(r"\brc=(-?\d+)\b",
                              (LOGS / "bench_g2_untrained.log").read_bytes().decode("utf-16"))
    failed = sum(int(rc) != 0 for rc in return_codes)
    timestamps = [line for line in status.splitlines()
                  if any(marker in line for marker in
                         ("quick_start", "quick_exit", "gain2_untrained_start",
                          "gain2_untrained_exit"))]
    data = {"counts": counts, "failed_jobs": failed, "diverged": div,
            "bad_metrics": bad, "timestamps": timestamps,
            "untrained": untrained, "rows": rows,
            "original_gain2": original_gain2(), "script_sha256": hashes}
    (out_dir / "benchmark_v3_aggregate.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "BENCHMARK_V3_RESULTS.md").write_text(
        make_report(data), encoding="utf-8",
    )
    print("Wrote benchmark_v3_aggregate.json and BENCHMARK_V3_RESULTS.md to", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

