from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pathlib
import re

import numpy as np

# Recomputes every number of the aggregate JSON from the raw summary.json files in
# <results>/Benchmark_v3 (<results> = --results-dir, $SFW_RESULTS or <repo>/results).
REPO = pathlib.Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser()
_ap.add_argument("--aggregate", default=None, help="benchmark_v3_aggregate.json to check (default: "
                 "<repo>/paper_outputs/benchmark_v3, else the Zenodo copy)")
_ap.add_argument("--results-dir", default=None,
                 help="folder with the Zenodo results (default: $SFW_RESULTS or <repo>/results)")
_args = _ap.parse_args()
BENCH = (pathlib.Path(_args.results_dir).resolve() if _args.results_dir else
         pathlib.Path(os.environ.get("SFW_RESULTS") or REPO / "results")) / "Benchmark_v3"
LOGS = BENCH / "RunLogs"
_fresh = REPO / "paper_outputs" / "benchmark_v3" / "benchmark_v3_aggregate.json"
AGG = pathlib.Path(_args.aggregate) if _args.aggregate else (
    _fresh if _fresh.is_file() else BENCH / "benchmark_v3_aggregate.json")
print("aggregate:", AGG)
aggregate = json.loads(AGG.read_text(encoding="utf-8"))
methods = {"V3", "V0", "V3MA", "adam", "adamw", "la_adam", "gda", "pgd"}
keys = ("nashconv", "nashconv_avg")

def records(tag: str, stage: str) -> list[dict]:
    root = BENCH / ("runs_v3_" + tag) / stage
    if os.name == "nt":                     # long run-folder names on Windows
        root = pathlib.Path("\\\\?\\" + str(root))
    result = []
    for path in sorted(root.glob("*/summary.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        value["_folder"] = path.parent.name
        value["_method"] = path.parent.name.split("variant", 1)[1].split("__", 1)[0]
        if value["_method"].startswith("adamw_weight_decay"):
            value["_method"] = "adamw"
        result.append(value)
    return result

def iqm(values: list[float]) -> float:
    sorted_values = sorted(values)
    assert len(sorted_values) == 10
    return sum(sorted_values[2:8]) / 6

def ci(values: list[float]) -> tuple[float, float]:
    x = np.array(values, dtype=float)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(2000):
        sample = sorted(rng.choice(x, len(x)))
        draws.append(sum(sample[2:8]) / 6)
    return tuple(float(v) for v in np.percentile(draws, [2.5, 97.5]))

def pair_probability(x: list[float], y: list[float]) -> float:
    return sum(a < b for a in x for b in y) / 100 + sum(a == b for a in x for b in y) / 200

stages = ("exp_untrained", "exp_tune", "exp_pilot", "exp_main")
all_rows = {tag: {stage: records(tag, stage) for stage in stages}
            for tag in ("g0p01", "g2")}
for tag in all_rows:
    for stage in stages:
        assert len(all_rows[tag][stage]) == aggregate["counts"][tag][stage], (tag, stage)

main = all_rows["g0p01"]["exp_main"]
groups = collections.defaultdict(list)
for row in main:
    cfg = row["config"]
    assert cfg["seed"] in range(1, 11)
    assert cfg["actor_out_std"] == 0.01
    assert cfg["total_timesteps"] == 200000
    assert all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k]) for k in keys)
    groups[(cfg["env_id"], row["_method"])].append(row)
assert len(groups) == 16
assert all(len(g) == 10 and sorted(r["config"]["seed"] for r in g) == list(range(1, 11))
           for g in groups.values())

for item in aggregate["rows"]:
    env, method = item["env"], item["method"]
    group = groups[(env, method)]
    for aggregate_key, raw_key in (("last", "nashconv"), ("average", "nashconv_avg")):
        values = [float(r[raw_key]) for r in group]
        result = item[aggregate_key]
        assert math.isclose(iqm(values), result["iqm"], abs_tol=1e-12), (env, method, aggregate_key)
        expected_ci = ci(values)
        assert all(math.isclose(a, b, abs_tol=1e-12)
                   for a, b in zip(expected_ci, result["ci"])), (env, method, aggregate_key)
        if method != "V3":
            v3 = [float(r[raw_key]) for r in groups[(env, "V3")]]
            assert math.isclose(pair_probability(v3, values), result["p_vs_v3"],
                                abs_tol=1e-12), (env, method, aggregate_key)

for tag in ("g0p01", "g2"):
    for env in ("rps", "biased_rps"):
        group = [r for r in all_rows[tag]["exp_untrained"]
                 if r["config"]["env_id"] == env]
        assert len(group) == 10
        assert sorted(r["config"]["seed"] for r in group) == list(range(1, 11))
        assert all(r["config"]["lr"] == 0.0 for r in group)
        expected = aggregate["untrained"][tag][env]
        values = [float(r["nashconv"]) for r in group]
        assert math.isclose(iqm(values), expected["iqm"], abs_tol=1e-12)
        assert all(math.isclose(a, b, abs_tol=1e-12)
                   for a, b in zip(ci(values), expected["ci"]))

seen = (all_rows["g0p01"]["exp_untrained"] + all_rows["g0p01"]["exp_tune"]
        + all_rows["g0p01"]["exp_pilot"] + main + all_rows["g2"]["exp_untrained"])
diverged = sum(bool(r.get("diverged")) for r in seen)
bad = sum(not all(isinstance(r.get(k), (int, float)) and math.isfinite(r[k])
                  for k in keys) for r in seen)
log = ((LOGS / "bench_g001_quick.log").read_bytes().decode("utf-16")
       + (LOGS / "bench_g2_untrained.log").read_bytes().decode("utf-16"))
failed = sum(int(v) != 0 for v in re.findall(r"\brc=(-?\d+)\b", log))
assert (diverged, bad, failed) == (aggregate["diverged"], aggregate["bad_metrics"],
                                   aggregate["failed_jobs"]) == (0, 0, 0)
print("VERIFY_OK: 16 main groups x 10 seeds; 32 IQM/CI pairs and 28 pair probabilities")
print("VERIFY_OK: 4 untrained IQM/CI pairs; 0 diverged, 0 nonfinite, 0 failed jobs")