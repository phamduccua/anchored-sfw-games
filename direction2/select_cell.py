"""Apply the frozen PTTT tuning selection rule (protocol.yaml, phases.pttt_tuning.selection_rule).

Exit codes: 0 = selected, interior of the r grid (report runs may start)
            3 = selected cell on an edge of the r grid -> review the grid first
            2 = tuning incomplete (missing runs or evaluations)
Writes direction2_gpu/analysis/tuning_selection.{json,md}; with --record appends a dated
amendment to protocol.yaml.
"""

import argparse
import datetime as dt
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from direction2.campaign import ETA_GRID, R_GRID, RUNS, OUT, TUNE_SEEDS, phase_jobs  # noqa: E402


def final_eval(rid, steps):
    p = os.path.join(RUNS, rid, "evals", f"step_{steps}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    jobs = phase_jobs("pttt_tuning")
    table, missing = {}, []
    for j in jobs:
        ev = final_eval(j["run_id"], j["steps"])
        if ev is None:
            missing.append(j["run_id"])
            continue
        table.setdefault((j["method"], j["r"], j["eta1"]), {})[j["seed"]] = ev["nashconv"]
    if missing:
        print(f"INCOMPLETE: {len(missing)} tuning runs without final evaluation")
        sys.exit(2)
    cells = []
    for r in R_GRID:
        for e in ETA_GRID:
            ms = {m: statistics.median(table[(m, r, e)][s] for s in TUNE_SEEDS) for m in ("ppo_sgfw", "ppo_projected")}
            cells.append(dict(r=r, eta1=e, median_sgfw=ms["ppo_sgfw"], median_projected=ms["ppo_projected"],
                              score=ms["ppo_sgfw"] + ms["ppo_projected"],
                              sgfw=table[("ppo_sgfw", r, e)], projected=table[("ppo_projected", r, e)]))
    best = min(c["score"] for c in cells)
    tied = [c for c in cells if c["score"] - best <= 1e-6]
    chosen = sorted(tied, key=lambda c: (c["r"], c["eta1"]))[0]
    per_branch = {m: min(cells, key=lambda c: (c[f"median_{k}"], c["r"], c["eta1"]))
                  for m, k in (("ppo_sgfw", "sgfw"), ("ppo_projected", "projected"))}
    edge = chosen["r"] in (min(R_GRID), max(R_GRID))
    res = dict(date=dt.date.today().isoformat(), chosen=dict(r=chosen["r"], eta1=chosen["eta1"],
               score=chosen["score"]), r_edge=edge, ties=len(tied),
               secondary_best_per_branch={m: dict(r=c["r"], eta1=c["eta1"]) for m, c in per_branch.items()},
               cells=[{k: (v if not isinstance(v, dict) else {str(s): x for s, x in v.items()}) for k, v in c.items()}
                      for c in cells])
    os.makedirs(os.path.join(OUT, "analysis"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "analysis", "tuning_selection.json"), "w"), indent=2)
    with open(os.path.join(OUT, "analysis", "tuning_selection.md"), "w") as f:
        f.write("| r | eta1 | median NashConv SGFW | median NashConv projected | sum |\n|---|---|---|---|---|\n")
        for c in cells:
            mark = " **(chosen)**" if c is chosen else ""
            f.write(f"| {c['r']:g} | {c['eta1']:g} | {c['median_sgfw']:.4f} | {c['median_projected']:.4f} | "
                    f"{c['score']:.4f}{mark} |\n")
        f.write(f"\nChosen common cell: r={chosen['r']:g}, eta1={chosen['eta1']:g}; r on grid edge: {edge}\n")
    print(open(os.path.join(OUT, "analysis", "tuning_selection.md")).read())
    if a.record:
        with open(os.path.join(OUT, "protocol.yaml"), "a") as f:
            f.write(f"""  - date: {res['date']}
    decided_by: frozen selection rule applied by direction2/select_cell.py (no report seed seen)
    items:
      selected_cell: {{r: {chosen['r']!r}, eta1: {chosen['eta1']!r}, score_sum_of_medians: {chosen['score']:.6f}}}
      r_on_grid_edge: {str(edge).lower()}
      secondary_best_per_branch: {json.dumps(res['secondary_best_per_branch'])}
      evidence: direction2_gpu/analysis/tuning_selection.json
""")
    sys.exit(3 if edge else 0)


if __name__ == "__main__":
    main()
