"""Compare results for tasks (b) and (c); writes JSON + markdown tables.

(b) inline (in-training) exact eval vs decoupled evaluator on the same checkpoints.
(c) final network/actor hashes + counters of the same (method, seed) run alone vs
    under n concurrent processes (task-(a) levels).
"""

import argparse
import csv
import glob
import json
import os


def check_b(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "metrics.csv"))))
    out = []
    for r in rows:
        ck = os.path.join(run_dir, r["checkpoint"])
        ev = json.load(open(os.path.join(run_dir, "evals", os.path.basename(ck).replace(".pt", ".json"))))
        d = {k: abs(float(r[f"inline_{k}"]) - ev[k]) for k in ["ev0", "expl0", "expl1", "nashconv", "exploitability"]}
        out.append(dict(milestone=int(r["milestone"]), env_step=int(r["env_step"]),
                        inline_nashconv=float(r["inline_nashconv"]), decoupled_nashconv=ev["nashconv"],
                        inline_ev0=float(r["inline_ev0"]), decoupled_ev0=ev["ev0"],
                        inline_expl0=float(r["inline_expl0"]), decoupled_expl0=ev["expl0"],
                        inline_expl1=float(r["inline_expl1"]), decoupled_expl1=ev["expl1"],
                        max_abs_diff=max(d.values()),
                        bitwise_equal=all(v == 0.0 for v in d.values()),
                        decoupled_cache_hit=ev["cache_hit"], decoupled_eval_s=ev["eval_s"],
                        inline_eval_s_cum=float(r["time_eval_s"]), actor_hash=r["actor_hash"],
                        decoupled_actor_hash=ev["actor_hash"]))
    return out


def check_c(alone_dir, parallel_root):
    out = []
    for sp in sorted(glob.glob(os.path.join(alone_dir, "*", "summary.json"))):
        name = os.path.basename(os.path.dirname(sp))  # e.g. p1_ppo_projected_s900
        key = name.split("_", 1)[1]
        ref = json.load(open(sp))
        for other in sorted(glob.glob(os.path.join(parallel_root, "n*_cuda", f"*_{key}", "summary.json"))):
            lvl = os.path.basename(os.path.dirname(os.path.dirname(other)))
            o = json.load(open(other))
            same_counters = all(ref[k] == o[k] for k in ["env_step", "rollouts", "minibatch_backward",
                                                          "actor_updates", "critic_updates"])
            out.append(dict(run=key, condition=lvl, alone_hash=ref["final_network_hash"][:16],
                            other_hash=o["final_network_hash"][:16],
                            network_bitwise_equal=ref["final_network_hash"] == o["final_network_hash"],
                            actor_bitwise_equal=ref["final_actor_hash"] == o["final_actor_hash"],
                            counters_equal=same_counters))
    return out


def md_table(rows):
    if not rows:
        return "(none)\n"
    keys = list(rows[0].keys())
    s = "| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n"
    for r in rows:
        s += "| " + " | ".join(f"{v:.10g}" if isinstance(v, float) else str(v) for v in r.values()) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-run", required=True)
    ap.add_argument("--c-alone", required=True)
    ap.add_argument("--c-parallel", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b = check_b(a.b_run)
    c = check_c(a.c_alone, a.c_parallel)
    json.dump(dict(b=b, c=c), open(os.path.join(a.out, "checks_bc.json"), "w"), indent=2)
    with open(os.path.join(a.out, "checks_bc.md"), "w") as f:
        f.write("## (b) inline vs decoupled exact evaluation\n\n" + md_table(b) + "\n")
        f.write("## (c) reproducibility alone vs concurrent\n\n" + md_table(c) + "\n")
    print(open(os.path.join(a.out, "checks_bc.md")).read())
    ok_b = all(r["max_abs_diff"] <= 1e-9 for r in b) and len(b) > 0
    ok_c = all(r["network_bitwise_equal"] and r["counters_equal"] for r in c) and len(c) > 0
    print("B_PASS" if ok_b else "B_FAIL", "C_PASS" if ok_c else "C_FAIL")


if __name__ == "__main__":
    main()
