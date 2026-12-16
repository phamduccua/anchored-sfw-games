"""Task (a): throughput vs number of concurrent training processes (no evaluation).

For each level n in --levels, launch n run.py processes at once (each --steps env
steps, --threads CPU threads, CUDA actor), sample RAM / GPU every 2 s, and record
aggregate env-steps/s = sum_i steps_i / wall_time_of_level.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time

import psutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
METHOD_CYCLE = [("ppo_sgfw", ["--r", "1", "--eta1", "0.3"]),
                ("ppo_projected", ["--r", "1", "--eta1", "0.3"]),
                ("ppo_adam", [])]


def gpu_sample():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                       "--format=csv,noheader,nounits"]).decode().strip().split(",")
        return float(out[0]), float(out[1]) / 1024
    except Exception:
        return float("nan"), float("nan")


def sampler(procs, stop, samples):
    while not stop.is_set():
        rss = 0
        for p in procs:
            try:
                pp = psutil.Process(p.pid)
                rss += pp.memory_info().rss + sum(c.memory_info().rss for c in pp.children(recursive=True))
            except psutil.Error:
                pass
        util, vram = gpu_sample()
        vm = psutil.virtual_memory()
        samples.append(dict(t=time.time(), rss_gb=rss / 1e9, sys_used_gb=(vm.total - vm.available) / 1e9,
                            gpu_util=util, gpu_mem_gb=vram, cpu_pct=psutil.cpu_percent(interval=None)))
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,2,4,6,8")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(REPO, "direction2_gpu", "checks", "a_parallel"))
    ap.add_argument("--game", default="classical_phantom_ttt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for n in [int(x) for x in a.levels.split(",")]:
        lvl_dir = os.path.join(a.out, f"n{n}_{a.device}")
        procs, logs = [], []
        base_mem = psutil.virtual_memory()
        t0 = time.time()
        for i in range(n):
            m, extra = METHOD_CYCLE[i % len(METHOD_CYCLE)]
            cmd = [PY, os.path.join(REPO, "direction2", "run.py"), "--game", a.game, "--method", m,
                   "--seed", str(900 + i // len(METHOD_CYCLE)), "--max-steps", str(a.steps), "--threads", str(a.threads),
                   "--device", a.device, "--out", lvl_dir, "--run-id", f"p{i}_{m}_s{900 + i // len(METHOD_CYCLE)}"] + extra
            env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
            log = open(os.path.join(a.out, f"n{n}_{a.device}_p{i}.log"), "w")
            logs.append(log)
            procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=env))
        stop, samples = threading.Event(), []
        th = threading.Thread(target=sampler, args=(procs, stop, samples), daemon=True)
        th.start()
        codes = [p.wait() for p in procs]
        wall = time.time() - t0
        stop.set()
        th.join()
        for log in logs:
            log.close()
        per = []
        for i in range(n):
            m, _ = METHOD_CYCLE[i % len(METHOD_CYCLE)]
            sp = os.path.join(lvl_dir, f"p{i}_{m}_s{900 + i // len(METHOD_CYCLE)}", "summary.json")
            per.append(json.load(open(sp)) if os.path.exists(sp) else None)
        ok = [s for s in per if s]
        steps = sum(s["env_step"] for s in ok)
        row = dict(n_procs=n, device=a.device, threads_per_proc=a.threads, ok=len(ok), exit_codes=str(codes),
                   wall_s=round(wall, 1), total_env_steps=steps,
                   aggregate_sps_wall=round(steps / wall, 1),
                   aggregate_sps_train=round(sum(s["steps_per_s"] for s in ok), 1),
                   mean_proc_sps=round(sum(s["steps_per_s"] for s in ok) / max(len(ok), 1), 1),
                   min_proc_sps=round(min(s["steps_per_s"] for s in ok), 1) if ok else 0,
                   peak_rss_sum_gb=round(max((x["rss_gb"] for x in samples), default=0), 2),
                   peak_sys_ram_used_gb=round(max((x["sys_used_gb"] for x in samples), default=0), 2),
                   base_sys_ram_used_gb=round((base_mem.total - base_mem.available) / 1e9, 2),
                   mean_gpu_util=round(sum(x["gpu_util"] for x in samples) / max(len(samples), 1), 1),
                   peak_gpu_util=max((x["gpu_util"] for x in samples), default=0),
                   peak_gpu_mem_gb=round(max((x["gpu_mem_gb"] for x in samples), default=0), 2),
                   mean_cpu_pct=round(sum(x["cpu_pct"] for x in samples) / max(len(samples), 1), 1),
                   per_proc_peak_vram_alloc_gb=max((s["peak_vram_gb"] for s in ok), default=0),
                   per_proc_peak_rss_gb=max((s["peak_ram_gb"] for s in ok), default=0))
        rows.append(row)
        print(json.dumps(row), flush=True)
        with open(os.path.join(a.out, f"samples_n{n}_{a.device}.json"), "w") as f:
            json.dump(samples, f)
    path = os.path.join(a.out, f"throughput_{a.device}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    base = rows[0]["aggregate_sps_wall"]
    for r in rows:
        print(f"n={r['n_procs']}: {r['aggregate_sps_wall']:.0f} sps  speedup={r['aggregate_sps_wall'] / base:.2f}  "
              f"RAM peak={r['peak_rss_sum_gb']} GB  GPU util={r['mean_gpu_util']}%")


if __name__ == "__main__":
    main()
