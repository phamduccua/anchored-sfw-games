"""Campaign runner for direction 2 (resumable job queue + manifest.csv).

  python direction2/campaign.py run --phase pttt_tuning      # run/resume a phase
  python direction2/campaign.py run --phase pttt_report --cell 0.0625,0.3
  python direction2/campaign.py status

* A run is complete iff runs/<run_id>/summary.json exists -> skipped.
* A run with checkpoints/latest.pt but no summary.json is restarted with --resume.
* Every start/finish/failure is appended to manifest.csv (never overwritten); failed runs
  are retried with the same config/seed (max --retries times).
* Run IDs do not contain the git commit (frozen protocol commit is in protocol.yaml),
  so committing analysis code mid-campaign does not orphan runs.
"""

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "direction2_gpu")
RUNS = os.path.join(OUT, "runs")
MANIFEST = os.path.join(OUT, "manifest.csv")
PY = sys.executable
PV = "v1"

R_GRID = [0.015625, 0.0625, 0.25, 1, 4]
ETA_GRID = [0.3, 1]
TUNE_SEEDS = [101, 102, 103]
REPORT_SEEDS = list(range(31, 41))
EXEC = {"classical_phantom_ttt": dict(device="cpu", threads=1, parallel=6),
        "classical_dark_hex": dict(device="cuda", threads=1, parallel=8)}
GAME_SHORT = {"classical_phantom_ttt": "pttt", "classical_dark_hex": "dh3"}


def job(game, method, seed, steps, milestones, r=None, eta1=None):
    hp = f"ctheta0_r{r:g}_eta{eta1:g}" if r is not None else "published"
    rid = f"{GAME_SHORT[game]}__{method}__{hp}__s{seed}__n{steps}__{PV}"
    args = ["--game", game, "--method", method, "--seed", str(seed), "--max-steps", str(steps),
            "--save-step0", "--run-id", rid, "--out", RUNS, "--protocol-version", PV]
    if milestones:
        args += ["--milestones", ",".join(str(m) for m in milestones)]
    if r is not None:
        args += ["--centre", "theta0", "--r", repr(r), "--eta1", repr(eta1)]
    return dict(run_id=rid, game=game, method=method, seed=seed, steps=steps, r=r, eta1=eta1, args=args)


def phase_jobs(phase, cell=None):
    if phase == "pttt_tuning":
        g = "classical_phantom_ttt"
        return [job(g, m, s, 2_000_000, [], r, e)
                for s in TUNE_SEEDS for r in R_GRID for e in ETA_GRID for m in ("ppo_sgfw", "ppo_projected")]
    if phase == "pttt_report_baselines":  # independent of tuning (published hparams)
        g = "classical_phantom_ttt"
        ms = [1_000_000, 2_000_000, 5_000_000]
        return [job(g, m, s, 10_000_000, ms) for s in REPORT_SEEDS for m in ("ppo_adam", "mmd")]
    if phase in ("pttt_report", "dh3_transfer"):
        assert cell, "--cell r,eta1 required"
        r, e = cell
        if phase == "pttt_report":
            g, steps, ms = "classical_phantom_ttt", 10_000_000, [1_000_000, 2_000_000, 5_000_000]
        else:
            g, steps, ms = "classical_dark_hex", 5_000_000, [1_000_000, 2_000_000]
        return [job(g, m, s, steps, ms, r, e) for s in REPORT_SEEDS for m in ("ppo_sgfw", "ppo_projected")]
    raise ValueError(phase)


def log_manifest(row):
    new = not os.path.exists(MANIFEST)
    keys = ["time", "event", "phase", "run_id", "game", "method", "seed", "steps", "r", "eta1",
            "device", "threads", "pid", "returncode", "resume", "note"]
    with open(MANIFEST, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in keys})


def is_done(rid):
    return os.path.exists(os.path.join(RUNS, rid, "summary.json"))


def has_ckpt(rid):
    return os.path.exists(os.path.join(RUNS, rid, "checkpoints", "latest.pt"))


def run_phase(phase, cell, parallel, retries, device, threads):
    jobs = phase_jobs(phase, cell)
    os.makedirs(RUNS, exist_ok=True)
    for j in jobs:
        if not any(r["run_id"] == j["run_id"] for r in read_manifest()):
            log_manifest(dict(j, event="planned", phase=phase, time=now()))
    todo = [j for j in jobs if not is_done(j["run_id"])]
    print(f"[{phase}] {len(jobs)} jobs, {len(jobs) - len(todo)} already complete, {len(todo)} to run", flush=True)
    attempts = {j["run_id"]: 0 for j in todo}
    running = {}
    queue = list(todo)
    while queue or running:
        while queue and len(running) < parallel:
            j = queue.pop(0)
            ex = EXEC[j["game"]]
            dev, thr = device or ex["device"], threads or ex["threads"]
            resume = has_ckpt(j["run_id"])
            cmd = [PY, os.path.join(REPO, "direction2", "run.py")] + j["args"] + \
                  ["--device", dev, "--threads", str(thr)] + (["--resume"] if resume else [])
            os.makedirs(os.path.join(RUNS, j["run_id"]), exist_ok=True)
            logf = open(os.path.join(RUNS, j["run_id"], "stdout.log"), "a")
            logf.write(f"\n===== {now()} start resume={resume}: {' '.join(cmd)}\n")
            logf.flush()
            env = dict(os.environ, OMP_NUM_THREADS=str(thr), MKL_NUM_THREADS=str(thr))
            p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=REPO, env=env)
            running[p.pid] = (p, j, logf, dev, thr, resume)
            attempts[j["run_id"]] += 1
            log_manifest(dict(j, event="running", phase=phase, time=now(), device=dev, threads=thr,
                              pid=p.pid, resume=resume))
        time.sleep(5)
        for pid, (p, j, logf, dev, thr, resume) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            logf.close()
            del running[pid]
            ok = rc == 0 and is_done(j["run_id"])
            log_manifest(dict(j, event="completed" if ok else "failed", phase=phase, time=now(),
                              device=dev, threads=thr, pid=pid, returncode=rc, resume=resume))
            if ok:
                latest = os.path.join(RUNS, j["run_id"], "checkpoints", "latest.pt")
                if os.path.exists(latest):  # identical to the final milestone checkpoint
                    os.remove(latest)
            elif attempts[j["run_id"]] <= retries:
                queue.append(j)
            print(f"[{now()}] {j['run_id']} rc={rc} {'OK' if ok else 'FAILED'} "
                  f"({sum(is_done(x['run_id']) for x in jobs)}/{len(jobs)} done)", flush=True)
    n_done = sum(is_done(j["run_id"]) for j in jobs)
    print(f"[{phase}] finished: {n_done}/{len(jobs)} complete", flush=True)
    return n_done == len(jobs)


def read_manifest():
    if not os.path.exists(MANIFEST):
        return []
    return list(csv.DictReader(open(MANIFEST)))


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def status():
    for ph in ["pttt_tuning", "pttt_report_baselines"]:
        jobs = phase_jobs(ph)
        print(ph, f"{sum(is_done(j['run_id']) for j in jobs)}/{len(jobs)} complete")
    rows = read_manifest()
    fails = [r for r in rows if r["event"] == "failed"]
    print("manifest rows:", len(rows), "failures logged:", len(fails))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--phase", nargs="+", default=[])
    ap.add_argument("--cell", default=None, help="r,eta1 selected on PTTT tuning")
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "status":
        return status()
    cell = tuple(float(x) for x in a.cell.split(",")) if a.cell else None
    for ph in a.phase:
        game = "classical_dark_hex" if ph == "dh3_transfer" else "classical_phantom_ttt"
        par = a.parallel or EXEC[game]["parallel"]
        if not run_phase(ph, cell, par, a.retries, a.device, a.threads):
            print(f"phase {ph} incomplete; stopping", flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
