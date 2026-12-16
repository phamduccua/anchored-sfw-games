"""Exact exploitability of saved actors, decoupled from training.

Uses the reference adapter algorithms.eas_exploitability.compute_exploitability
unchanged (same infostate rows, legality mask, masking and softmax); the only
addition is that the actor forward pass runs on the GPU (inputs moved to the
device, logits moved back to CPU).

Metric definitions (reference repo): exploitability = (expl0 + expl1) / 2,
NashConv = expl0 + expl1 = 2 * exploitability.

Results are cached by the SHA-256 of the actor weights, so an actor that is
bit-identical to one already evaluated (e.g. the shared step-0 initialisation of
the three PPO branches of one seed) is evaluated only once.

Modes:
  python direction2/evaluate.py --game G --ckpt PATH [PATH ...]   # evaluate given files
  python direction2/evaluate.py --game G --watch RUNS_DIR          # evaluator service
"""

import argparse
import glob
import json
import os
import sys
import time

_ap = argparse.ArgumentParser()
_ap.add_argument("--threads", type=int, default=8)
_known, _ = _ap.parse_known_args()
os.environ.setdefault("OMP_NUM_THREADS", str(_known.threads))
os.environ.setdefault("MKL_NUM_THREADS", str(_known.threads))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.eas_exploitability import build_traverser, compute_exploitability  # noqa: E402
from algorithms.ppo.ppo import PPOAgent  # noqa: E402
from direction2 import common  # noqa: E402

_TRAVERSERS = {}


def get_traverser(game):
    if game not in _TRAVERSERS:
        t0 = time.time()
        _TRAVERSERS[game] = build_traverser(game)
        _TRAVERSERS[game + "__build_s"] = time.time() - t0
    return _TRAVERSERS[game]


class OnDevice(torch.nn.Module):
    def __init__(self, actor, device):
        super().__init__()
        self.actor = actor
        self.device = device

    def forward(self, x):
        return self.actor(x.to(self.device)).cpu()


def evaluate_actor(actor, traverser, game, device=None):
    if device is None:
        device = next(actor.parameters()).device
    was_training = actor.training
    actor.eval()
    t0 = time.time()
    model = OnDevice(actor, device)
    ev0, expl0, expl1 = compute_exploitability(model, model, traverser=traverser, batch_size=400_000,
                                               action_selection=["sto", "sto"], game_name=game)
    actor.train(was_training)
    return dict(ev0=float(ev0), expl0=float(expl0), expl1=float(expl1),
                nashconv=float(expl0 + expl1), exploitability=float((expl0 + expl1) / 2),
                eval_s=time.time() - t0)


def actor_from_state(sd, game, device):
    import pyspiel
    g = pyspiel.load_game(common.OPENSPIEL_GAMES[game])
    net = PPOAgent(g.num_distinct_actions(), g.information_state_tensor_shape(), device).to(device)
    net.actor.load_state_dict(sd)
    return net.actor


def result_path(ckpt):
    run_dir = os.path.dirname(os.path.dirname(ckpt))
    name = os.path.basename(ckpt).replace(".pt", "")
    return os.path.join(run_dir, "evals", name + ".json")


def eval_checkpoint(ckpt, game, device, cache_dir):
    t_load = time.time()
    os.makedirs(cache_dir, exist_ok=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["actor"]
    h = common.state_dict_hash(sd)
    cache = os.path.join(cache_dir, h + ".json")
    if os.path.exists(cache):
        with open(cache) as f:
            res = json.load(f)
        res["cache_hit"] = True
    elif not try_lock(cache + ".lock"):
        # another evaluator is computing this exact actor: wait for its result
        while not os.path.exists(cache):
            time.sleep(5)
        with open(cache) as f:
            res = json.load(f)
        res["cache_hit"] = True
    else:
        trav = get_traverser(game)
        actor = actor_from_state(sd, game, device)
        res = evaluate_actor(actor, trav, game, device)
        res["cache_hit"] = False
        res["actor_hash"] = h
        res["evaluated_from"] = os.path.abspath(ckpt)
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache + ".tmp", "w") as f:
            json.dump(res, f, indent=2)
        os.replace(cache + ".tmp", cache)
        if os.path.exists(cache + ".lock"):  # lock may have been cleared by another launcher
            os.remove(cache + ".lock")
    res = dict(res)
    res.update(checkpoint=os.path.abspath(ckpt), run_id=ck.get("run_id"), milestone=ck.get("milestone", 0),
               kind=ck.get("kind", "milestone"), counters=ck.get("counters"), game=game,
               traverser_build_s=_TRAVERSERS.get(game + "__build_s"), wall_s=time.time() - t_load,
               peak_ram_gb=common.peak_rss_gb(), evaluator_pid=os.getpid())
    out = result_path(ckpt)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=2)
    os.replace(out + ".tmp", out)
    return res


def try_lock(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def pending(runs_dir, game):
    out = []
    for ck in sorted(glob.glob(os.path.join(runs_dir, "*", "checkpoints", "*.pt"))):
        if os.path.basename(ck) == "latest.pt" or ck.endswith(".tmp"):
            continue
        prefixes = (game, {"classical_phantom_ttt": "pttt__", "classical_dark_hex": "dh3__"}.get(game, game))
        if not os.path.basename(os.path.dirname(os.path.dirname(ck))).startswith(prefixes):
            continue
        if not os.path.exists(result_path(ck)):
            out.append(ck)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--watch", default=None)
    ap.add_argument("--idle-exit", type=float, default=None, help="exit after this many idle seconds")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache-dir", default=os.path.join(common.REPO, "direction2_gpu", "eval_cache"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    for ck in a.ckpt:
        print(json.dumps(eval_checkpoint(ck, a.game, device, a.cache_dir)), flush=True)
    if a.watch:
        idle_since = time.time()
        while True:
            todo = pending(a.watch, a.game)
            did = False
            for ck in todo:
                lock = result_path(ck) + ".lock"
                os.makedirs(os.path.dirname(lock), exist_ok=True)
                if not try_lock(lock):
                    continue
                try:
                    print(json.dumps(eval_checkpoint(ck, a.game, device, a.cache_dir)), flush=True)
                finally:
                    if os.path.exists(lock):  # lock may have been cleared by another launcher
                        os.remove(lock)
                did = True
                break
            if did:
                idle_since = time.time()
            else:
                if a.idle_exit is not None and time.time() - idle_since > a.idle_exit:
                    break
                time.sleep(10)


if __name__ == "__main__":
    main()
