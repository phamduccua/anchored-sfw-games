"""Shared helpers for direction 2 (game ids, seeding, hashing, process stats)."""

import hashlib
import io
import os
import random
import resource
import subprocess

import numpy as np
import torch

OPENSPIEL_GAMES = {
    "classical_phantom_ttt": "phantom_ttt(obstype=reveal-nothing)",
    "classical_dark_hex": "dark_hex(gameversion=cdh,board_size=3,obstype=reveal-nothing)",
    "kuhn_poker": "kuhn_poker(players=2)",
    "leduc_poker": "leduc_poker(players=2)",
}

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed):
    """Identical to main.set_seed of the reference repo."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)


def rng_state():
    st = dict(python=random.getstate(), numpy=np.random.get_state(),
              torch=torch.get_rng_state())
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in st["cuda"]])


def state_dict_hash(sd):
    """SHA-256 of a state dict's tensor bytes (keys sorted, float32 CPU)."""
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def flat_norm(tensors):
    return torch.sqrt(sum((t.detach().double() ** 2).sum() for t in tensors)).item()


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def peak_vram_gb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    return 0.0


def git_commit():
    try:
        out = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"]).decode().strip()
        dirty = subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "--", "direction2"]).decode().strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
