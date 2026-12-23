"""Controlled anchor study on a one-parameter family of rock-paper-scissors games.

    A_beta = [[ 0, -1,  beta],
              [ 1,  0, -1  ],
              [-beta, 1,  0]]          (beta = 2 is the biased RPS of the main study)

A_beta is skew-symmetric, the game is symmetric zero-sum, and its unique equilibrium is
p*(beta) = (1, beta, 1) / (beta + 2) for both players: beta = 1 is uniform play, and the
equilibrium moves away from uniform play as beta grows.  Uniform play is the policy of a
network whose last layer is zero, so the origin of the weight space "encodes" uniform play.

Each player is a 2-layer tanh MLP (64 units, orthogonal init, last-layer gain `gain`) applied
to a fixed input.  The stochastic operator is the exact gradient of the expected payoff against
B sampled opponent actions (unbiased, as the sampled deals of poker.py).  NashConv is exact:
    NashConv(pi1, pi2) = max_i (A pi2)_i - min_j (pi1^T A)_j.

Methods (all on the same operator):
    fw        FW-Hough: raw operator -> LMO of an l2 ball (centre 0 or theta_0)
    fw_avg    SGFW with two-time-scale averaging rho_k = k^-2/3 (the member covered by theory)
    fw_adam   SGFW with the Adam preconditioner (main member of the study)
    adam      Adam
    adamw     AdamW, decoupled decay towards the origin (= towards uniform play)
    adam_anc  Adam + (lam/2)||theta - theta_0||^2   (explicit anchor at the initialization)
    pgd       SGD + projection onto the same l2 ball as FW (centre 0 or theta_0)
    adam_ent  Adam + alpha * sum pi log pi            (entropy pull towards uniform play, MMD-type)

Usage: python matrix_anchor.py --beta 2 --gain 2 --method fw_adam --seed 1 --cfg '{"R":5,...}'
Library use: run(beta, gain, method, cfg, seed) -> dict.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

# this folder for the study modules, the repository root for the `optimizers` package
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]
from optimizers.frank_wolfe import StochasticFrankWolfe  # noqa: E402
from optimizers.lmo import L2Ball  # noqa: E402
from optimizers.schedules import make_schedule  # noqa: E402

D_IN, HIDDEN, B_SAMPLES = 8, 64, 4


def payoff(beta: float) -> np.ndarray:
    return np.array([[0.0, -1.0, beta], [1.0, 0.0, -1.0], [-beta, 1.0, 0.0]])


def nash(beta: float) -> np.ndarray:
    return np.array([1.0, beta, 1.0]) / (beta + 2.0)


def nashconv(p1: np.ndarray, p2: np.ndarray, A: np.ndarray) -> float:
    return float(np.max(A @ p2) - np.min(p1 @ A))


class Policy(nn.Module):
    def __init__(self, gain: float):
        super().__init__()

        def init(l, s):
            nn.init.orthogonal_(l.weight, s)
            nn.init.zeros_(l.bias)
            return l
        self.net = nn.Sequential(init(nn.Linear(D_IN, HIDDEN), 2 ** 0.5), nn.Tanh(),
                                 init(nn.Linear(HIDDEN, HIDDEN), 2 ** 0.5), nn.Tanh(),
                                 init(nn.Linear(HIDDEN, 3), gain))

    def forward(self, x):
        return torch.softmax(self.net(x), -1)


def _flat(ps):
    return torch.cat([p.reshape(-1) for p in ps])


def run(beta: float, gain: float, method: str, cfg: dict, seed: int,
        steps: int = 3000, log_every: int = 100) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    A = payoff(beta)
    At = torch.as_tensor(A, dtype=torch.float32)
    x0 = torch.as_tensor(np.random.default_rng(12345).standard_normal(D_IN) / math.sqrt(D_IN),
                         dtype=torch.float32)                      # same input for all runs
    nets = [Policy(gain) for _ in range(2)]
    theta0 = [[p.detach().clone() for p in n.parameters()] for n in nets]
    groups = [{"params": list(n.parameters())} for n in nets]

    centre = cfg.get("centre", "0")
    if method in ("fw", "fw_avg", "fw_adam"):
        kw = dict(lmo=L2Ball(cfg["R"]), schedule=make_schedule(cfg["schedule"]),
                  center=(centre == "theta0"), project_init=True)
        if method == "fw_avg":
            kw.update(momentum=1.0, rho_pow=2.0 / 3.0)
        if method == "fw_adam":
            kw.update(adam=True)
        opt = StochasticFrankWolfe(groups, **kw)
    elif method in ("adam", "adam_anc", "adam_ent"):
        opt = torch.optim.Adam(groups, lr=cfg["lr"], eps=1e-5)
    elif method == "adamw":
        opt = torch.optim.AdamW(groups, lr=cfg["lr"], eps=1e-5, weight_decay=cfg["wd"])
    elif method == "pgd":
        opt = torch.optim.SGD(groups, lr=cfg["lr"])
        with torch.no_grad():                                      # theta_0 must lie in C
            for n, t0 in zip(nets, theta0):
                ps = list(n.parameters())
                c = [torch.zeros_like(p) for p in ps] if centre == "0" else t0
                d = math.sqrt(sum(float(((p - ci) ** 2).sum()) for p, ci in zip(ps, c)))
                if d > cfg["R"]:
                    for p, ci in zip(ps, c):
                        p.copy_(ci + (p - ci) * (cfg["R"] / d))
    else:
        raise KeyError(method)

    def policies():
        with torch.no_grad():
            return [n(x0).double().numpy() for n in nets]

    curve, t_start = [], time.time()
    p_init = policies()
    nc0 = nashconv(p_init[0], p_init[1], A)
    diverged = False
    for k in range(1, steps + 1):
        pi = [n(x0) for n in nets]
        pn = [p.detach().double().numpy() for p in pi]
        if not all(np.all(np.isfinite(q)) for q in pn):
            diverged = True
            break
        pn = [np.clip(p, 0, None) / np.clip(p, 0, None).sum() for p in pn]
        a1 = rng.choice(3, size=B_SAMPLES, p=pn[0])
        a2 = rng.choice(3, size=B_SAMPLES, p=pn[1])
        e1 = torch.as_tensor(np.bincount(a1, minlength=3) / B_SAMPLES, dtype=torch.float32)
        e2 = torch.as_tensor(np.bincount(a2, minlength=3) / B_SAMPLES, dtype=torch.float32)
        loss = -(pi[0] @ At @ e2) + (e1 @ At @ pi[1])          # player 2 minimises pi1^T A pi2
        if method == "adam_anc":
            for n, t0 in zip(nets, theta0):
                loss = loss + 0.5 * cfg["lam"] * sum(((p - q) ** 2).sum()
                                                     for p, q in zip(n.parameters(), t0))
        if method == "adam_ent":
            for p in pi:
                loss = loss + cfg["alpha"] * (p * p.clamp_min(1e-12).log()).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if method == "pgd":
            with torch.no_grad():
                for n, t0 in zip(nets, theta0):
                    ps = list(n.parameters())
                    c = [torch.zeros_like(p) for p in ps] if centre == "0" else t0
                    d = math.sqrt(sum(float(((p - ci) ** 2).sum()) for p, ci in zip(ps, c)))
                    if d > cfg["R"]:
                        for p, ci in zip(ps, c):
                            p.copy_(ci + (p - ci) * (cfg["R"] / d))
        if k % log_every == 0 or k == steps:
            p = policies()
            if not all(np.all(np.isfinite(q)) for q in p):
                diverged = True
                break
            curve.append((k, nashconv(p[0], p[1], A)))
    p = policies()
    nc = nashconv(p[0], p[1], A) if not diverged else float("nan")
    dist0 = [float(torch.sqrt(sum(((q.detach() - t) ** 2).sum() for q, t in zip(n.parameters(), t0))))
             for n, t0 in zip(nets, theta0)]
    norm = [float(_flat([p.detach() for p in n.parameters()]).norm()) for n in nets]
    return dict(beta=beta, gain=gain, method=method, cfg=cfg, seed=seed, steps=steps,
                nashconv=nc, nashconv_init=nc0, policy=[q.tolist() for q in p],
                nash=nash(beta).tolist(), dist_theta0=dist0, theta_norm=norm,
                curve=curve, diverged=diverged, time_s=time.time() - t_start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gain", type=float, default=2.0)
    ap.add_argument("--method", default="fw_adam")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--cfg", default='{"R": 5, "schedule": "harmonic", "centre": "0"}')
    a = ap.parse_args()
    r = run(a.beta, a.gain, a.method, json.loads(a.cfg), a.seed, a.steps)
    print(json.dumps({k: v for k, v in r.items() if k != "curve"}))
