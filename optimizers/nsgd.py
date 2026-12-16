"""Ablation baseline: normalised SGD per player (Hazan, Levy & Shalev-Shwartz 2015).

    theta_g <- theta_g - lr * F_hat_g / ||F_hat_g||        (one norm per param_group)

Proposition "ngd" of the paper: FW on an L2 ball is exactly this step plus
decoupled weight decay with coefficient gamma_k and step length gamma_k R.  NSGD
without decay therefore isolates the NORMALISATION; FW with a constant gamma
(schedule "constant") is NSGD + weight decay at a constant rate.  Together they
separate what the averaging / vanishing schedule of Hough's scheme contributes.
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer

from .lmo import _norm2


class NSGD(Optimizer):
    def __init__(self, params, lr: float = 0.01):
        if lr <= 0:
            raise ValueError("lr must be > 0")
        super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            n = float(_norm2([p.grad for p in ps]))
            if n == 0.0:
                continue
            for p in ps:
                p.add_(p.grad, alpha=-g["lr"] / n)
        return loss
