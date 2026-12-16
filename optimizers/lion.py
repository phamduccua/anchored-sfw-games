"""Baseline: Lion (Chen et al. 2023), applied simultaneously to every player.

    c_k     = b1 m_{k-1} + (1 - b1) g_k
    theta  <- theta - lr (sign(c_k) + wd theta)
    m_k     = b2 m_{k-1} + (1 - b2) g_k

With weight decay, Lion is stochastic Frank-Wolfe on an L-inf ball
(Sfyraki & Wang 2025) -- for MINIMISATION.  Here it is used the way a
practitioner would use it in a game: every player runs Lion on its own loss.
`p.grad` is the gradient of the loss to minimise (= F_hat in the VI notation).
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer


class Lion(Optimizer):
    def __init__(self, params, lr: float = 1e-4, betas=(0.9, 0.99), weight_decay: float = 0.0):
        if lr <= 0:
            raise ValueError("lr must be > 0")
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                c = m.mul(b1).add(p.grad, alpha=1 - b1)
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(torch.sign(c), alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss
