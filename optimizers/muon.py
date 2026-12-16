"""Baseline: Muon (Jordan et al. 2024), applied simultaneously to every player.

For every 2-D weight W:
    m_k     = mu m_{k-1} + g_k                     (Nesterov: u = g_k + mu m_k)
    O_k     = NewtonSchulz5(u)  ~  U V^T of u        (orthogonalised update)
    W      <- W - lr * sqrt(max(1, rows/cols)) * O_k
Non-matrix parameters (biases) are updated by Adam, as in the reference
implementation.  With weight decay, Muon is stochastic Frank-Wolfe on a
spectral-norm ball (Sfyraki & Wang 2025; Pethick et al. 2025) -- for
MINIMISATION; here every player runs it on its own loss.
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer


def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz iteration of the reference Muon implementation."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + eps)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if tr else X


class Muon(Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 nesterov: bool = True, adam_lr: float = 3e-4,
                 adam_betas=(0.9, 0.999), adam_eps: float = 1e-8):
        if lr <= 0:
            raise ValueError("lr must be > 0")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      adam_lr=adam_lr, adam_betas=adam_betas,
                                      adam_eps=adam_eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                gr = p.grad
                if p.dim() >= 2:
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                    m = st["m"]
                    m.mul_(g["momentum"]).add_(gr)
                    u = gr.add(m, alpha=g["momentum"]) if g["nesterov"] else m
                    u2 = u.reshape(u.shape[0], -1)
                    O = newton_schulz5(u2).reshape(p.shape)
                    scale = max(1.0, u2.shape[0] / u2.shape[1]) ** 0.5
                    p.add_(O, alpha=-g["lr"] * scale)
                else:                                   # Adam for vectors
                    b1, b2 = g["adam_betas"]
                    if "t" not in st:
                        st["t"] = 0
                        st["ma"] = torch.zeros_like(p)
                        st["va"] = torch.zeros_like(p)
                    st["t"] += 1
                    st["ma"].mul_(b1).add_(gr, alpha=1 - b1)
                    st["va"].mul_(b2).addcmul_(gr, gr, value=1 - b2)
                    mh = st["ma"] / (1 - b1 ** st["t"])
                    vh = st["va"] / (1 - b2 ** st["t"])
                    p.addcdiv_(mh, vh.sqrt().add_(g["adam_eps"]), value=-g["adam_lr"])
        return loss
