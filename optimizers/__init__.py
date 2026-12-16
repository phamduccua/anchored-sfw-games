"""Optimizers for the MARL experiments, one file per method, one factory.

The method:
    frank_wolfe.py   StochasticFrankWolfe  -- Hough (2026) (FW) with a stochastic F_hat
                     "fw_adam": same class, adam=True -- s_k = LMO(F_Adam), Adam
                     transforms the gradient before the oracle (extension)
    lmo.py           L2Ball / LinfBall / Simplex linear minimization oracles
    schedules.py     gamma_k: harmonic, power (inside the theorem); constant, mlogm
                     (ablations outside it)

Baselines -- the same ladder as `phase1/optimizers`, ported to torch:
    #  name       F-evals/iter  file               question it answers
    0  gda        1             gda.py             is any structure needed at all? (= SGD)
    0' pgd        1             gda.py             same set C as FW, but by projection
    1  ogda       1             ogda.py            is one (optimistic) evaluation enough?
    2  eg         2             extragradient.py   do two evaluations pay for themselves?
    -  la_gda     1             lookahead.py       is trajectory averaging alone enough?
    -  adam       1             torch              the practitioner's default (MAPPO)
       oadam/eadam/la_adam: Adam-preconditioned OGDA / EG / Lookahead
    -  lion       1             lion.py            sign update = stochastic FW on L-inf (minimisation)
    -  muon       1             muon.py            orthogonalised update = FW on spectral ball
    -  nsgd       1             nsgd.py            normalisation alone (ablation of Prop. "ngd")

Every optimizer is driven the same way (`loss.backward(); opt.step()`), except
extragradient, which exposes `extrapolation()` and needs a second backward --
the training script checks `hasattr(opt, "extrapolation")`.  The honest cost
axis is therefore gradient evaluations, counted by the training script.
"""

from __future__ import annotations

from typing import Iterable

import torch

from .extragradient import Extragradient
from .frank_wolfe import StochasticFrankWolfe
from .gda import GDA
from .lion import Lion
from .lmo import LMO, L2Ball, LinfBall, Simplex, SpectralBall, make_lmo
from .lookahead import Lookahead
from .muon import Muon
from .nsgd import NSGD
from .ogda import OGDA
from .schedules import Constant, Harmonic, MLogM, Power, Schedule, make_schedule

__all__ = [
    "StochasticFrankWolfe", "LMO", "L2Ball", "LinfBall", "SpectralBall", "Simplex",
    "make_lmo", "Lion", "Muon", "NSGD",
    "Schedule", "Harmonic", "Power", "Constant", "MLogM", "make_schedule",
    "GDA", "OGDA", "Extragradient", "Lookahead", "make_optimizer", "OPTIMIZERS",
    "FW_FAMILY", "n_grad_evals",
]

OPTIMIZERS = ("fw", "fw_adam", "gda", "pgd", "ogda", "eg", "la_gda",
              "adam", "adamw", "oadam", "eadam", "la_adam", "lion", "muon", "nsgd")
FW_FAMILY = ("fw", "fw_adam")


def make_optimizer(name: str, params: Iterable, *, lr: float = 3e-4,
                   radius: float = 10.0, lmo: str = "l2",
                   schedule: str = "harmonic", eta1: float = 1.0,
                   alpha: float = 0.5001, k0: float = 0.0,
                   project_init: bool = True, la_k: int = 5,
                   la_alpha: float = 0.5, fw_momentum: float = 0.0,
                   adam_betas=(0.9, 0.999), adam_eps: float = 1e-5,
                   center: bool = False, rho_pow: float = 0.0,
                   recenter: int = 0, weight_decay: float = 0.0):
    """Build any optimizer of `OPTIMIZERS` from one set of flags.

    `params` may be param_group dicts; for "fw", "fw_adam" and "pgd" each group
    is one block of the product constraint set C = prod_g {||theta_g|| <= radius}.
    """
    params = list(params)
    if name in FW_FAMILY:
        kw = {"eta1": eta1}
        if schedule in ("harmonic", "power"):
            kw["k0"] = k0
        if schedule == "power":
            kw["alpha"] = alpha
        return StochasticFrankWolfe(params, lmo=make_lmo(lmo, radius),
                                    schedule=make_schedule(schedule, **kw),
                                    project_init=project_init,
                                    momentum=fw_momentum,
                                    adam=(name == "fw_adam"),
                                    betas=adam_betas, eps=adam_eps,
                                    center=center, rho_pow=rho_pow,
                                    recenter=recenter)
    if name == "gda":
        return GDA(params, lr=lr)
    if name == "pgd":
        return GDA(params, lr=lr, lmo=make_lmo(lmo, radius), project_init=project_init)
    if name == "ogda":
        return OGDA(params, lr=lr)
    if name == "oadam":
        return OGDA(params, lr=lr, adam=True, betas=adam_betas, eps=adam_eps)
    if name == "eg":
        return Extragradient(params, lr=lr)
    if name == "eadam":
        return Extragradient(params, lr=lr, adam=True, betas=adam_betas, eps=adam_eps)
    if name == "la_gda":
        return Lookahead(GDA(params, lr=lr), k=la_k, alpha=la_alpha)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, betas=adam_betas, eps=adam_eps)
    if name == "adamw":      # decoupled weight decay pulls theta towards 0, like a ball at 0
        return torch.optim.AdamW(params, lr=lr, betas=adam_betas, eps=adam_eps,
                                 weight_decay=weight_decay)
    if name == "la_adam":
        return Lookahead(torch.optim.Adam(params, lr=lr, betas=adam_betas, eps=adam_eps),
                         k=la_k, alpha=la_alpha)
    if name == "lion":
        return Lion(params, lr=lr)
    if name == "muon":
        return Muon(params, lr=lr)
    if name == "nsgd":
        return NSGD(params, lr=lr)
    raise KeyError("unknown optimizer %r; have %s" % (name, list(OPTIMIZERS)))


def n_grad_evals(opt) -> int:
    """Gradient evaluations per optimizer step (the honest cost axis)."""
    return 2 if hasattr(opt, "extrapolation") else 1
