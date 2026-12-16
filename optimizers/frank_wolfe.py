"""Stochastic Frank-Wolfe VI optimizer (Hough 2026, eq. (FW), stochastic oracle).

Paper, deterministic:

    x_{k+1} = x_k + gamma_{k+1} (s_k - x_k),     s_k in beta(F(x_k)),   x_0 in C

MARL mapping (design note sections 2-12):

    x          = theta, the network parameters (one block per param_group)
    F(theta)   = -grad_theta J(theta)          (J = expected return, maximised)
    F_hat_k    = -g_hat_k                      (a stochastic policy gradient)

In PyTorch terms the training script minimises a loss L = -J_hat, so after
`loss.backward()` the tensor `p.grad` already IS F_hat_k.  No sign flip is done
here; the only contract is "call backward() on a quantity to MINIMISE".

One call to `step()` performs, for every param_group g (every block of C):

    Step 4   s_k     = LMO_{C_g}(F_hat_k)          e.g. -R F_hat / ||F_hat|| on the L2 ball
    Step 5   d_k     = s_k - theta_k
    Step 6   theta  <- theta_k + gamma_{k+1} d_k   (a convex combination: stays in C)

The iterate never leaves C, so no projection is ever needed AFTER x_0.  The
paper does require x_0 in C, and a network initialisation generally is not in a
small ball, so the constructor projects once (`project_init=True`).  Turn it off
and a theta_0 outside C is pulled into C geometrically -- ||theta_k|| is a
contraction towards C at rate prod(1 - gamma_j) -- but that is outside the paper.

Optional extension, OFF by default (`momentum=0` is exactly the paper):
  momentum = rho in (0, 1] feeds the LMO an averaged operator estimate
      D_k = (1 - rho) D_{k-1} + rho F_hat_k,      s_k = LMO(D_k)
  as in stochastic conditional gradient (Mokhtari, Hassani, Karbasi 2018).
  This is the "approximate / stochastic LMO" direction of design note sec. 20,
  NOT part of Hough (2026); no theorem here covers it.

Optional extension "FW-Adam", OFF by default (`adam=False` is exactly the paper):
  Adam transforms the stochastic gradient BEFORE the LMO; the FW update is kept.

      g_hat_k  = -F_hat_k                                  (= p.grad with a minus)
      m_k      = b1 m_{k-1} + (1 - b1) g_hat_k
      v_k      = b2 v_{k-1} + (1 - b2) g_hat_k^2
      m_hat_k  = m_k / (1 - b1^k),     v_hat_k = v_k / (1 - b2^k)
      g_Adam_k = m_hat_k / (sqrt(v_hat_k) + eps)
      F_Adam_k = -g_Adam_k
      s_k      = LMO_C(F_Adam_k)          L2 ball: s_k = R g_Adam_k / ||g_Adam_k||
      theta   <- theta_k + gamma_{k+1} (s_k - theta_k)

      g_hat -> Adam -> g_Adam -> F_Adam -> LMO -> s_k -> FW update

  The iterate still stays in C (a convex combination of points of C), so the
  method stays projection-free; only the oracle input changes.  Implemented on
  p.grad = F_hat directly: m of F_hat is -m of g_hat and v is sign-free, so the
  tensor fed to the LMO is F_Adam without any explicit sign flip.  NOT part of
  Hough (2026); no theorem here covers it.  With the Linf ball the LMO only sees
  sign(F_Adam) = sign(m_hat), so the preconditioner has no effect there -- use L2.
  `momentum` and `adam` are exclusive (Adam's b1 already is a momentum).
  In this mode the diagnostics fw_gap / gap_rel / grad_norm are still computed
  on the RAW F_hat_k (the operator of the VI, not the preconditioned one), and
  `cos_adam` = cos(F_hat_k, F_Adam_k) records how far Adam rotates the direction.

Optional extension "anchor", OFF by default (`center=False` is exactly the paper):
  the ball is centred at the initialisation instead of the origin,
      C_g = {theta : ||theta - theta_0|| <= R},   s_k = theta_0 + LMO_{B(0,R)}(D_k).
  C is still convex and compact, so the theorem still covers it, but the
  forgetting of Proposition "forget" now pulls theta_k towards theta_0, not
  towards 0: theta_k = theta_0 + sum_j w_j (s_j - theta_0) + P_k (theta_0 - theta_0).
  theta_0 is the centre, so it is in C and no initial projection is needed.

Optional "moving anchor" (`recenter = K > 0`, needs center=True, OFF by default):
  every K steps the centre jumps to the current iterate, c <- theta_k.  Each
  epoch of K steps is an inexact proximal / trust-region step of FW inside
  B(theta_{jK}, R); the gamma clock k is NOT reset.  This removes the locality
  of the fixed anchor (theta_k stays within ~R sqrt(gamma) of theta_0) at the
  price of leaving the compact-set setting of the theorem.

Optional "two time-scale" averaging (`rho_pow > 0`): the momentum weight decays,
      rho_k = min(1, momentum / k^rho_pow),
  so that rho_k -> 0 more slowly than gamma_k (e.g. gamma_k = 1/k, rho_k = k^-2/3,
  gamma_k / rho_k -> 0).  This is the condition under which D_k tracks F(theta_k)
  almost surely (cf. Chen & Mazumdar 2024, Lemma 5.1, constant-step version).
  rho_pow = 0 keeps the constant-rho extension above.

What is NOT here, on purpose:
  * no momentum, no variance reduction, no gradient clipping.  Only the direction
    of F_hat reaches the L2 oracle, so clipping by norm is a no-op anyway.
  * no weight decay: with an L2 ball, the step already shrinks theta by
    (1 - gamma) every iteration -- that IS the regulariser of this method.

Diagnostics (`self.last_info`, one entry per group plus the scalars):

  gamma      gamma_{k+1} actually used
  fw_gap     V_hat(theta_k) = <F_hat, theta_k> - min_{s in C} <F_hat, s>  >= 0
             (stochastic estimate of the Frank-Wolfe gap of Lemma 2.2; the
             theorem says the TRUE gap -> 0, the estimate has a noise floor)
  gap_rel    fw_gap / (R ||F_hat||) for the L2 ball: in [0, 2], scale free,
             = 1 - cos(theta, s)*||theta||/R
  theta_norm ||theta_{k+1}|| per group
  grad_norm  ||F_hat_k|| per group
  cos_ts     cosine between theta_k and s_k: 1 means theta already points at
             the LMO vertex
  cos_adam   (adam=True only) cosine between F_hat_k and F_Adam_k
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import torch
from torch.optim import Optimizer

from .lmo import LMO, _dot, _norm2
from .schedules import Schedule


class StochasticFrankWolfe(Optimizer):
    """Frank-Wolfe for monotone VIs, driven by a stochastic operator estimate.

    Args:
        params:    iterable of tensors or of param_group dicts.  Each group is
                   one block of C; a group dict may carry its own `lmo`.
        lmo:       default oracle (e.g. `L2Ball(R)`) for groups without one.
        schedule:  gamma_k, a `Schedule`.  One counter k is shared by all groups
                   (all players move on the same clock, as in the paper).
        project_init: project theta_0 onto C at construction (paper: x_0 in C).
        momentum:  rho of the averaged-operator extension (0 = paper).
        rho_pow:   rho_k = momentum / k^rho_pow (0 = constant rho).
        center:    centre every ball at theta_0 instead of 0 (extension).
        adam:      FW-Adam extension: LMO(F_Adam) instead of LMO(F_hat).
        betas, eps: Adam's (b1, b2) and epsilon, used only when adam=True.
    """

    def __init__(self, params: Iterable, lmo: LMO, schedule: Schedule,
                 project_init: bool = True, momentum: float = 0.0,
                 adam: bool = False, betas=(0.9, 0.999), eps: float = 1e-5,
                 center: bool = False, rho_pow: float = 0.0, recenter: int = 0):
        if recenter > 0 and not center:
            raise ValueError("recenter needs center=True")
        if not 0.0 <= momentum <= 1.0:
            raise ValueError("momentum must lie in [0, 1]")
        if adam and momentum > 0.0:
            raise ValueError("momentum and adam are exclusive")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError("betas must lie in [0, 1)")
        if rho_pow < 0.0:
            raise ValueError("rho_pow must be >= 0")
        defaults = dict(lmo=lmo)
        super().__init__(params, defaults)
        self.schedule = schedule
        self.momentum = float(momentum)
        self.adam = bool(adam)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.center = bool(center)
        self.rho_pow = float(rho_pow)
        self.recenter = int(recenter)
        self._prev: Dict[int, torch.Tensor] = {}
        self.k = 0
        self.last_info: Dict[str, float] = {}
        if self.center:                     # C_g = theta_0 + B(0, R): theta_0 in C
            with torch.no_grad():
                for g in self.param_groups:
                    for p in g["params"]:
                        self.state[p]["c"] = p.detach().clone()
        elif project_init:
            with torch.no_grad():
                for g in self.param_groups:
                    g["lmo"].project(g["params"])
        self.init_in_C = self.in_C()

    # ------------------------------------------------------------------ #
    def _rel(self, params: List[torch.Tensor]) -> List[torch.Tensor]:
        """theta - c (c = theta_0 with center=True, else 0)."""
        if not self.center:
            return list(params)
        return [p - self.state[p]["c"] for p in params]

    def in_C(self) -> bool:
        with torch.no_grad():
            return all(g["lmo"].contains(self._rel(g["params"]))
                       for g in self.param_groups)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        gamma = float(self.schedule(self.k + 1))           # gamma_{k+1}
        info: Dict[str, float] = {"gamma": gamma, "k": float(self.k + 1)}
        gap_tot, gap_rel_acc, n_blocks = 0.0, 0.0, 0
        if self.recenter > 0 and self.k > 0 and self.k % self.recenter == 0:
            for g in self.param_groups:                     # moving anchor: c <- theta_k
                for p in g["params"]:
                    self.state[p]["c"].copy_(p)
        for gi, group in enumerate(self.param_groups):
            params: List[torch.Tensor] = group["params"]
            lmo: LMO = group["lmo"]
            # F_hat_k: missing grads are zero components of the operator
            grads = [p.grad if p.grad is not None else torch.zeros_like(p)
                     for p in params]
            if self.momentum > 0.0:                         # extension, see docstring
                rho = min(1.0, self.momentum / float(self.k + 1) ** self.rho_pow)
                avg = []
                for p, gr in zip(params, grads):
                    st = self.state[p]
                    if "D" not in st:
                        st["D"] = gr.detach().clone()
                    else:
                        st["D"].mul_(1.0 - rho).add_(gr, alpha=rho)
                    avg.append(st["D"])
                grads = avg

            # FW-Adam (extension, see docstring): the LMO gets F_Adam, while the
            # gap / grad_norm diagnostics below keep the raw operator F_hat
            dirs = grads
            if self.adam:
                b1, b2 = self.betas
                t = self.k + 1                              # shared clock, as gamma
                dirs = []
                for p, gr in zip(params, grads):
                    st = self.state[p]
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    st["m"].mul_(b1).add_(gr, alpha=1 - b1)          # = -m_k of g_hat
                    st["v"].mul_(b2).addcmul_(gr, gr, value=1 - b2)  # = v_k
                    mh = st["m"] / (1 - b1 ** t)
                    vh = st["v"] / (1 - b2 ** t)
                    dirs.append(mh / (vh.sqrt() + self.eps))         # = F_Adam_k
                fa = _norm2(dirs) * _norm2(grads)
                info["cos_adam/%d" % gi] = (float(_dot(dirs, grads) / fa)
                                            if float(fa) > 0 else float("nan"))

            # Step 4: s_k = argmin_{s in C} <F, s>,  F = F_hat (paper) or F_Adam
            # (centred ball: s_k = c + LMO_{B(0,R)}, all quantities relative to c)
            rel = self._rel(params)
            s = lmo(dirs, rel)

            # Frank-Wolfe gap estimate at theta_k (before the move)
            g_norm = float(_norm2(grads))
            gap = float(_dot(grads, rel) - lmo.support(grads))
            t_norm0 = float(_norm2(rel))
            s_norm = float(_norm2(s))
            cos_ts = (float(_dot(params, s)) / (t_norm0 * s_norm)
                      if t_norm0 > 0 and s_norm > 0 else float("nan"))

            # coherence of the oracle: cos(F_hat_k, F_hat_{k-1}).  Near 0 means
            # consecutive LMO vertices are ~orthogonal, so their gamma-average
            # shrinks: ||theta|| ~ R sqrt(gamma/2) for the power schedule.
            flat = torch.cat([gr.reshape(-1) for gr in dirs])
            prev = self._prev.get(gi)
            fn = float(flat.norm())
            info["cos_prev/%d" % gi] = (float(flat @ prev) / (fn * float(prev.norm()))
                                        if prev is not None and fn > 0
                                        and float(prev.norm()) > 0 else float("nan"))
            self._prev[gi] = flat.clone()

            # Steps 5-6: theta <- theta + gamma (s - theta)   (relative to c)
            for p, r, sp in zip(params, rel, s):
                p.add_(sp - r, alpha=gamma)

            info["grad_norm/%d" % gi] = g_norm
            info["theta_norm/%d" % gi] = float(_norm2(self._rel(params)))
            info["cos_ts/%d" % gi] = cos_ts
            info["fw_gap/%d" % gi] = gap
            gap_tot += gap
            denom = -float(lmo.support(grads))
            if denom > 0:
                gap_rel_acc += gap / denom
                n_blocks += 1

        info["fw_gap"] = gap_tot
        info["gap_rel"] = gap_rel_acc / max(n_blocks, 1)
        self.k += 1
        self.last_info = info
        return loss

    # ------------------------------------------------------------------ #
    def state_dict(self):
        sd = super().state_dict()
        sd["fw_k"] = self.k
        return sd

    def load_state_dict(self, state_dict):
        self.k = int(state_dict.pop("fw_k", 0))
        super().load_state_dict(state_dict)
