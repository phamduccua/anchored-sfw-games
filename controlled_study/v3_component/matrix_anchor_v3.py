"""Attribution study (v3): matched controls that separate the parts of the SGFW update.

On an l2 ball the SGFW step (Algorithm 1) is, per player,

    theta_{k+1} = theta_k - gamma_{k+1} R u_k/||u_k|| - gamma_{k+1} (theta_k - c),
    u_k = m_hat_k / (sqrt(v_hat_k) + eps)        (Adam direction of the loss gradient)

i.e. (i) a NORMALIZED Adam step of length gamma R, (ii) a decoupled decay of weight gamma towards
the anchor c, (iii) a DECAYING step gamma_k, (iv) with gamma_k = 1/k an average of oracle outputs.
The methods below switch these parts on and off one at a time.  `AnchoredAdam` reproduces SGFW
exactly when normalize=True, decay="coupled", step = R * gamma_k (checked in check_equivalence()).

New methods (old ones are delegated unchanged to matrix_anchor.run):
    fw_nonorm   SGFW without normalization: theta -= R g_k u_k + g_k (theta - c)      [anchor + decaying step]
                (no initial projection of theta_0: R is a step scale here, not a radius)
    fw_noanc    SGFW without anchor decay:  theta -= R g_k u_k/||u_k||                 [normalization + decaying step]
    adam_sched  Adam with the FW schedule:  theta -= lr g_k u_k                        [decaying step only]
    adamw_anc   AdamW with decoupled decay towards theta_0 (constant lr)               [anchor at theta_0, constant step]
    proj_adam   Adam + projection onto the l2 ball around 0 or theta_0                 [ball + Adam direction]
    adam_polyak Adam, evaluated at the uniform (or last-half) average of its iterates  [iterate averaging]
    fw_ma       SGFW with a moving anchor of period K (SGFW-MA)                        [moving anchor]
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch

# this folder, the v2 study (matrix_anchor) and the repository root (`optimizers`)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(os.path.dirname(_HERE), "v2_controlled"),
                os.path.dirname(os.path.dirname(_HERE))]
import matrix_anchor as M  # noqa: E402
from optimizers.frank_wolfe import StochasticFrankWolfe  # noqa: E402
from optimizers.lmo import L2Ball, _norm2  # noqa: E402
from optimizers.schedules import make_schedule  # noqa: E402

OLD = ("fw", "fw_avg", "fw_adam", "adam", "adamw", "adam_anc", "pgd", "adam_ent")
NEW = ("fw_nonorm", "fw_noanc", "adam_sched", "adamw_anc", "proj_adam", "adam_polyak", "fw_ma")


class AnchoredAdam(torch.optim.Optimizer):
    """theta <- theta - eta_k * dir_k - lam_k * (theta - c), one param_group per player.

    dir_k = u_k (Adam direction) or u_k/||u_k||_group;  eta_k = scale * s(k);
    lam_k = s(k) ("coupled", as in FW), lam*eta_k ("adamw": torch AdamW convention) or 0.
    s(k) = gamma_k of a FW schedule (harmonic, mlogm) or 1 ("const").  The step counter is shared.
    """

    def __init__(self, groups, scale, schedule="const", normalize=False, decay="none",
                 wd=0.0, centre="0", project_R=None, betas=(0.9, 0.999), eps=1e-5):
        super().__init__(groups, {})
        self.scale, self.normalize, self.decay, self.wd = float(scale), normalize, decay, float(wd)
        self.sched = None if schedule == "const" else make_schedule(schedule)
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.k = 0
        with torch.no_grad():
            for g in self.param_groups:
                for p in g["params"]:
                    self.state[p]["c"] = (p.detach().clone() if centre == "theta0"
                                          else torch.zeros_like(p))
            if project_R is not None and centre == "0":      # as SGFW: theta_0 into B(0,R)
                for g in self.param_groups:
                    L2Ball(project_R).project(g["params"])

    @torch.no_grad()
    def step(self):
        t = self.k + 1
        s = 1.0 if self.sched is None else float(self.sched(t))
        eta = self.scale * s
        lam = {"coupled": s, "adamw": self.wd * eta, "none": 0.0}[self.decay]
        for g in self.param_groups:
            ps = g["params"]
            dirs = []
            for p in ps:
                st, gr = self.state[p], p.grad
                if "m" not in st:
                    st["m"], st["v"] = torch.zeros_like(p), torch.zeros_like(p)
                st["m"].mul_(self.b1).add_(gr, alpha=1 - self.b1)
                st["v"].mul_(self.b2).addcmul_(gr, gr, value=1 - self.b2)
                dirs.append((st["m"] / (1 - self.b1 ** t)) /
                            ((st["v"] / (1 - self.b2 ** t)).sqrt() + self.eps))
            if self.normalize:
                n = _norm2(dirs)
                dirs = [d / n for d in dirs] if float(n) > 0 else [torch.zeros_like(d) for d in dirs]
            for p, d in zip(ps, dirs):
                c = self.state[p]["c"]
                if lam:
                    p.sub_(p - c, alpha=lam)                  # decay first (AdamW order)
                p.sub_(d, alpha=eta)
        self.k += 1


def _project(nets, theta0, centre, R):
    with torch.no_grad():
        for n, t0 in zip(nets, theta0):
            ps = list(n.parameters())
            c = [torch.zeros_like(p) for p in ps] if centre == "0" else t0
            d = math.sqrt(sum(float(((p - ci) ** 2).sum()) for p, ci in zip(ps, c)))
            if d > R:
                for p, ci in zip(ps, c):
                    p.copy_(ci + (p - ci) * (R / d))


def run(beta: float, gain: float, method: str, cfg: dict, seed: int,
        steps: int = 2000, log_every: int = 100) -> dict:
    if method in OLD:
        return M.run(beta, gain, method, cfg, seed, steps=steps, log_every=log_every)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    A = M.payoff(beta)
    At = torch.as_tensor(A, dtype=torch.float32)
    x0 = torch.as_tensor(np.random.default_rng(12345).standard_normal(M.D_IN) / math.sqrt(M.D_IN),
                         dtype=torch.float32)
    nets = [M.Policy(gain) for _ in range(2)]
    theta0 = [[p.detach().clone() for p in n.parameters()] for n in nets]
    groups = [{"params": list(n.parameters())} for n in nets]
    centre = cfg.get("centre", "0")

    if method == "fw_nonorm":
        # no initial projection: without normalization R is a step scale, not a radius
        # (projecting theta_0 onto B(0, R) with R <= 0.1 would collapse the network to ~0)
        opt = AnchoredAdam(groups, cfg["R"], cfg["schedule"], normalize=False, decay="coupled",
                           centre=centre, project_R=None)
    elif method == "fw_noanc":
        opt = AnchoredAdam(groups, cfg["R"], cfg["schedule"], normalize=True, decay="none")
    elif method == "adam_sched":
        opt = AnchoredAdam(groups, cfg["lr"], cfg["schedule"], normalize=False, decay="none")
    elif method == "adamw_anc":
        opt = AnchoredAdam(groups, cfg["lr"], "const", normalize=False, decay="adamw",
                           wd=cfg["wd"], centre="theta0")
    elif method in ("proj_adam", "adam_polyak"):
        opt = torch.optim.Adam(groups, lr=cfg["lr"], eps=1e-5)
        if method == "proj_adam":
            _project(nets, theta0, centre, cfg["R"])
    elif method == "fw_ma":
        opt = StochasticFrankWolfe(groups, lmo=L2Ball(cfg["R"]), schedule=make_schedule(cfg["schedule"]),
                                   center=True, adam=True, recenter=int(cfg["K"]))
    else:
        raise KeyError(method)

    avgs = {"uniform": [None, 0, 1], "tail": [None, 0, steps // 2 + 1]}   # [mean, count, start]

    def _as_nets(a):
        ev = [M.Policy(gain) for _ in range(2)]
        with torch.no_grad():
            for e, w in zip(ev, a):
                for p, q in zip(e.parameters(), w):
                    p.copy_(q)
        return ev

    def eval_nets(which="uniform"):
        if method == "adam_polyak" and avgs[which][0] is not None:
            return _as_nets(avgs[which][0])
        return nets

    def policies():
        with torch.no_grad():
            return [n(x0).double().numpy() for n in eval_nets()]

    curve, t_start = [], time.time()
    p_init = policies()
    nc0 = M.nashconv(p_init[0], p_init[1], A)
    diverged = False
    for k in range(1, steps + 1):
        pi = [n(x0) for n in nets]
        pn = [p.detach().double().numpy() for p in pi]
        if not all(np.all(np.isfinite(q)) for q in pn):
            diverged = True
            break
        pn = [np.clip(p, 0, None) / np.clip(p, 0, None).sum() for p in pn]
        a1 = rng.choice(3, size=M.B_SAMPLES, p=pn[0])
        a2 = rng.choice(3, size=M.B_SAMPLES, p=pn[1])
        e1 = torch.as_tensor(np.bincount(a1, minlength=3) / M.B_SAMPLES, dtype=torch.float32)
        e2 = torch.as_tensor(np.bincount(a2, minlength=3) / M.B_SAMPLES, dtype=torch.float32)
        loss = -(pi[0] @ At @ e2) + (e1 @ At @ pi[1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if method == "proj_adam":
            _project(nets, theta0, centre, cfg["R"])
        if method == "adam_polyak":
            for st in avgs.values():
                if k < st[2]:
                    continue
                st[1] += 1
                with torch.no_grad():
                    cur = [[p.detach().clone() for p in n.parameters()] for n in nets]
                    if st[0] is None:
                        st[0] = cur
                    else:
                        for a, c in zip(st[0], cur):
                            for x, y in zip(a, c):
                                x.add_(y - x, alpha=1.0 / st[1])
        if k % log_every == 0 or k == steps:
            p = policies()
            if not all(np.all(np.isfinite(q)) for q in p):
                diverged = True
                break
            curve.append((k, M.nashconv(p[0], p[1], A)))
    p = policies()
    nc = M.nashconv(p[0], p[1], A) if not diverged else float("nan")
    extra = {}
    if method == "adam_polyak" and not diverged:
        with torch.no_grad():
            pt = [n(x0).double().numpy() for n in eval_nets("tail")]
            pl = [n(x0).double().numpy() for n in nets]
        extra = dict(nashconv_tail=M.nashconv(pt[0], pt[1], A), nashconv_last=M.nashconv(pl[0], pl[1], A))
    dist0 = [float(torch.sqrt(sum(((q.detach() - t) ** 2).sum() for q, t in zip(n.parameters(), t0))))
             for n, t0 in zip(nets, theta0)]
    return dict(beta=beta, gain=gain, method=method, cfg=cfg, seed=seed, steps=steps,
                nashconv=nc, nashconv_init=nc0, policy=[q.tolist() for q in p],
                nash=M.nash(beta).tolist(), dist_theta0=dist0, curve=curve,
                diverged=diverged, time_s=time.time() - t_start, **extra)


def check_equivalence(seed=7, steps=300):
    """AnchoredAdam(normalize, coupled decay, R gamma_k) must reproduce fw_adam; and
    AnchoredAdam(adamw convention, centre 0) must reproduce torch AdamW."""
    out = {}
    for centre, sch in (("0", "harmonic"), ("theta0", "mlogm"), ("0", "mlogm")):
        cfg = dict(R=0.5, schedule=sch, centre=centre)
        a = M.run(2.0, 2.0, "fw_adam", cfg, seed, steps=steps)
        torch.manual_seed(seed)
        b = _run_custom(2.0, 2.0, cfg, seed, steps, "fwcopy")
        out["fw_adam %s %s" % (centre, sch)] = (a["nashconv"], b, abs(a["nashconv"] - b))
    cfg = dict(lr=1e-4, wd=10.0)
    a = M.run(2.0, 2.0, "adamw", cfg, seed, steps=steps)
    b = _run_custom(2.0, 2.0, cfg, seed, steps, "adamwcopy")
    out["adamw"] = (a["nashconv"], b, abs(a["nashconv"] - b))
    return out


def _run_custom(beta, gain, cfg, seed, steps, kind):
    """Same loop as run(); optimizer = AnchoredAdam configured as SGFW or as torch AdamW."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    A = M.payoff(beta)
    At = torch.as_tensor(A, dtype=torch.float32)
    x0 = torch.as_tensor(np.random.default_rng(12345).standard_normal(M.D_IN) / math.sqrt(M.D_IN),
                         dtype=torch.float32)
    nets = [M.Policy(gain) for _ in range(2)]
    groups = [{"params": list(n.parameters())} for n in nets]
    if kind == "fwcopy":
        opt = AnchoredAdam(groups, cfg["R"], cfg["schedule"], normalize=True, decay="coupled",
                           centre=cfg["centre"], project_R=cfg["R"])
    else:
        opt = AnchoredAdam(groups, cfg["lr"], "const", decay="adamw", wd=cfg["wd"], centre="0")
    for k in range(1, steps + 1):
        pi = [n(x0) for n in nets]
        pn = [p.detach().double().numpy() for p in pi]
        pn = [np.clip(p, 0, None) / np.clip(p, 0, None).sum() for p in pn]
        a1 = rng.choice(3, size=M.B_SAMPLES, p=pn[0])
        a2 = rng.choice(3, size=M.B_SAMPLES, p=pn[1])
        e1 = torch.as_tensor(np.bincount(a1, minlength=3) / M.B_SAMPLES, dtype=torch.float32)
        e2 = torch.as_tensor(np.bincount(a2, minlength=3) / M.B_SAMPLES, dtype=torch.float32)
        loss = -(pi[0] @ At @ e2) + (e1 @ At @ pi[1])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = [n(x0).double().numpy() for n in nets]
    return M.nashconv(p[0], p[1], A)
