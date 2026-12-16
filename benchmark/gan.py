"""GAN training as a two-player game with a swappable optimizer (generator + discriminator).

The two networks are the two players of the VI: theta = (theta_G, theta_D),
    F_hat = (grad_G L_G, grad_D L_D)        (non-saturating GAN losses, one minibatch)
and ONE optimizer moves both, simultaneously, exactly as the actors in mappo.py:
each network is one param_group, i.e. one block of C = C_G x C_D for the FW family.

Datasets
    ring8    8 Gaussians on a circle of radius 2, std 0.02        (MLP players)
    grid25   25 Gaussians on a 5x5 grid, spacing 2, std 0.05      (MLP players)
    mnist, fashion   28x28 images                                 (DCGAN players)

Metrics (summary.json, higher-is-better copies prefixed neg_ where needed)
    2-D:     modes = number of mixture components that receive >= 1% of the
             samples within 3 std ("covered"); hq = fraction of samples within
             3 std of some component (Srivastava et al. 2017; Metz et al. 2017)
    images:  fd = Frechet distance between real and generated samples in the
             penultimate-layer features of a classifier trained on the same
             dataset (cached in results/experiments/clf_<dataset>.pt); modes = number of
             classes predicted for >= 1% of the samples; kl_u = KL(predicted
             label histogram || uniform).
    balance (end of run; the GAN analogue of NashConv, Grnarova et al. 2019):
             M(G, D) = E log sigmoid(D(x)) + E log(1 - sigmoid(D(G(z))))  (zero-sum value)
             dg   = max_D' M(G, D') - min_G' M(G', D)   duality gap, >= 0, = 0 at equilibrium;
                    D' and G' are best responses trained for `dg_steps` Adam steps from the
                    final D and G (warm start), the other player frozen
             dg_d = max_D' M(G, D') - M(G, D)   how far D is from a best response
             dg_g = M(G, D) - min_G' M(G', D)   how far G is from a best response
             d_real, d_fake = mean sigmoid(D) on real / generated samples (both 1/2 at the
             equilibrium; d_real >> d_fake = the discriminator dominates)
    The final G and D are saved to model.pt.

    python gan.py --dataset ring8 --optimizer adam --lr 1e-4
    python gan.py --dataset mnist --optimizer fw --lmo l2 --radius 50 --schedule mlogm
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
# benchmark/ for the sibling modules, the repository root for the `optimizers` package
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from optimizers import FW_FAMILY, make_optimizer  # noqa: E402

TOY = ("ring8", "grid25")


@dataclass
class Args:
    exp_name: str = "gan"
    run_name: Optional[str] = None
    seed: int = 1
    out_dir: str = "results/runs"
    num_threads: int = 1
    cuda: bool = True                          # used for image datasets only
    data_dir: str = os.path.join(HERE, "data")

    dataset: str = "ring8"
    steps: int = 20000
    batch: int = 256
    z_dim: int = 64
    eval_every: int = 1000
    eval_samples: int = 2500

    optimizer: str = "adam"
    lr: float = 1e-4
    max_grad_norm: float = 0.0
    radius: float = 20.0
    lmo: str = "l2"
    schedule: str = "mlogm"
    eta1: float = 1.0
    alpha: float = 0.5001
    k0: float = 0.0
    project_init: bool = True
    fw_momentum: float = 0.0
    fw_rho_pow: float = 0.0
    fw_center: bool = False
    fw_recenter: int = 0                       # >0: move the FW anchor to theta every N steps
    adam_beta1: float = 0.5                    # the usual GAN choice
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    dg_steps: int = 1000                       # best-response steps per player for `dg` (0 = off)
    dg_lr: float = 0.0                         # 0 = 1e-3 (2-D) / 2e-4 (images)
    # dynamics over time (off by default; the main GAN runs of run_experiments.py switch them on)
    log_every: int = 0                         # >0: mean lg, ld every N steps -> loss.csv
    bal_every: int = 0                         # >0: balance every N steps -> balance.csv
    bal_dg_steps: int = 200                    # best-response steps of the periodic dg
    bal_tau: float = 0.5                       # "balanced" = dg < bal_tau


# --------------------------------------------------------------------------- #
def toy_centers(name: str) -> np.ndarray:
    if name == "ring8":
        t = np.arange(8) * 2 * np.pi / 8
        return 2.0 * np.stack([np.cos(t), np.sin(t)], 1)
    g = np.arange(-2, 3) * 2.0
    return np.array([[x, y] for x in g for y in g], dtype=np.float64)


TOY_STD = {"ring8": 0.02, "grid25": 0.05}


def toy_sample(name: str, n: int, rng: np.random.Generator) -> torch.Tensor:
    c = toy_centers(name)
    idx = rng.integers(0, len(c), n)
    return torch.as_tensor(c[idx] + TOY_STD[name] * rng.standard_normal((n, 2)),
                           dtype=torch.float32)


def toy_metrics(name: str, x: np.ndarray) -> dict:
    c = toy_centers(name)
    d = np.sqrt(((x[:, None, :] - c[None]) ** 2).sum(-1))
    near = d.min(1) <= 3 * TOY_STD[name]
    lab = d.argmin(1)
    counts = np.bincount(lab[near], minlength=len(c))
    return {"modes": int((counts >= 0.01 * len(x)).sum()), "hq": float(near.mean()),
            "n_modes_total": len(c)}


class MLPG(nn.Module):
    def __init__(self, z, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))

    def forward(self, z):
        return self.net(z)


class MLPD(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ConvG(nn.Module):
    def __init__(self, z, ch=64):
        super().__init__()
        self.fc = nn.Linear(z, 2 * ch * 7 * 7)
        self.net = nn.Sequential(
            nn.BatchNorm2d(2 * ch), nn.ReLU(),
            nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.ConvTranspose2d(ch, 1, 4, 2, 1), nn.Tanh())
        self.ch = ch

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 2 * self.ch, 7, 7))


class ConvD(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(ch, 2 * ch, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Linear(2 * ch * 7 * 7, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Classifier(nn.Module):
    """Small CNN; its 128-d penultimate layer is the feature space of `fd`."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        h = self.f(x)
        return self.head(h), h


def image_data(name: str, root: str) -> torch.Tensor:
    import torchvision
    cls = {"mnist": torchvision.datasets.MNIST,
           "fashion": torchvision.datasets.FashionMNIST}[name]
    ds = cls(root, train=True, download=True)
    x = ds.data.float().div(127.5).sub(1.0).unsqueeze(1)          # [-1, 1]
    return x, ds.targets.clone()


def get_classifier(name: str, x: torch.Tensor, y: torch.Tensor, device) -> Classifier:
    path = os.path.join(HERE, "results", "experiments", "clf_%s.pt" % name)
    clf = Classifier().to(device)
    if os.path.exists(path):
        clf.load_state_dict(torch.load(path, map_location=device))
        return clf.eval()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    for ep in range(3):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 256):
            b = perm[i:i + 256]
            loss = Fn.cross_entropy(clf(x[b].to(device))[0], y[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(clf.state_dict(), path)
    return clf.eval()


@torch.no_grad()
def feats(clf, x, device, bs=500):
    hs, ps = [], []
    for i in range(0, len(x), bs):
        lo, h = clf(x[i:i + bs].to(device))
        hs.append(h.double().cpu())
        ps.append(lo.argmax(-1).cpu())
    return torch.cat(hs).numpy(), torch.cat(ps).numpy()


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    cs = cs.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs))


# --------------------------------------------------------------------------- #
def main(args: Args) -> dict:
    run_name = args.run_name or "%s__%s__%s__s%d" % (args.dataset, args.exp_name,
                                                    args.optimizer, args.seed)
    out = os.path.join(args.out_dir, run_name)
    os.makedirs(out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    rng = np.random.default_rng(args.seed)
    toy = args.dataset in TOY
    device = torch.device("cuda" if (not toy and args.cuda and torch.cuda.is_available())
                          else "cpu")

    if toy:
        G, D = MLPG(args.z_dim).to(device), MLPD().to(device)
    else:
        G, D = ConvG(args.z_dim).to(device), ConvD().to(device)
        X, Y = image_data(args.dataset, args.data_dir)
        clf = get_classifier(args.dataset, X, Y, device)
        ref_idx = torch.as_tensor(np.random.default_rng(0).choice(len(X), args.eval_samples,
                                                                  replace=False))
        real_f, _ = feats(clf, X[ref_idx], device)
        Xd = X.to(device)

    groups = [{"params": list(G.parameters())}, {"params": list(D.parameters())}]
    opt = make_optimizer(
        args.optimizer, groups, lr=args.lr, radius=args.radius, lmo=args.lmo,
        schedule=args.schedule, eta1=args.eta1, alpha=args.alpha, k0=args.k0,
        project_init=args.project_init, fw_momentum=args.fw_momentum,
        adam_betas=(args.adam_beta1, args.adam_beta2), adam_eps=args.adam_eps,
        center=args.fw_center, rho_pow=args.fw_rho_pow,
        recenter=args.fw_recenter)
    is_fw = args.optimizer in FW_FAMILY

    def batch_real():
        if toy:
            return toy_sample(args.dataset, args.batch, rng).to(device)
        idx = torch.as_tensor(rng.integers(0, len(Xd), args.batch), device=device)
        return Xd[idx]

    def losses(xr, z):
        """Non-saturating GAN: L_D = softplus(-D(x)) + softplus(D(G(z))),
        L_G = softplus(-D(G(z))).  Each loss is differentiated only w.r.t. its
        own player, so sum of the two backward passes = the simultaneous F_hat."""
        xf = G(z)
        ld = Fn.softplus(-D(xr)).mean() + Fn.softplus(D(xf.detach())).mean()
        lg = Fn.softplus(-D(xf)).mean()
        return lg, ld

    def operator(xr, z):
        opt.zero_grad()
        lg, ld = losses(xr, z)
        gG = torch.autograd.grad(lg, list(G.parameters()))
        gD = torch.autograd.grad(ld, list(D.parameters()))
        for p, g in zip(G.parameters(), gG):
            p.grad = g
        for p, g in zip(D.parameters(), gD):
            p.grad = g
        if args.max_grad_norm > 0 and not is_fw:
            for g_ in groups:
                nn.utils.clip_grad_norm_(g_["params"], args.max_grad_norm)
        return float(lg), float(ld)

    @torch.no_grad()
    def evaluate() -> dict:
        G.eval()
        z = torch.randn(args.eval_samples, args.z_dim, generator=torch.Generator().manual_seed(7)).to(device)
        x = G(z)
        G.train()
        if not torch.isfinite(x).all():
            return {"fd": float("nan"), "modes": 0, "hq": 0.0, "kl_u": float("nan")}
        if toy:
            return toy_metrics(args.dataset, x.cpu().double().numpy())
        f, pred = feats(clf, x, device)
        hist = np.bincount(pred, minlength=10) / len(pred)
        kl = float((hist[hist > 0] * np.log(hist[hist > 0] * 10)).sum())
        return {"fd": frechet(real_f, f), "modes": int((hist >= 0.01).sum()), "kl_u": kl}

    def duality_gap(steps: int, salt: int = 0) -> dict:
        """Best responses from the current players, the other frozen.  The training RNG
        streams (torch CPU/CUDA, numpy rng) and G's train/eval mode are left untouched, so
        calling it during training does not change the training trajectory."""
        cuda_dev = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_dev):
            try:
                return _duality_gap(steps, salt)
            finally:
                G.train()

    def _duality_gap(steps: int, salt: int) -> dict:
        import copy
        torch.manual_seed(50_000 + args.seed + salt)
        brng = np.random.default_rng(50_000 + args.seed + salt)
        n = args.eval_samples
        if toy:
            xr_ev = toy_sample(args.dataset, n, np.random.default_rng(11)).to(device)
        else:
            xr_ev = X[ref_idx].to(device)
        z_ev = torch.randn(n, args.z_dim, generator=torch.Generator().manual_seed(13)).to(device)

        def real_b():
            if toy:
                return toy_sample(args.dataset, args.batch, brng).to(device)
            return Xd[torch.as_tensor(brng.integers(0, len(Xd), args.batch), device=device)]

        @torch.no_grad()
        def value(G_, D_):
            G_.eval()
            xf = G_(z_ev)
            dr, df = D_(xr_ev), D_(xf)
            return (float(-(Fn.softplus(-dr).mean() + Fn.softplus(df).mean())),
                    float(torch.sigmoid(dr).mean()), float(torch.sigmoid(df).mean()))

        m0, d_real, d_fake = value(G, D)
        out_ = dict(m_value=m0, d_real=d_real, d_fake=d_fake)
        if steps <= 0 or not np.isfinite(m0):
            return out_
        lr = args.dg_lr or (1e-3 if toy else 2e-4)
        G.eval()
        D2 = copy.deepcopy(D)
        o = torch.optim.Adam(D2.parameters(), lr, betas=(0.5, 0.999))
        for _ in range(steps):
            with torch.no_grad():
                xf = G(torch.randn(args.batch, args.z_dim, device=device))
            loss = Fn.softplus(-D2(real_b())).mean() + Fn.softplus(D2(xf)).mean()
            o.zero_grad()
            loss.backward()
            o.step()
        G2 = copy.deepcopy(G)
        G2.train()
        for p in D.parameters():
            p.requires_grad_(False)
        o = torch.optim.Adam(G2.parameters(), lr, betas=(0.5, 0.999))
        for _ in range(steps):        # non-saturating surrogate, value is evaluated
            loss = Fn.softplus(-D(G2(torch.randn(args.batch, args.z_dim, device=device)))).mean()
            o.zero_grad()
            loss.backward()
            o.step()
        for p in D.parameters():
            p.requires_grad_(True)
        max_d = value(G, D2)[0]
        min_g = value(G2, D)[0]
        out_.update(dg=max_d - min_g, dg_d=max_d - m0, dg_g=m0 - min_g)
        return out_

    fields = ["step", "time_s", "lg", "ld", "gamma", "gap_rel", "cos_prev", "in_C",
              "modes", "hq", "fd", "kl_u"]
    fh = open(os.path.join(out, "log.csv"), "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
    wr.writeheader()
    fl = fb = None
    if args.log_every > 0:
        fl = open(os.path.join(out, "loss.csv"), "w", newline="")
        wl = csv.DictWriter(fl, fieldnames=["step", "lg", "ld"])
        wl.writeheader()
    if args.bal_every > 0:
        fb = open(os.path.join(out, "balance.csv"), "w", newline="")
        wb = csv.DictWriter(fb, fieldnames=["step", "lg", "ld", "m_value", "d_real", "d_fake",
                                            "dg", "dg_d", "dg_g"], extrasaction="ignore")
        wb.writeheader()
    t0 = time.time()
    lg_acc, ld_acc, gaps, coss = [], [], [], []
    lg_w, ld_w, lg_b, ld_b = [], [], [], []
    diverged = False
    history, bal_hist = [], []
    for step in range(1, args.steps + 1):
        xr = batch_real()
        z = torch.randn(args.batch, args.z_dim, device=device)
        lg, ld = operator(xr, z)
        if hasattr(opt, "extrapolation"):
            opt.extrapolation()
            operator(xr, z)
        opt.step()
        lg_acc.append(lg)
        ld_acc.append(ld)
        lg_w.append(lg)
        ld_w.append(ld)
        lg_b.append(lg)
        ld_b.append(ld)
        if fl is not None and step % args.log_every == 0:
            wl.writerow(dict(step=step, lg=float(np.mean(lg_w)), ld=float(np.mean(ld_w))))
            lg_w, ld_w = [], []
        if fb is not None and step % args.bal_every == 0 and np.isfinite(lg) and np.isfinite(ld):
            b = dict(step=step, lg=float(np.mean(lg_b)), ld=float(np.mean(ld_b)),
                     **duality_gap(args.bal_dg_steps, salt=step))
            wb.writerow(b)
            fb.flush()
            bal_hist.append(b)
            lg_b, ld_b = [], []
        info = getattr(opt, "last_info", {}) or {}
        if info:
            gaps.append(info["gap_rel"])
            cp = [v for k, v in info.items() if k.startswith("cos_prev/") and np.isfinite(v)]
            if cp:
                coss.append(float(np.mean(cp)))
        if not (np.isfinite(lg) and np.isfinite(ld)):
            diverged = True
        if step % args.eval_every == 0 or step == args.steps or diverged:
            ev = evaluate()
            row = dict(step=step, time_s=round(time.time() - t0, 1),
                       lg=float(np.mean(lg_acc)), ld=float(np.mean(ld_acc)),
                       gamma=info.get("gamma", float("nan")),
                       gap_rel=float(np.mean(gaps)) if gaps else float("nan"),
                       cos_prev=float(np.mean(coss)) if coss else float("nan"),
                       in_C=float(opt.in_C()) if is_fw else float("nan"), **ev)
            wr.writerow(row)
            fh.flush()
            history.append(row)
            lg_acc, ld_acc, gaps, coss = [], [], [], []
            print("[%s] step %6d %s  %.0fs" % (args.optimizer, step,
                  " ".join("%s=%.3g" % (k, v) for k, v in ev.items()), time.time() - t0),
                  flush=True)
            if diverged:
                break
    fh.close()
    for f_ in (fl, fb):
        if f_ is not None:
            f_.close()
    last = history[-1] if history else {}
    summary = dict(config=asdict(args), run_name=run_name, diverged=diverged,
                   time_s=time.time() - t0, device=str(device),
                   fw_k=getattr(opt, "k", None),
                   in_C=bool(opt.in_C()) if is_fw else None)
    for k in ("modes", "hq", "fd", "kl_u"):
        if k in last:
            summary[k] = last[k]
    if not diverged:
        summary.update(duality_gap(args.dg_steps))
        if "dg" in summary:
            summary["neg_dg"] = -summary["dg"]
    if bal_hist:
        # how long the two players stay balanced: dg < bal_tau on the periodic checkpoints
        st_ = np.array([b["step"] for b in bal_hist], dtype=float)
        dgs = np.array([b.get("dg", np.nan) for b in bal_hist], dtype=float)
        ok = np.nan_to_num(dgs, nan=np.inf) < args.bal_tau
        bad = np.where(~ok)[0]
        summary["t_bal"] = (float(st_[0]) if len(bad) == 0 else
                            float(st_[bad[-1] + 1]) if bad[-1] + 1 < len(st_) else float("nan"))
        summary["frac_bal"] = float(ok.mean())
        late = dgs[len(dgs) // 2:]
        summary["dg_late_std"] = float(np.nanstd(late)) if np.isfinite(late).any() else float("nan")
        summary["dg_late_mean"] = float(np.nanmean(late)) if np.isfinite(late).any() else float("nan")
    torch.save({"G": G.state_dict(), "D": D.state_dict()}, os.path.join(out, "model.pt"))
    if "fd" in summary:
        summary["neg_fd"] = -summary["fd"]
        fds = [h["fd"] for h in history if np.isfinite(h.get("fd", np.nan))]
        summary["best_fd"] = float(min(fds)) if fds else float("nan")
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("final:", {k: summary[k] for k in ("modes", "hq", "fd", "kl_u", "dg", "dg_d", "dg_g",
                                               "d_real", "d_fake", "t_bal", "frac_bal")
                     if k in summary},
          "%.0fs" % summary["time_s"])
    return summary


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
