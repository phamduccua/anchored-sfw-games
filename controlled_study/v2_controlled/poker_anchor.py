"""[copy of benchmark/poker.py: adds --anchor-lam, an explicit penalty (lam/2)||theta-theta_0||^2
(anchor control for the anchored-FW study); everything else is unchanged.]

Neural self-play in Kuhn and Leduc poker with a swappable optimizer -- exact NashConv.

Why a separate script: rps has a constant Nash policy, so it cannot tell whether
an optimizer reaches an equilibrium that DEPENDS on the observation.  Kuhn and
Leduc poker are the standard small benchmarks where it must, and where the
exploitability (NashConv) of a policy pair is computable exactly.  OpenSpiel has
no Windows wheels, so both games are implemented here from their usual rules.

THE STOCHASTIC OPERATOR
    Each player i has a network pi_{theta_i}(a | I) over its information sets I.
    J_i(theta) = sum_d P(d) u_i(d; pi)      d = the chance outcome (the deal)
    For a fixed deal, the exact gradient of u_i w.r.t. the policy table is
        dJ_i/dpi_i(a|I) = sum_{h in I} reach(h) v_i(h a)        (reach incl. chance)
    so sampling a minibatch of B deals and traversing their trees gives an
    UNBIASED stochastic estimate G of grad_pi J_i; the noise comes only from
    chance, exactly the setting of a stochastic VI.  The network gradient is
    obtained by backpropagating   loss_i = -sum_{I,a} pi_i(a|I) G_i(I,a)   (G
    detached), so after loss.backward() p.grad = F_hat, as in mappo.py.

    --batch-deals 0 uses ALL deals: the exact (deterministic) operator.

METRICS (exact, full tree):
    NashConv(pi) = (BR_0 - J_0) + (BR_1 - J_1)      >= 0, = 0 exactly at a Nash eq.
    (OpenSpiel's "exploitability" is NashConv / 2.)  Reported for the last
    iterate and for the reach-weighted average policy.

    python poker.py --game kuhn --optimizer adam --lr 1e-3
    python poker.py --game leduc --optimizer fw --lmo l2 --radius 20 --schedule mlogm
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from itertools import permutations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# this folder for the study modules, the repository root for the `optimizers` package
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]
from optimizers import FW_FAMILY, make_optimizer  # noqa: E402

History = Tuple[int, ...]


# --------------------------------------------------------------------------- #
# Games
# --------------------------------------------------------------------------- #
class Kuhn:
    """3 cards J<Q<K, ante 1, one betting round, actions 0 = pass, 1 = bet."""

    name = "kuhn"
    n_actions = 2
    feat_dim = 3 + 3 * 2

    def deals(self) -> List[Tuple[tuple, float]]:
        ds = list(permutations(range(3), 2))
        return [(d, 1.0 / len(ds)) for d in ds]

    def player(self, h: History) -> int:
        return len(h) % 2

    def terminal(self, h: History) -> bool:
        return h in ((0, 0), (1, 0), (1, 1), (0, 1, 0), (0, 1, 1))

    def utility0(self, h: History, d) -> float:
        win = 1.0 if d[0] > d[1] else -1.0
        if h == (0, 0):
            return win
        if h == (1, 0):
            return 1.0
        if h == (0, 1, 0):
            return -1.0
        return 2.0 * win                               # (1,1), (0,1,1)

    def legal(self, h: History) -> List[int]:
        return [0, 1]

    def key(self, h: History, d, p: int):
        return (p, d[p], h)

    def features(self, key) -> np.ndarray:
        p, card, h = key
        f = np.zeros(self.feat_dim, dtype=np.float32)
        f[card] = 1.0
        for i, a in enumerate(h):
            f[3 + 2 * i + a] = 1.0
        return f


class Leduc:
    """Leduc hold'em: 6 cards (J,J,Q,Q,K,K), ante 1, two rounds with raise sizes
    2 and 4, at most 2 raises per round, player 0 opens both rounds; a pair with
    the public card wins, else the higher rank, ties split.  Actions:
    0 = fold, 1 = check/call, 2 = raise.  Fold is legal only when facing a bet."""

    name = "leduc"
    n_actions = 3
    feat_dim = 3 + 4 + 2 * 4 * 3

    def deals(self):
        ds = list(permutations(range(6), 3))            # (card0, card1, public)
        return [(d, 1.0 / len(ds)) for d in ds]

    @staticmethod
    def _walk(h: History):
        """-> (round, contrib, to_call, raises, player, ended, folder, round1_len)."""
        contrib = [1, 1]
        rnd, raises, to_call, p, n_in_round = 0, 0, 0, 0, 0
        r1_len = None
        for i, a in enumerate(h):
            if a == 0:                                   # fold
                return rnd, contrib, to_call, raises, p, True, p, r1_len
            if a == 1:                                   # check / call
                contrib[p] += to_call
                closes = to_call > 0 or n_in_round >= 1
                to_call = 0
                n_in_round += 1
                if closes:
                    if rnd == 1:
                        return rnd, contrib, 0, raises, p, True, None, r1_len
                    rnd, raises, n_in_round, p = 1, 0, 0, 0
                    r1_len = i + 1
                    continue
            else:                                        # raise
                size = 2 if rnd == 0 else 4
                contrib[p] += to_call + size
                to_call = size
                raises += 1
                n_in_round += 1
            p = 1 - p
        return rnd, contrib, to_call, raises, p, False, None, r1_len

    def player(self, h):
        return self._walk(h)[4]

    def terminal(self, h):
        return self._walk(h)[5]

    def utility0(self, h, d):
        rnd, contrib, _, _, p, _, folder, _ = self._walk(h)
        if folder is not None:
            return float(contrib[1]) if folder == 1 else -float(contrib[0])
        r0, r1, rp = d[0] // 2, d[1] // 2, d[2] // 2
        s0 = (1, r0) if r0 == rp else (0, r0)
        s1 = (1, r1) if r1 == rp else (0, r1)
        if s0 == s1:
            return 0.0
        return float(contrib[1]) if s0 > s1 else -float(contrib[0])

    def legal(self, h):
        _, _, to_call, raises, _, _, _, _ = self._walk(h)
        acts = [0, 1] if to_call > 0 else [1]
        if raises < 2:
            acts.append(2)
        return acts

    def key(self, h, d, p):
        rnd = self._walk(h)[0]
        return (p, d[p] // 2, d[2] // 2 if rnd == 1 else -1, h)

    def features(self, key):
        p, rank, pub, h = key
        f = np.zeros(self.feat_dim, dtype=np.float32)
        f[rank] = 1.0
        f[3 + (pub + 1)] = 1.0
        r1_len = self._walk(h)[7]
        h1, h2 = (h, ()) if r1_len is None else (h[:r1_len], h[r1_len:])
        for r, hh in enumerate((h1, h2)):
            for i, a in enumerate(hh[:4]):
                f[7 + r * 12 + 3 * i + a] = 1.0
        return f


GAMES = {"kuhn": Kuhn, "leduc": Leduc}


# --------------------------------------------------------------------------- #
# Tree utilities
# --------------------------------------------------------------------------- #
class Tree:
    """Enumerates the information sets once and evaluates policy tables on it."""

    def __init__(self, game):
        self.g = game
        self.deals = game.deals()
        self.keys: List[List] = [[], []]
        self.index: List[Dict] = [{}, {}]
        self.legal: Dict = {}
        for d, _ in self.deals:
            self._enum((), d)
        A = game.n_actions
        self.feats = [torch.as_tensor(np.stack([game.features(k) for k in ks]))
                      for ks in self.keys]
        self.mask = []
        for p in range(2):
            m = np.zeros((len(self.keys[p]), A), dtype=bool)
            for j, k in enumerate(self.keys[p]):
                m[j, self.legal[k]] = True
            self.mask.append(torch.as_tensor(m))

    def _enum(self, h, d):
        g = self.g
        if g.terminal(h):
            return
        p = g.player(h)
        k = g.key(h, d, p)
        if k not in self.index[p]:
            self.index[p][k] = len(self.keys[p])
            self.keys[p].append(k)
            self.legal[k] = g.legal(h)
        for a in g.legal(h):
            self._enum(h + (a,), d)

    # -- value and policy gradient for a set of weighted deals ------------- #
    def grad_tables(self, pol: List[np.ndarray], deals) -> Tuple[List[np.ndarray], float]:
        """G_p[I, a] = sum_{h in I} w_d reach(h) v_p(h a);  also returns J_0."""
        G = [np.zeros_like(pol[0]), np.zeros_like(pol[1])]
        J0 = 0.0
        for d, w in deals:
            J0 += w * self._val(G, pol, (), d, w)
        return G, J0

    def _val(self, G, pol, h, d, reach) -> float:
        g = self.g
        if g.terminal(h):
            return g.utility0(h, d)
        p = g.player(h)
        j = self.index[p][g.key(h, d, p)]
        probs = pol[p][j]
        v = 0.0
        for a in self.legal[self.keys[p][j]]:
            va = self._val(G, pol, h + (a,), d, reach * probs[a])
            G[p][j, a] += reach * (va if p == 0 else -va)
            v += probs[a] * va
        return v

    # -- exact best response and NashConv --------------------------------- #
    def nashconv(self, pol: List[np.ndarray]) -> Dict[str, float]:
        J0 = sum(w * self._val([np.zeros_like(pol[0]), np.zeros_like(pol[1])], pol, (), d, 1.0)
                 for d, w in self.deals)
        br = [self._br_value(i, pol) for i in range(2)]
        nc = (br[0] - J0) + (br[1] + J0)
        return {"nashconv": nc, "J0": J0, "br0": br[0], "br1": br[1]}

    def _br_value(self, i: int, pol) -> float:
        g = self.g
        nodes: Dict[int, List] = {}                   # infoset row -> [(d, h, opp_reach)]

        def collect(h, d, r):
            if g.terminal(h):
                return
            p = g.player(h)
            j = self.index[p][g.key(h, d, p)]
            if p == i:
                nodes.setdefault(j, []).append((d, h, r))
                for a in self.legal[self.keys[p][j]]:
                    collect(h + (a,), d, r)
            else:
                for a in self.legal[self.keys[p][j]]:
                    if pol[p][j][a] > 0:
                        collect(h + (a,), d, r * pol[p][j][a])

        for d, w in self.deals:
            collect((), d, w)
        best: Dict[int, int] = {}
        memo: Dict = {}

        def W(h, d):
            if g.terminal(h):
                u = g.utility0(h, d)
                return u if i == 0 else -u
            mk = (d, h)
            if mk in memo:
                return memo[mk]
            p = g.player(h)
            j = self.index[p][g.key(h, d, p)]
            if p == i:
                v = W(h + (best[j],), d)
            else:
                v = sum(pol[p][j][a] * W(h + (a,), d)
                        for a in self.legal[self.keys[p][j]] if pol[p][j][a] > 0)
            memo[mk] = v
            return v

        order = sorted(nodes, key=lambda j: -len(self.keys[i][j][-1]))
        for j in order:
            acts = self.legal[self.keys[i][j]]
            q = [sum(r * W(h + (a,), d) for d, h, r in nodes[j]) for a in acts]
            best[j] = acts[int(np.argmax(q))]
        return sum(w * W((), d) for d, w in self.deals)

    def own_reach(self, i: int, pol) -> np.ndarray:
        """Product of player i's own action probabilities leading to each of its infosets."""
        r = np.zeros(len(self.keys[i]))
        g = self.g

        def go(h, d, rr):
            if g.terminal(h):
                return
            p = g.player(h)
            j = self.index[p][g.key(h, d, p)]
            if p == i:
                r[j] = rr
            for a in self.legal[self.keys[p][j]]:
                go(h + (a,), d, rr * pol[p][j][a] if p == i else rr)

        for d, _ in self.deals:
            go((), d, 1.0)
        return r


# --------------------------------------------------------------------------- #
@dataclass
class Args:
    exp_name: str = "poker"
    run_name: Optional[str] = None
    seed: int = 1
    out_dir: str = "results/runs"
    num_threads: int = 1

    game: str = "kuhn"                        # kuhn | leduc
    steps: int = 8000                          # optimizer steps (= FW iterations)
    batch_deals: int = 2                       # deals per stochastic operator; 0 = all (exact)
    hidden: int = 64
    actor_out_std: float = 1.0                 # last-layer gain; larger = further from uniform
    ent_coef: float = 0.0
    eval_every: int = 200
    # MMD baseline (Sokota et al. 2023, magnetic mirror descent) with function
    # approximation: alpha * KL(pi_I || uniform), weighted by the own reach of I
    # (refreshed every 50 steps); the proximal (mirror) part is the optimizer step.
    # With a uniform magnet, KL(pi||rho) = sum pi log pi + log|A(I)|.
    mmd_alpha: float = 0.0

    optimizer: str = "fw"
    lr: float = 1e-3
    max_grad_norm: float = 0.0                 # baselines only; 0 = off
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
    fw_recenter: int = 0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-5
    weight_decay: float = 0.0                # --optimizer adamw: decoupled decay towards 0
    anchor_lam: float = 0.0                  # explicit anchor penalty (lam/2)||theta - theta_0||^2 (0 = off)


class Policy(nn.Module):
    def __init__(self, d_in: int, n_act: int, hidden: int, out_std: float):
        super().__init__()
        def init(l, s):
            nn.init.orthogonal_(l.weight, s)
            nn.init.zeros_(l.bias)
            return l
        self.net = nn.Sequential(init(nn.Linear(d_in, hidden), 2 ** 0.5), nn.Tanh(),
                                 init(nn.Linear(hidden, hidden), 2 ** 0.5), nn.Tanh(),
                                 init(nn.Linear(hidden, n_act), out_std))

    def probs(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.net(x).masked_fill(~mask, float("-inf"))
        return torch.softmax(logits, -1)


def main(args: Args) -> dict:
    run_name = args.run_name or "%s__%s__%s__s%d" % (args.game, args.exp_name,
                                                    args.optimizer, args.seed)
    out = os.path.join(args.out_dir, run_name)
    os.makedirs(out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    rng = np.random.default_rng(args.seed)

    game = GAMES[args.game]()
    tree = Tree(game)
    A = game.n_actions
    nets = [Policy(game.feat_dim, A, args.hidden, args.actor_out_std) for _ in range(2)]
    groups = [{"params": list(n.parameters())} for n in nets]
    theta0_copy = [[q.detach().clone() for q in n.parameters()] for n in nets]
    theta0_norm = [float(torch.sqrt(sum((p.detach() ** 2).sum() for p in n.parameters())))
                   for n in nets]
    opt = make_optimizer(
        args.optimizer, groups, lr=args.lr, radius=args.radius, lmo=args.lmo,
        schedule=args.schedule, eta1=args.eta1, alpha=args.alpha, k0=args.k0,
        project_init=args.project_init, fw_momentum=args.fw_momentum,
        adam_betas=(args.adam_beta1, args.adam_beta2), adam_eps=args.adam_eps,
        center=args.fw_center, rho_pow=args.fw_rho_pow,
        recenter=args.fw_recenter, weight_decay=args.weight_decay)
    is_fw = args.optimizer in FW_FAMILY

    def tables(grad: bool):
        with torch.set_grad_enabled(grad):
            return [nets[p].probs(tree.feats[p], tree.mask[p]) for p in range(2)]

    fields = ["step", "time_s", "nashconv", "nashconv_avg", "J0", "theta_norm",
              "gamma", "gap_rel", "cos_prev", "in_C"]
    fh = open(os.path.join(out, "log.csv"), "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields)
    wr.writeheader()

    avg_num = [np.zeros((len(tree.keys[p]), A)) for p in range(2)]
    avg_den = [np.zeros(len(tree.keys[p])) for p in range(2)]

    def avg_policy():
        out_ = []
        for p in range(2):
            den = avg_den[p][:, None]
            uni = tree.mask[p].numpy() / tree.mask[p].numpy().sum(1, keepdims=True)
            out_.append(np.where(den > 0, avg_num[p] / np.maximum(den, 1e-300), uni))
        return out_

    t0 = time.time()
    nc0 = tree.nashconv([t.detach().numpy().astype(np.float64) for t in tables(False)])
    nd = len(tree.deals)
    stats_g, stats_gap, stats_cos = [], [], []
    diverged = False
    reach_w = None
    for step in range(1, args.steps + 1):
        pol_t = tables(True)
        pol = [t.detach().numpy().astype(np.float64) for t in pol_t]
        if args.batch_deals and args.batch_deals < nd:
            idx = rng.integers(0, nd, size=args.batch_deals)
            deals = [(tree.deals[i][0], 1.0 / args.batch_deals) for i in idx]
        else:
            deals = tree.deals
        G, _ = tree.grad_tables(pol, deals)
        loss = 0.0
        for p in range(2):
            Gt = torch.as_tensor(G[p], dtype=pol_t[p].dtype)
            loss = loss - (pol_t[p] * Gt).sum()
            if args.ent_coef:
                pt = pol_t[p].clamp_min(1e-12)
                loss = loss + args.ent_coef * (pt * pt.log()).sum()
            if args.mmd_alpha:
                if p == 0 and (reach_w is None or step % 50 == 1):
                    reach_w = [torch.as_tensor(tree.own_reach(q, pol), dtype=pol_t[q].dtype)
                               for q in range(2)]
                pt = pol_t[p].clamp_min(1e-12)
                loss = loss + args.mmd_alpha * (reach_w[p] * (pt * pt.log()).sum(-1)).sum()
        if args.anchor_lam:
            for n_, t0_ in zip(nets, theta0_copy):
                loss = loss + 0.5 * args.anchor_lam * sum(((q - t) ** 2).sum()
                                                          for q, t in zip(n_.parameters(), t0_))
        opt.zero_grad()
        loss.backward()
        if args.max_grad_norm > 0 and not is_fw:
            for g_ in groups:
                nn.utils.clip_grad_norm_(g_["params"], args.max_grad_norm)
        if hasattr(opt, "extrapolation"):
            opt.extrapolation()
            opt.zero_grad()
            pol_t2 = tables(True)
            pol2 = [t.detach().numpy().astype(np.float64) for t in pol_t2]
            G2, _ = tree.grad_tables(pol2, deals)
            loss2 = -sum((pol_t2[p] * torch.as_tensor(G2[p], dtype=pol_t2[p].dtype)).sum()
                         for p in range(2))
            loss2.backward()
        opt.step()
        info = getattr(opt, "last_info", {}) or {}
        if info:
            stats_g.append(info["gamma"])
            stats_gap.append(info["gap_rel"])
            cp = [v for k, v in info.items() if k.startswith("cos_prev/") and np.isfinite(v)]
            if cp:
                stats_cos.append(float(np.mean(cp)))

        if step % args.eval_every == 0 or step == args.steps:
            pol = [t.detach().numpy().astype(np.float64) for t in tables(False)]
            for p in range(2):                        # reach-weighted average policy
                r = tree.own_reach(p, pol)
                avg_num[p] += r[:, None] * pol[p]
                avg_den[p] += r
            nc = tree.nashconv(pol)
            nca = tree.nashconv(avg_policy())["nashconv"]
            th = float(np.mean([float(torch.sqrt(sum((q.detach() ** 2).sum()
                                                     for q in n.parameters()))) for n in nets]))
            if not np.isfinite(th) or not np.isfinite(nc["nashconv"]):
                diverged = True
            wr.writerow(dict(step=step, time_s=round(time.time() - t0, 2),
                             nashconv=nc["nashconv"], nashconv_avg=nca, J0=nc["J0"],
                             theta_norm=th,
                             gamma=stats_g[-1] if stats_g else float("nan"),
                             gap_rel=float(np.mean(stats_gap)) if stats_gap else float("nan"),
                             cos_prev=float(np.mean(stats_cos)) if stats_cos else float("nan"),
                             in_C=float(opt.in_C()) if is_fw else float("nan")))
            fh.flush()
            stats_gap, stats_cos = [], []
            if diverged:
                break
    fh.close()

    pol = [t.detach().numpy().astype(np.float64) for t in tables(False)]
    last = tree.nashconv(pol)
    summary = dict(config=asdict(args), run_name=run_name, diverged=diverged,
                   time_s=time.time() - t0, n_infosets=[len(k) for k in tree.keys],
                   nashconv_init=nc0["nashconv"], nashconv=last["nashconv"],
                   neg_nashconv=-last["nashconv"],
                   nashconv_avg=tree.nashconv(avg_policy())["nashconv"],
                   J0=last["J0"], theta0_norm=theta0_norm,
                   theta_final_norm=[float(torch.sqrt(sum((q.detach() ** 2).sum()
                                                          for q in n.parameters())))
                                     for n in nets],
                   fw_k=getattr(opt, "k", None),
                   in_C=bool(opt.in_C()) if is_fw else None)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("final: NashConv init %.4f -> last %.4f avg %.4f | %.0fs"
          % (summary["nashconv_init"], summary["nashconv"], summary["nashconv_avg"],
             summary["time_s"]))
    return summary


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
