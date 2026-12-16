"""MAPPO on PettingZoo MPE with a swappable ACTOR optimizer -- CleanMARL style.

Single file, one `Args` dataclass parsed by tyro, everything visible in the loop
(CleanRL / CleanMARL philosophy).  The algorithm is MAPPO (Yu et al. 2022):
independent actors pi_{theta_i}(a_i | o_i), one centralised critic V(s), PPO
clipped surrogate, GAE.  What is specific to this project is only the actor
optimizer, selected with `--optimizer`:

    fw       StochasticFrankWolfe (Hough 2026, stochastic version, design note sec. 12)
    fw_adam  same, but s_k = LMO(F_Adam): Adam transforms F_hat before the oracle
    gda pgd ogda eg la_gda adam oadam eadam la_adam      baselines (optimizers/__init__.py)

HOW THE VI OF THE PAPER MAPS ONTO THIS LOOP
    theta  = (theta_1, ..., theta_N)          one actor network per agent
    C      = C_1 x ... x C_N,  C_i = {||theta_i||_2 <= R}  one param_group per agent
    F_hat  = grad of the actor loss            loss_i = -(PPO surrogate_i + c_ent H_i)
             so p.grad of theta_i is -grad_{theta_i} J_hat_i   (design note sec. 2-3)
    one optimizer step = one FW iteration k    (one minibatch = one stochastic F_hat_k)

With independent parameters, grad_{theta_i} of sum_j loss_j = grad_{theta_i} loss_i,
so ONE backward on the summed loss produces the whole simultaneous operator F_hat.

The critic is a regression, not a player of the game, so it is always trained
by Adam (`--critic-lr`) whatever the actor optimizer; that keeps the comparison
about the actor update alone.

    python mappo.py --optimizer fw --radius 20 --schedule harmonic
    python mappo.py --optimizer fw_adam --radius 20 --schedule harmonic
    python mappo.py --optimizer adam --lr 3e-4
    python mappo.py --help

Outputs, under `results/runs/<run_name>/`:
    log.csv        one row per rollout (return, gamma, FW gap, ||theta||, ...)
    summary.json   config + final metrics (read by run_ablation.py)
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

# benchmark/ for the sibling modules, the repository root for the `optimizers` package
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

from envs import COMPETITIVE, make_vec_env
from metrics import exact_metrics, rps_nashconv, rps_policy_tables, tag_cross_play
from optimizers import FW_FAMILY, make_optimizer, n_grad_evals


@dataclass
class Args:
    # ---- experiment ----
    exp_name: str = "mappo"
    run_name: Optional[str] = None
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = False                       # tiny MLPs: CPU is faster
    out_dir: str = "results/runs"
    num_threads: int = 1

    # ---- environment (PettingZoo MPE) ----
    env_id: str = "simple_spread"
    num_envs: int = 8
    max_cycles: int = 25

    # ---- MAPPO ----
    total_timesteps: int = 300_000           # env steps (joint), summed over envs
    num_steps: int = 50                      # rollout length per env (multiple of max_cycles)
    gamma: float = 0.99                      # discount (NOT the FW step size)
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    norm_adv: bool = True
    hidden: int = 64
    actor_out_std: float = 0.01              # gain of the actor's last layer; 0.01 makes
                                             # pi_0 ~ uniform (which IS the Nash eq. of rps)
    share_actor: bool = False                # True -> one theta, one ball
    individual_rewards: Optional[bool] = None  # per-agent value/advantage; None = auto
                                             # (True for zero-sum/mixed envs, e.g. rps)

    # ---- actor optimizer ----
    optimizer: str = "fw"                    # fw | fw_adam | gda | pgd | ogda | eg | adam | ...
    lr: float = 3e-4                         # baselines only
    max_grad_norm: float = 0.5               # baselines only (FW uses the direction only)
    # Frank-Wolfe (Hough 2026)
    radius: float = 20.0                     # R of C_i = {||theta_i|| <= R}
    lmo: str = "l2"                          # l2 | linf
    schedule: str = "harmonic"               # harmonic | power | constant | mlogm
    eta1: float = 1.0                        # gamma_k = eta1 / (k + k0)^alpha
    alpha: float = 0.5001
    k0: float = 0.0
    project_init: bool = True                # paper: x_0 in C
    fw_momentum: float = 0.0                 # 0 = paper; >0 = averaged F_hat (extension)
    fw_rho_pow: float = 0.0                  # rho_k = fw_momentum / k^fw_rho_pow (0 = constant)
    fw_center: bool = False                  # ball centred at theta_0 instead of 0
    fw_recenter: int = 0                     # >0: move the FW anchor to theta every N steps
    # FW-Adam (--optimizer fw_adam): Adam moments on F_hat, then LMO
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-5
    weight_decay: float = 0.0                # --optimizer adamw: decoupled decay towards 0

    # ---- critic ----
    critic_lr: float = 1e-3

    # ---- evaluation ----
    eval_episodes: int = 32
    br_steps: int = 50_000                   # simple_tag: env steps of best-response PPO per
                                             # team for the exploitability estimate (0 = off)
    log_every: int = 1


# --------------------------------------------------------------------------- #
def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int, out_std: float = 0.01):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=out_std))

    def dist(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(obs))


class Critic(nn.Module):
    """V(s); with n_out = N one value head per agent (general-sum / zero-sum)."""

    def __init__(self, state_dim: int, hidden: int, n_out: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(state_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, n_out), std=1.0))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).squeeze(-1)


def param_norm(module: nn.Module) -> float:
    return float(torch.sqrt(sum((p.detach() ** 2).sum() for p in module.parameters())))


# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(actors, env_id: str, max_cycles: int, episodes: int, seed: int,
             greedy: bool, device) -> float:
    env = make_vec_env(env_id, num_envs=min(episodes, 8), seed=seed, max_cycles=max_cycles)
    obs, _ = env.reset()
    rets: List[float] = []
    while len(rets) < episodes:
        acts = []
        for i, a in enumerate(actors):
            d = a.dist(torch.as_tensor(obs[i], device=device))
            acts.append((d.probs.argmax(-1) if greedy else d.sample()).cpu().numpy())
        obs, _, _, _, info = env.step(acts)
        rets.extend(info["episode_returns"])
    env.close()
    return float(np.mean(rets[:episodes]))


def best_response_gain(actors, learn: List[bool], args: Args, seed: int, device) -> dict:
    """Approximate best response of the agents with learn[i] = True against the others,
    frozen: PPO (Adam 3e-4, the MAPPO hyper-parameters above) warm-started from the
    trained policies for args.br_steps env steps.  Returns the learners' mean episode
    return before and after, measured on the same fixed evaluation episodes."""
    import copy
    from metrics import _play
    envs = make_vec_env(args.env_id, num_envs=args.num_envs, seed=seed, max_cycles=args.max_cycles)
    N, E, T = envs.n_agents, args.num_envs, args.num_steps
    L = [i for i in range(N) if learn[i]]
    pol = [copy.deepcopy(a) if learn[i] else a for i, a in enumerate(actors)]
    opt = torch.optim.Adam([p for i in L for p in pol[i].parameters()], lr=3e-4, eps=1e-5)
    critic = Critic(envs.state_dim, args.hidden, n_out=len(L)).to(device)
    copt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, eps=1e-5)
    ev_seed = 60_000 + seed

    def side_return(policies) -> float:
        r = _play(args.env_id, policies, args.max_cycles, 64, ev_seed, device)
        return float(np.mean([r[i] for i in L]))

    before = side_return(actors)
    obs_b = {i: torch.zeros((T, E, envs.obs_dims[i]), device=device) for i in L}
    act_b = torch.zeros((T, E, len(L)), dtype=torch.long, device=device)
    logp_b = torch.zeros((T, E, len(L)), device=device)
    rew_b = torch.zeros((T, E, len(L)), device=device)
    done_b = torch.zeros((T, E), device=device)
    st_b = torch.zeros((T, E, envs.state_dim), device=device)
    val_b = torch.zeros((T, E, len(L)), device=device)
    obs, state = envs.reset()
    nobs = [torch.as_tensor(o, device=device) for o in obs]
    nst, ndone = torch.as_tensor(state, device=device), torch.zeros(E, device=device)
    batch = E * T
    mb = batch // args.num_minibatches
    for _ in range(max(1, args.br_steps // batch)):
        for t in range(T):
            for i in L:
                obs_b[i][t] = nobs[i]
            st_b[t], done_b[t] = nst, ndone
            with torch.no_grad():
                val_b[t] = critic(nst).reshape(E, len(L))
                acts = []
                for i in range(N):
                    d = pol[i].dist(nobs[i])
                    a = d.sample()
                    if learn[i]:
                        j = L.index(i)
                        act_b[t, :, j], logp_b[t, :, j] = a, d.log_prob(a)
                    acts.append(a.cpu().numpy())
            obs, state, rew, done, _ = envs.step(acts)
            rew_b[t] = torch.as_tensor(np.asarray(rew)[:, L], device=device)
            nobs = [torch.as_tensor(o, device=device) for o in obs]
            nst = torch.as_tensor(state, device=device)
            ndone = torch.as_tensor(done, device=device)
        with torch.no_grad():
            nv = critic(nst).reshape(E, len(L))
            adv, last = torch.zeros_like(val_b), torch.zeros_like(nv)
            for t in reversed(range(T)):
                nonterm = (1.0 - (ndone if t == T - 1 else done_b[t + 1])).unsqueeze(-1)
                v1 = nv if t == T - 1 else val_b[t + 1]
                delta = rew_b[t] + args.gamma * v1 * nonterm - val_b[t]
                last = delta + args.gamma * args.gae_lambda * nonterm * last
                adv[t] = last
            ret = (adv + val_b).reshape(batch, len(L))
            adv = adv.reshape(batch, len(L))
        bo = {i: obs_b[i].reshape(batch, -1) for i in L}
        ba, bl = act_b.reshape(batch, len(L)), logp_b.reshape(batch, len(L))
        bs = st_b.reshape(batch, -1)
        for _ in range(args.update_epochs):
            perm = torch.randperm(batch, device=device)
            for k in range(0, batch, mb):
                idx = perm[k:k + mb]
                vl = 0.5 * ((critic(bs[idx]).reshape(len(idx), len(L)) - ret[idx]) ** 2).mean()
                copt.zero_grad()
                (args.vf_coef * vl).backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                copt.step()
                a_ = adv[idx]
                a_ = (a_ - a_.mean(0)) / (a_.std(0) + 1e-8)
                loss = 0.0
                for j, i in enumerate(L):
                    d = pol[i].dist(bo[i][idx])
                    ratio = (d.log_prob(ba[idx, j]) - bl[idx, j]).exp()
                    pg = torch.max(-a_[:, j] * ratio,
                                   -a_[:, j] * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef))
                    loss = loss + pg.mean() - args.ent_coef * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                for i in L:
                    nn.utils.clip_grad_norm_(pol[i].parameters(), 0.5)
                opt.step()
    envs.close()
    return {"before": before, "after": side_return(pol)}


def main(args: Args) -> dict:
    run_name = args.run_name or "%s__%s__%s__s%d__%d" % (
        args.env_id, args.exp_name, args.optimizer, args.seed, int(time.time()))
    out = os.path.join(args.out_dir, run_name)
    os.makedirs(out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    torch.set_num_threads(args.num_threads)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = make_vec_env(args.env_id, num_envs=args.num_envs, seed=args.seed,
                        max_cycles=args.max_cycles)
    N, E, T = envs.n_agents, args.num_envs, args.num_steps
    if T % envs.max_cycles:
        print("warning: num_steps is not a multiple of max_cycles; the last "
              "partial episode is bootstrapped from V(s_T)")

    if args.share_actor:
        if len(set(envs.obs_dims)) > 1 or len(set(envs.act_dims)) > 1:
            raise ValueError("share_actor needs homogeneous agents")
        shared = Actor(envs.obs_dims[0], envs.act_dims[0], args.hidden,
                       args.actor_out_std).to(device)
        actors = [shared] * N
        groups = [{"params": list(shared.parameters())}]
    else:
        actors = [Actor(envs.obs_dims[i], envs.act_dims[i], args.hidden,
                        args.actor_out_std).to(device) for i in range(N)]
        groups = [{"params": list(a.parameters())} for a in actors]   # C = prod_i C_i
    indiv = (args.env_id in COMPETITIVE) if args.individual_rewards is None         else bool(args.individual_rewards)
    H = N if indiv else 1                    # value heads
    critic = Critic(envs.state_dim, args.hidden, n_out=H).to(device)

    theta0_norm = [param_norm(a) for a in actors[: (1 if args.share_actor else N)]]
    actor_opt = make_optimizer(
        args.optimizer, groups, lr=args.lr, radius=args.radius, lmo=args.lmo,
        schedule=args.schedule, eta1=args.eta1, alpha=args.alpha, k0=args.k0,
        project_init=args.project_init, fw_momentum=args.fw_momentum,
        adam_betas=(args.adam_beta1, args.adam_beta2), adam_eps=args.adam_eps,
        center=args.fw_center, rho_pow=args.fw_rho_pow,
        recenter=args.fw_recenter, weight_decay=args.weight_decay)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, eps=1e-5)
    is_fw = args.optimizer in FW_FAMILY
    use_clip = args.optimizer in ("gda", "pgd", "ogda", "eg", "la_gda", "adam", "adamw",
                                  "oadam", "eadam", "la_adam", "lion", "muon")         and args.max_grad_norm > 0
    evals_per_step = n_grad_evals(actor_opt)

    # rollout storage
    obs_buf = [torch.zeros((T, E, envs.obs_dims[i]), device=device) for i in range(N)]
    act_buf = torch.zeros((T, E, N), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, E, N), device=device)
    rew_buf = torch.zeros((T, E, N), device=device)
    done_buf = torch.zeros((T, E), device=device)
    state_buf = torch.zeros((T, E, envs.state_dim), device=device)
    val_buf = torch.zeros((T, E) if H == 1 else (T, E, H), device=device)

    num_updates = max(1, args.total_timesteps // (E * T))
    batch = E * T
    mb = batch // args.num_minibatches
    obs, state = envs.reset()
    next_obs = [torch.as_tensor(o, device=device) for o in obs]
    next_state = torch.as_tensor(state, device=device)
    next_done = torch.zeros(E, device=device)

    fields = ["update", "global_step", "grad_evals", "time_s", "ep_return",
              "n_episodes", "pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac",
              "theta_norm", "grad_norm", "gamma", "fw_gap", "gap_rel", "cos_ts", "cos_prev",
              "cos_adam", "in_C", "nashconv", "neg_nashconv", "tag_score"]
    pi_sum, n_pi = None, 0                   # running average of policy tables (rps)
    fh = open(os.path.join(out, "log.csv"), "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields)
    wr.writeheader()

    t0 = time.time()
    global_step, grad_evals = 0, 0
    recent: List[float] = []
    all_returns: List[float] = []
    diverged = False
    for update in range(1, num_updates + 1):
        # ---------------- Step 1: collect trajectories with pi_theta_k ------- #
        ep_this: List[float] = []
        for t in range(T):
            global_step += E
            for i in range(N):
                obs_buf[i][t] = next_obs[i]
            state_buf[t] = next_state
            done_buf[t] = next_done
            with torch.no_grad():
                val_buf[t] = critic(next_state)
                acts = []
                for i in range(N):
                    d = actors[i].dist(next_obs[i])
                    a = d.sample()
                    act_buf[t, :, i] = a
                    logp_buf[t, :, i] = d.log_prob(a)
                    acts.append(a.cpu().numpy())
            obs, state, rew, done, info = envs.step(acts)
            rew_buf[t] = torch.as_tensor(rew, device=device)
            next_obs = [torch.as_tensor(o, device=device) for o in obs]
            next_state = torch.as_tensor(state, device=device)
            next_done = torch.as_tensor(done, device=device)
            ep_this.extend(info["episode_returns"])
        recent = (recent + ep_this)[-100:]
        all_returns.extend(ep_this)

        # ------- GAE: team reward (mean over agents) or one stream per agent ------- #
        with torch.no_grad():
            team_r = rew_buf.mean(-1) if H == 1 else rew_buf
            next_v = critic(next_state)
            adv = torch.zeros_like(val_buf)
            last = torch.zeros_like(next_v)
            for t in reversed(range(T)):
                nonterm = 1.0 - (next_done if t == T - 1 else done_buf[t + 1])
                if H > 1:
                    nonterm = nonterm.unsqueeze(-1)
                nv = next_v if t == T - 1 else val_buf[t + 1]
                delta = team_r[t] + args.gamma * nv * nonterm - val_buf[t]
                last = delta + args.gamma * args.gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + val_buf

        b_obs = [o.reshape(batch, -1) for o in obs_buf]
        b_act = act_buf.reshape(batch, N)
        b_logp = logp_buf.reshape(batch, N)
        b_adv = adv.reshape(batch, H)
        b_ret = ret.reshape(batch) if H == 1 else ret.reshape(batch, H)
        b_state = state_buf.reshape(batch, -1)

        # ---------------- Steps 2-6: optimise ------------------------------ #
        def actor_loss(idx):
            mb_adv_all = b_adv[idx]
            if args.norm_adv:
                mb_adv_all = ((mb_adv_all - mb_adv_all.mean(0))
                              / (mb_adv_all.std(0) + 1e-8))
            tot, ent_tot, kl_tot, cf_tot = 0.0, 0.0, 0.0, 0.0
            for i in range(N):
                mb_adv = mb_adv_all[:, 0 if H == 1 else i]
                d = actors[i].dist(b_obs[i][idx])
                newlogp = d.log_prob(b_act[idx, i])
                logratio = newlogp - b_logp[idx, i]
                ratio = logratio.exp()
                pg = torch.max(-mb_adv * ratio,
                               -mb_adv * ratio.clamp(1 - args.clip_coef,
                                                     1 + args.clip_coef)).mean()
                ent = d.entropy().mean()
                tot = tot + pg - args.ent_coef * ent          # loss_i = -J_hat_i
                with torch.no_grad():
                    ent_tot += float(ent)
                    kl_tot += float(((ratio - 1) - logratio).mean())
                    cf_tot += float(((ratio - 1).abs() > args.clip_coef).float().mean())
            return tot, ent_tot / N, kl_tot / N, cf_tot / N

        stats = {k: [] for k in ("pg", "v", "ent", "kl", "cf", "gamma", "fw_gap",
                                 "gap_rel", "grad_norm", "cos_ts", "cos_prev",
                                 "cos_adam")}
        for _ in range(args.update_epochs):
            perm = torch.randperm(batch, device=device)
            for start in range(0, batch, mb):
                idx = perm[start:start + mb]

                # critic (Adam, always)
                v_loss = 0.5 * ((critic(b_state[idx]) - b_ret[idx]) ** 2).mean()
                critic_opt.zero_grad()
                (args.vf_coef * v_loss).backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                critic_opt.step()

                # actor: p.grad := F_hat_k
                loss, ent, kl, cf = actor_loss(idx)
                actor_opt.zero_grad()
                loss.backward()
                if use_clip:
                    for g in groups:
                        nn.utils.clip_grad_norm_(g["params"], args.max_grad_norm)
                if hasattr(actor_opt, "extrapolation"):       # extragradient
                    actor_opt.extrapolation()
                    actor_opt.zero_grad()
                    loss2, *_ = actor_loss(idx)
                    loss2.backward()
                    if use_clip:
                        for g in groups:
                            nn.utils.clip_grad_norm_(g["params"], args.max_grad_norm)
                actor_opt.step()
                grad_evals += evals_per_step

                stats["pg"].append(float(loss))
                stats["v"].append(float(v_loss))
                stats["ent"].append(ent)
                stats["kl"].append(kl)
                stats["cf"].append(cf)
                info_o = getattr(actor_opt, "last_info", {}) or {}
                if info_o:
                    stats["gamma"].append(info_o["gamma"])
                    stats["fw_gap"].append(info_o["fw_gap"])
                    stats["gap_rel"].append(info_o["gap_rel"])
                    gn = [v for k, v in info_o.items() if k.startswith("grad_norm/")]
                    ct = [v for k, v in info_o.items() if k.startswith("cos_ts/")]
                    stats["grad_norm"].append(float(np.mean(gn)))
                    stats["cos_ts"].append(float(np.nanmean(ct)) if ct else float("nan"))
                    cp = [v for k, v in info_o.items()
                          if k.startswith("cos_prev/") and np.isfinite(v)]
                    if cp:
                        stats["cos_prev"].append(float(np.mean(cp)))
                    ca = [v for k, v in info_o.items()
                          if k.startswith("cos_adam/") and np.isfinite(v)]
                    if ca:
                        stats["cos_adam"].append(float(np.mean(ca)))

        uniq = actors[:1] if args.share_actor else actors
        th_norm = float(np.mean([param_norm(a) for a in uniq]))
        if not np.isfinite(th_norm) or th_norm > 1e6:
            diverged = True

        ex = exact_metrics(args.env_id, actors, envs.max_cycles, device)
        tag = float("nan")
        if args.env_id == "simple_tag" and (update % max(1, num_updates // 20) == 0
                                            or update == 1):
            with torch.random.fork_rng():            # do not perturb training RNG
                tag = tag_cross_play(actors, args.env_id, envs.max_cycles, 16,
                                     seed=30_000 + update, device=device)["tag_score"]
        if args.env_id in ("rps", "biased_rps"):
            tab = rps_policy_tables(actors, device)
            pi_sum = tab if pi_sum is None else pi_sum + tab
            n_pi += 1

        def m(key):
            v = stats[key]
            return float(np.mean(v)) if v else float("nan")

        row = dict(update=update, global_step=global_step, grad_evals=grad_evals,
                   time_s=round(time.time() - t0, 2),
                   ep_return=float(np.mean(ep_this)) if ep_this else float("nan"),
                   n_episodes=len(ep_this), pg_loss=m("pg"), v_loss=m("v"),
                   entropy=m("ent"), approx_kl=m("kl"), clipfrac=m("cf"),
                   theta_norm=th_norm, grad_norm=m("grad_norm"),
                   gamma=stats["gamma"][-1] if stats["gamma"] else float("nan"),
                   fw_gap=m("fw_gap"), gap_rel=m("gap_rel"), cos_ts=m("cos_ts"), cos_prev=m("cos_prev"),
                   cos_adam=m("cos_adam"),
                   in_C=float(actor_opt.in_C()) if is_fw else float("nan"),
                   nashconv=ex.get("nashconv", float("nan")),
                   neg_nashconv=-ex.get("nashconv", float("nan")), tag_score=tag)
        wr.writerow(row)
        if update % args.log_every == 0 or update == num_updates:
            fh.flush()
            if update % max(1, num_updates // 10) == 0 or update == num_updates:
                print("[%s] upd %4d/%d step %7d ret %8.2f (avg100 %8.2f) |theta| %6.2f"
                      " gamma %.2e gap_rel %.3f ent %.3f%s  %.0fs"
                      % (args.optimizer, update, num_updates, global_step, row["ep_return"],
                         float(np.mean(recent)) if recent else float("nan"), th_norm,
                         row["gamma"], row["gap_rel"], row["entropy"],
                         (" nashconv %.4f" % row["nashconv"]) if ex else "",
                         row["time_s"]), flush=True)
        if diverged:
            print("diverged at update %d" % update)
            break
    fh.close()
    envs.close()

    ev_s = evaluate(actors, args.env_id, args.max_cycles, args.eval_episodes,
                    seed=10_000 + args.seed, greedy=False, device=device)
    ev_g = evaluate(actors, args.env_id, args.max_cycles, args.eval_episodes,
                    seed=20_000 + args.seed, greedy=True, device=device)
    n_last = max(1, len(all_returns) // 10)
    summary = dict(
        config=asdict(args), run_name=run_name, diverged=diverged,
        global_step=global_step, grad_evals=grad_evals, time_s=time.time() - t0,
        theta0_norm=theta0_norm, theta_final_norm=[param_norm(a) for a in uniq],
        final_train_return=float(np.mean(all_returns[-n_last:])) if all_returns else float("nan"),
        best_train_return100=float(max(np.convolve(all_returns, np.ones(100) / 100, "valid")))
        if len(all_returns) >= 100 else float("nan"),
        eval_return_stochastic=ev_s, eval_return_greedy=ev_g,
        fw_k=getattr(actor_opt, "k", None),
        in_C=bool(actor_opt.in_C()) if is_fw else None,
        individual_rewards=indiv,
    )
    if args.env_id == "simple_tag":
        with torch.random.fork_rng():
            summary.update(tag_cross_play(actors, args.env_id, envs.max_cycles, 64,
                                          seed=40_000 + args.seed, device=device))
        if args.br_steps > 0 and not diverged:
            # exploitability (approximate NashConv): what each team gains by a best response
            # to the other, frozen; sp_* = self-play returns of the trained profile (balance)
            adv_mask = [n.startswith("adversary") for n in envs.agent_names]
            with torch.random.fork_rng():
                torch.manual_seed(70_000 + args.seed)
                bp = best_response_gain(actors, adv_mask, args, 70_000 + args.seed, device)
                by = best_response_gain(actors, [not a for a in adv_mask], args,
                                        80_000 + args.seed, device)
            summary.update(sp_pred=bp["before"], sp_prey=by["before"],
                           br_pred=bp["after"], br_prey=by["after"],
                           br_gain_pred=bp["after"] - bp["before"],
                           br_gain_prey=by["after"] - by["before"])
            summary["exploitability"] = summary["br_gain_pred"] + summary["br_gain_prey"]
            summary["neg_exploitability"] = -summary["exploitability"]
    if args.env_id in ("rps", "biased_rps"):
        last = exact_metrics(args.env_id, actors, envs.max_cycles, device)
        summary["nashconv"] = last["nashconv"]                       # last iterate
        summary["neg_nashconv"] = -last["nashconv"]
        from envs import BIASED_RPS
        from metrics import RPS
        A = BIASED_RPS if args.env_id == "biased_rps" else RPS
        summary["nashconv_avg"] = rps_nashconv(pi_sum / n_pi, envs.max_cycles, A)["nashconv"]
        summary["policy_table_last"] = rps_policy_tables(actors, device).round(4).tolist()
    torch.save([a.state_dict() for a in uniq], os.path.join(out, "actors.pt"))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if "exploitability" in summary:
        print("exploitability %.2f (pred +%.2f, prey +%.2f) | self-play pred %.2f prey %.2f"
              % (summary["exploitability"], summary["br_gain_pred"], summary["br_gain_prey"],
                 summary["sp_pred"], summary["sp_prey"]))
    print("final: train(last10%%) %.2f | eval stoch %.2f greedy %.2f | %.0fs%s"
          % (summary["final_train_return"], ev_s, ev_g, summary["time_s"],
             (" | NashConv last %.4f avg %.4f" % (summary["nashconv"], summary["nashconv_avg"]))
             if "nashconv" in summary else
             (" | tag: pred %.2f prey %.2f score %.2f" % (summary["pred_vs_ref"],
              summary["prey_vs_ref"], summary["tag_score"])) if "tag_score" in summary
             else ""))
    return summary


if __name__ == "__main__":
    import tyro
    main(tyro.cli(Args))
