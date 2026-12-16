"""Exact game-theoretic metrics for the environments where they are computable.

Repeated Rock-Paper-Scissors (`envs.ENVS["rps"]`) is small enough to evaluate a
policy pair EXACTLY -- no sampling -- which is what makes it the right place to
look at convergence to equilibrium, as NashConv did in `phase1/metrics.py`.

Dynamics of pettingzoo.classic.rps_v2, read off its source:
    o_i^0 = 3 ("none"),   o_i^{t+1} = a_j^t   (each player sees the opponent's
    last move),  r_0 = A[a_0, a_1],  r_1 = -r_0,  H = max_cycles steps.

The joint state is (o_0, o_1) in {0..3}^2.  With pi_i(. | o_i) read from the
actor networks, finite-horizon dynamic programming gives

    J_0     value of player 0 under (pi_0, pi_1)                    (J_1 = -J_0)
    BR_0    max over ALL policies of player 0 against pi_1 -- the best responder
            may condition on the full state (o_0, o_1), since o_1 = its own
            last move, which it knows; this is the exact best response
    NashConv = (BR_0 - J_0) + (BR_1 - J_1) = BR_0 + BR_1         >= 0

reported PER STEP (divided by H), so it lies in [0, 2] and is 0 exactly at a
Nash equilibrium (uniform play in every state is one).  This is the MARL
counterpart of the Frank-Wolfe gap V(x) of Hough (2026): both vanish exactly on
the solution set.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch

RPS = np.array([[0.0, -1.0, 1.0],
                [1.0, 0.0, -1.0],
                [-1.0, 1.0, 0.0]])


@torch.no_grad()
def rps_policy_tables(actors: Sequence, device="cpu") -> np.ndarray:
    """(2, 4, 3) array: pi_i(a | o) for o in {R, P, S, none}."""
    eye = torch.eye(4, device=device)
    return np.stack([a.dist(eye).probs.cpu().numpy().astype(np.float64)
                     for a in actors[:2]])


def rps_nashconv(pi: np.ndarray, horizon: int, A: np.ndarray = RPS) -> Dict[str, float]:
    V = np.zeros((4, 4))      # player-0 value under (pi0, pi1)
    W = np.zeros((4, 4))      # best response of player 0 to pi1
    U = np.zeros((4, 4))      # best response of player 1 to pi0
    for _ in range(horizon):
        V2, W2, U2 = np.empty_like(V), np.empty_like(W), np.empty_like(U)
        for o0 in range(4):
            for o1 in range(4):
                p0, p1 = pi[0, o0], pi[1, o1]
                # continuation indexed [a0, a1] -> next state (a1, a0)
                contV = V[:3, :3].T
                contW = W[:3, :3].T
                contU = U[:3, :3].T
                V2[o0, o1] = p0 @ (A + contV) @ p1
                W2[o0, o1] = np.max((A + contW) @ p1)
                U2[o0, o1] = np.max(p0 @ (-A + contU))
        V, W, U = V2, W2, U2
    s = (3, 3)
    J0 = V[s]
    nc = (W[s] - J0) + (U[s] + J0)
    dev = float(np.abs(pi - 1.0 / 3.0).sum(-1).max())
    return {"nashconv": nc / horizon, "J0": J0 / horizon,
            "br0": W[s] / horizon, "br1": U[s] / horizon, "max_tv_from_uniform": dev / 2}


# --------------------------------------------------------------------------- #
# simple_tag: two teams trained simultaneously -> measure each against a FIXED
# reference opponent.  In a co-trained two-team game the raw returns only say
# who is ahead of whom right now; cross-play against the same untrained
# opponents (fixed seed, identical for every method) measures what each side
# actually learned, and is comparable across optimizers.
# --------------------------------------------------------------------------- #
TAG_REF_SEED = 12345


@torch.no_grad()
def _play(env_id: str, actors, max_cycles: int, episodes: int, seed: int, device) -> np.ndarray:
    """Mean per-agent episode return, (n_agents,)."""
    from envs import make_vec_env
    E = min(episodes, 8)
    env = make_vec_env(env_id, num_envs=E, seed=seed, max_cycles=max_cycles)
    tot, n_ep = np.zeros(env.n_agents), 0
    obs, _ = env.reset()
    while n_ep < episodes:
        acc = np.zeros((E, env.n_agents))
        for _ in range(env.max_cycles):
            acts = [actors[i].dist(torch.as_tensor(obs[i], device=device)).sample().cpu().numpy()
                    for i in range(env.n_agents)]
            obs, _, r, d, _ = env.step(acts)
            acc += r
        tot += acc.sum(0)
        n_ep += E
    env.close()
    return tot / n_ep


def tag_cross_play(actors, env_id: str, max_cycles: int, episodes: int = 32,
                   seed: int = 777, device="cpu") -> Dict[str, float]:
    from envs import make_vec_env
    e = make_vec_env(env_id, num_envs=1, seed=0, max_cycles=max_cycles)
    names, dims, acts = e.agent_names, e.obs_dims, e.act_dims
    e.close()
    Actor = type(actors[0])
    with torch.random.fork_rng():
        torch.manual_seed(TAG_REF_SEED)
        ref = [Actor(dims[i], acts[i], actors[i].net[0].out_features).to(device)
               for i in range(len(names))]
    adv = [n.startswith("adversary") for n in names]
    mix_pred = [actors[i] if adv[i] else ref[i] for i in range(len(names))]
    mix_prey = [ref[i] if adv[i] else actors[i] for i in range(len(names))]
    r_pred = _play(env_id, mix_pred, max_cycles, episodes, seed, device)
    r_prey = _play(env_id, mix_prey, max_cycles, episodes, seed + 1, device)
    pred = float(np.mean([r_pred[i] for i in range(len(names)) if adv[i]]))
    prey = float(np.mean([r_prey[i] for i in range(len(names)) if not adv[i]]))
    return {"pred_vs_ref": pred, "prey_vs_ref": prey, "tag_score": pred + prey}


def exact_metrics(env_id: str, actors, max_cycles: int, device="cpu") -> Dict[str, float]:
    """Exact equilibrium metrics when available, else {}."""
    if env_id == "rps":
        return rps_nashconv(rps_policy_tables(actors, device), max_cycles)
    if env_id == "biased_rps":
        from envs import BIASED_RPS
        return rps_nashconv(rps_policy_tables(actors, device), max_cycles, BIASED_RPS)
    return {}


if __name__ == "__main__":
    # self-check: uniform play is a NE; always-rock is maximally exploitable
    uni = np.full((2, 4, 3), 1.0 / 3.0)
    print("uniform     ", rps_nashconv(uni, 25))
    rock = np.zeros((2, 4, 3)); rock[..., 0] = 1.0
    print("always rock ", rps_nashconv(rock, 25))
    mix = uni.copy(); mix[0] = [0.5, 0.25, 0.25]
    print("p0 biased   ", rps_nashconv(mix, 25))
    from envs import BIASED_RPS
    print("biased: uniform ", rps_nashconv(uni, 25, BIASED_RPS))
    ne = np.tile([0.25, 0.5, 0.25], (2, 4, 1))
    print("biased: Nash    ", rps_nashconv(ne, 25, BIASED_RPS))
