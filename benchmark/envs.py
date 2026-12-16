"""PettingZoo environments behind one small array API (CleanMARL / marlbench style).

CleanMARL wraps every benchmark behind a common interface so that a single-file
algorithm never touches the env library directly.  This module does the same
for PettingZoo's parallel API, with just what `mappo.py` needs:

    env = make_vec_env("simple_spread", num_envs=8, seed=0)
    obs, state = env.reset()          # obs: list over agents of (E, obs_dim_i)
                                      # state: (E, state_dim) for the central critic
    obs, state, rew, done, info = env.step(actions)
                                      # actions: list over agents of (E,) ints
                                      # rew: (E, n_agents)   done: (E,)
                                      # info["episode_returns"]: finished-episode
                                      #   team returns (sum over t of mean_i r_i)

Sub-environments auto-reset when an episode ends (all agents terminated or
truncated).  MPE episodes are fixed-length (`max_cycles`), so choosing a
rollout length that is a multiple of `max_cycles` makes every rollout contain
whole episodes and no time-limit bootstrapping is needed.

MPE moved out of PettingZoo into the `mpe2` package (PettingZoo >= 1.25); both
import paths are tried.  Heterogeneous agents (e.g. simple_speaker_listener,
where the speaker and the listener have different observation and action
spaces) are supported because obs/actions are kept per agent -- which is also
what the independent-actor, product-constraint-set design of the optimizer
needs: theta = (theta_1, ..., theta_N), C = C_1 x ... x C_N.
"""

from __future__ import annotations

import importlib
from typing import Dict, List, Tuple

import numpy as np

# key -> (module name inside mpe2 / pettingzoo.mpe, or a full dotted path, default kwargs)
ENVS: Dict[str, Tuple[str, dict]] = {
    # repeated Rock-Paper-Scissors, 2 players, zero-sum; obs = opponent's last move
    # (3 = none yet).  The exact NashConv of a policy pair is in `metrics.py`.
    "rps": ("pettingzoo.classic.rps_v2", dict(num_actions=3, max_cycles=25)),
    # same dynamics, payoff of phase1's biased_rps: Nash = (1/4, 1/2, 1/4), NOT
    # uniform -- so a policy that merely collapses to uniform is caught
    "biased_rps": ("local:biased_rps", dict(max_cycles=25)),
    "simple_spread": ("simple_spread_v3", dict(N=3, local_ratio=0.5, max_cycles=25)),
    "simple_reference": ("simple_reference_v3", dict(local_ratio=0.5, max_cycles=25)),
    "simple_speaker_listener": ("simple_speaker_listener_v4", dict(max_cycles=25)),
    "simple_adversary": ("simple_adversary_v3", dict(N=2, max_cycles=25)),
    "simple_tag": ("simple_tag_v3", dict(num_good=1, num_adversaries=3,
                                         num_obstacles=2, max_cycles=25)),
}


# zero-sum / mixed games: a team-mean reward is meaningless (it is 0 for rps)
COMPETITIVE = ("rps", "biased_rps", "simple_adversary", "simple_tag")

BIASED_RPS = np.array([[0.0, -1.0, 2.0],
                       [1.0, 0.0, -1.0],
                       [-2.0, 1.0, 0.0]])


def _biased_rps_module():
    """A PettingZoo ParallelEnv with rps_v2's dynamics and a biased payoff."""
    from gymnasium.spaces import Discrete
    from pettingzoo import ParallelEnv

    class BiasedRPS(ParallelEnv):
        metadata = {"name": "biased_rps_v0", "render_modes": []}

        def __init__(self, max_cycles: int = 25, render_mode=None):
            self.possible_agents = ["player_0", "player_1"]
            self.max_cycles = max_cycles
            self.render_mode = render_mode

        def observation_space(self, agent):
            return Discrete(4)                       # opponent's last move, 3 = none

        def action_space(self, agent):
            return Discrete(3)

        def reset(self, seed=None, options=None):
            self.agents = list(self.possible_agents)
            self.t = 0
            return {a: 3 for a in self.agents}, {a: {} for a in self.agents}

        def step(self, actions):
            a0, a1 = int(actions["player_0"]), int(actions["player_1"])
            r = float(BIASED_RPS[a0, a1])
            self.t += 1
            trunc = self.t >= self.max_cycles
            obs = {"player_0": a1, "player_1": a0}
            rew = {"player_0": r, "player_1": -r}
            term = {a: False for a in self.agents}
            tr = {a: trunc for a in self.agents}
            infos = {a: {} for a in self.agents}
            if trunc:
                self.agents = []
            return obs, rew, term, tr, infos

        def close(self):
            pass

    class _M:
        @staticmethod
        def parallel_env(**kw):
            return BiasedRPS(**kw)
    return _M


def _import_env(module: str):
    if module == "local:biased_rps":
        return _biased_rps_module()
    if "." in module:
        return importlib.import_module(module)
    for pkg in ("mpe2", "pettingzoo.mpe"):
        try:
            return importlib.import_module("%s.%s" % (pkg, module))
        except ImportError:
            continue
    raise ImportError("cannot import %s from mpe2 or pettingzoo.mpe; "
                      "pip install mpe2" % module)


class PZParallelEnv:
    """One PettingZoo parallel env -> arrays.  Discrete actions only."""

    def __init__(self, name: str, seed: int = 0, **kw):
        if name not in ENVS:
            raise KeyError("unknown env %r; have %s" % (name, sorted(ENVS)))
        module, defaults = ENVS[name]
        cfg = dict(defaults)
        cfg.update(kw)
        if "." not in module and ":" not in module:    # MPE only
            cfg["continuous_actions"] = False
        self.name = name
        self.max_cycles = int(cfg.get("max_cycles", 25))
        self.env = _import_env(module).parallel_env(**cfg)
        self.seed = int(seed)
        self._first = True
        self.env.reset(seed=self.seed)
        self.agents: List[str] = list(self.env.possible_agents)
        self.n_agents = len(self.agents)
        # Discrete observations (rps) are one-hot encoded
        self._obs_n = [getattr(self.env.observation_space(a), "n", None)
                       for a in self.agents]
        self.obs_dims = [int(n) if n is not None
                         else int(np.prod(self.env.observation_space(a).shape))
                         for n, a in zip(self._obs_n, self.agents)]
        self.act_dims = [int(self.env.action_space(a).n) for a in self.agents]
        try:
            self.state_dim = int(np.prod(self.env.state().shape))
            self._has_state = True
        except Exception:                                    # no global state
            self.state_dim = int(sum(self.obs_dims))
            self._has_state = False

    def _state(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        if self._has_state:
            return np.asarray(self.env.state(), dtype=np.float32).ravel()
        return np.concatenate(self._obs_list(obs)).astype(np.float32)

    def _obs_list(self, obs):
        out = []
        for i, a in enumerate(self.agents):
            if self._obs_n[i] is not None:
                v = np.zeros(self._obs_n[i], dtype=np.float32)
                v[int(obs[a])] = 1.0
                out.append(v)
            else:
                out.append(np.asarray(obs[a], dtype=np.float32).ravel())
        return out

    def reset(self):
        if self._first:
            obs, _ = self.env.reset(seed=self.seed)
            self._first = False
        else:
            obs, _ = self.env.reset()
        return self._obs_list(obs), self._state(obs)

    def step(self, actions: List[int]):
        act = {a: int(actions[i]) for i, a in enumerate(self.agents)}
        obs, rew, term, trunc, _ = self.env.step(act)
        r = np.array([rew.get(a, 0.0) for a in self.agents], dtype=np.float32)
        done = (not self.env.agents) or all(term.get(a, False) or trunc.get(a, False)
                                            for a in self.agents)
        if not obs:                                   # all agents gone
            return ([np.zeros(d, dtype=np.float32) for d in self.obs_dims],
                    np.zeros(self.state_dim, dtype=np.float32), r, bool(done))
        return self._obs_list(obs), self._state(obs), r, bool(done)

    def close(self):
        self.env.close()


class SyncVecEnv:
    """num_envs copies stepped in lock-step, with auto-reset and return tracking."""

    def __init__(self, name: str, num_envs: int, seed: int = 0, **kw):
        self.envs = [PZParallelEnv(name, seed=seed + i, **kw) for i in range(num_envs)]
        e0 = self.envs[0]
        self.name, self.num_envs = name, num_envs
        self.n_agents, self.obs_dims = e0.n_agents, e0.obs_dims
        self.act_dims, self.state_dim = e0.act_dims, e0.state_dim
        self.max_cycles = e0.max_cycles
        self.agent_names = list(e0.agents)
        self._ret = np.zeros(num_envs, dtype=np.float64)
        self._len = np.zeros(num_envs, dtype=np.int64)

    def _stack(self, per_env):
        obs = [np.stack([o[i] for o, _ in per_env]) for i in range(self.n_agents)]
        state = np.stack([s for _, s in per_env])
        return obs, state

    def reset(self):
        self._ret[:] = 0.0
        self._len[:] = 0
        return self._stack([e.reset() for e in self.envs])

    def step(self, actions: List[np.ndarray]):
        out, rews, dones, ep_ret, ep_len = [], [], [], [], []
        for j, e in enumerate(self.envs):
            o, s, r, d = e.step([int(actions[i][j]) for i in range(self.n_agents)])
            self._ret[j] += float(r.mean())
            self._len[j] += 1
            if d:
                ep_ret.append(self._ret[j])
                ep_len.append(int(self._len[j]))
                self._ret[j], self._len[j] = 0.0, 0
                o, s = e.reset()
            out.append((o, s))
            rews.append(r)
            dones.append(d)
        obs, state = self._stack(out)
        info = {"episode_returns": ep_ret, "episode_lengths": ep_len}
        return obs, state, np.stack(rews), np.asarray(dones, dtype=np.float32), info

    def close(self):
        for e in self.envs:
            e.close()


def make_vec_env(name: str, num_envs: int = 8, seed: int = 0, **kw) -> SyncVecEnv:
    return SyncVecEnv(name, num_envs=num_envs, seed=seed, **kw)
