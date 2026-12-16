"""Actor update rules for direction 2 (PPO-SGFW / PPO-projected normalized Adam).

Sign convention (same as optimizers/frank_wolfe.py): g_t = grad of the PPO loss to
be *minimised*; d_t = mhat_t / (sqrt(vhat_t) + eps) is the Adam-preconditioned
direction; u_t = d_t / ||d_t|| (one global L2 block over every actor tensor).

    gamma_t = min(1, eta1 / sqrt(t + 1)),  t = 1, 2, ... (actor optimizer steps)
    SGFW:       s_t = c - R u_t ;  theta_t = (1 - gamma_t) theta_{t-1} + gamma_t s_t
    Projected:  theta_t = Proj_{B(c,R)}(theta_{t-1} - gamma_t R u_t)

Both rules share the exact same Adam moment code path, counter t, centre c,
radius R and schedule gamma_t; only the final parameter update differs.

Exploratory option (OFF by default, recenter=0 is the frozen-protocol rule): a moving
anchor as in optimizers/frank_wolfe.py -- every K actor steps the centre
jumps to the current iterate, c <- theta_t; the gamma clock t is NOT reset.
"""

import math

import torch


def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def project_ball_(params, center, radius):
    """In-place Euclidean projection of the concatenated params onto B(center, radius).

    Returns the norm ||theta - c|| *before* projection."""
    with torch.no_grad():
        diff = flat([p - c for p, c in zip(params, center)])
        dist = diff.norm().item()
        if dist > radius:
            scale = radius / dist
            for p, c in zip(params, center):
                p.copy_(c + (p - c) * scale)
    return dist


class BallActorOptimizer(torch.optim.Optimizer):
    """SGFW or projected normalized-Adam step over a single L2 ball.

    mode: "sgfw" | "projected".
    center: list of tensors (same shapes as params), the ball centre c.
    radius: R (absolute, already multiplied by ||theta_raw_0||).
    """

    MODES = ("sgfw", "projected")

    def __init__(self, params, mode, center, radius, eta1, betas=(0.9, 0.999),
                 eps=1e-5, eps_norm=1e-12, recenter=0):
        params = list(params)
        if mode not in self.MODES:
            raise ValueError(f"unknown mode {mode}")
        if radius <= 0:
            raise ValueError("radius must be > 0")
        defaults = dict(betas=betas, eps=eps)
        super().__init__(params, defaults)
        self.mode = mode
        self.center = [c.detach().clone().to(p.device) for c, p in zip(center, params)]
        self.radius = float(radius)
        self.eta1 = float(eta1)
        self.eps_norm = float(eps_norm)
        self.t = 0
        self.zero_direction_count = 0
        self.recenter = int(recenter)
        self.recenter_count = 0
        if self.recenter < 0:
            raise ValueError("recenter must be >= 0")
        self.last_gamma = None
        self.last_dir_norm = None
        self.last_dist = None
        for p in params:
            st = self.state[p]
            st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

    @property
    def params(self):
        return self.param_groups[0]["params"]

    def gamma(self, t):
        return min(1.0, self.eta1 / math.sqrt(t + 1))

    def project_(self):
        return project_ball_(self.params, self.center, self.radius)

    @torch.no_grad()
    def direction(self):
        """Update Adam moments with current grads and return list of d_t tensors."""
        beta1, beta2 = self.param_groups[0]["betas"]
        eps = self.param_groups[0]["eps"]
        t = self.t
        bc1 = 1 - beta1 ** t
        bc2 = 1 - beta2 ** t
        ds = []
        for p in self.params:
            g = p.grad if p.grad is not None else torch.zeros_like(p)
            st = self.state[p]
            st["exp_avg"].mul_(beta1).add_(g, alpha=1 - beta1)
            st["exp_avg_sq"].mul_(beta2).addcmul_(g, g, value=1 - beta2)
            mhat = st["exp_avg"] / bc1
            vhat = st["exp_avg_sq"] / bc2
            ds.append(mhat / (vhat.sqrt() + eps))
        return ds

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        if self.recenter > 0 and self.t > 0 and self.t % self.recenter == 0:
            for c, p in zip(self.center, self.params):  # moving anchor: c <- theta_t
                c.copy_(p)
            self.recenter_count += 1
        self.t += 1
        ds = self.direction()
        dnorm = flat(ds).norm().item()
        self.last_dir_norm = dnorm
        if not math.isfinite(dnorm) or dnorm < self.eps_norm:
            self.zero_direction_count += 1
            us = [torch.zeros_like(d) for d in ds]
        else:
            us = [d / dnorm for d in ds]
        gamma = self.gamma(self.t)
        self.last_gamma = gamma
        R = self.radius
        if self.mode == "sgfw":
            for p, c, u in zip(self.params, self.center, us):
                s = c - R * u
                p.mul_(1 - gamma).add_(s, alpha=gamma)
            self.last_dist = flat([p - c for p, c in zip(self.params, self.center)]).norm().item()
        else:
            for p, u in zip(self.params, us):
                p.add_(u, alpha=-gamma * R)
            self.project_()
            self.last_dist = flat([p - c for p, c in zip(self.params, self.center)]).norm().item()
        return None

    def state_dict(self):
        sd = super().state_dict()
        sd["ball"] = dict(mode=self.mode, center=[c.cpu() for c in self.center],
                          radius=self.radius, eta1=self.eta1, eps_norm=self.eps_norm,
                          t=self.t, zero_direction_count=self.zero_direction_count,
                          recenter=self.recenter, recenter_count=self.recenter_count)
        return sd

    def load_state_dict(self, sd):
        sd = dict(sd)
        ball = sd.pop("ball")
        super().load_state_dict(sd)
        assert ball["mode"] == self.mode
        self.center = [c.to(p.device) for c, p in zip(ball["center"], self.params)]
        self.radius = ball["radius"]
        self.eta1 = ball["eta1"]
        self.eps_norm = ball["eps_norm"]
        self.t = ball["t"]
        self.zero_direction_count = ball["zero_direction_count"]
        self.recenter = ball.get("recenter", 0)
        self.recenter_count = ball.get("recenter_count", 0)


class SplitOptimizer:
    """Critic: Adam (reference PPO settings); actor: BallActorOptimizer.

    Exposes the minimal Optimizer interface used by the reference PPO.learn():
    zero_grad(), step(), and param_groups[0]["lr"] (annealed -> critic lr only).
    """

    def __init__(self, critic_opt, actor_opt):
        self.critic_opt = critic_opt
        self.actor_opt = actor_opt
        self.step_calls = 0

    @property
    def param_groups(self):
        return self.critic_opt.param_groups

    def zero_grad(self, set_to_none=True):
        self.critic_opt.zero_grad(set_to_none=set_to_none)
        self.actor_opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.step_calls += 1
        self.critic_opt.step()
        self.actor_opt.step()

    def state_dict(self):
        return dict(critic=self.critic_opt.state_dict(), actor=self.actor_opt.state_dict(),
                    step_calls=self.step_calls)

    def load_state_dict(self, sd):
        self.critic_opt.load_state_dict(sd["critic"])
        self.actor_opt.load_state_dict(sd["actor"])
        self.step_calls = sd["step_calls"]


class CountingAdam(torch.optim.Adam):
    """Reference Adam with a step counter (for the PPO-Adam branch)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.step_calls = 0

    def step(self, closure=None):
        self.step_calls += 1
        return super().step(closure)

    def state_dict(self):
        sd = super().state_dict()
        sd["step_calls"] = self.step_calls
        return sd

    def load_state_dict(self, sd):
        sd = dict(sd)
        self.step_calls = sd.pop("step_calls", 0)
        super().load_state_dict(sd)
