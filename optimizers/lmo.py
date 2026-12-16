"""Linear minimization oracles  beta(pi) = argmin_{s in C} <pi, s>.

Every oracle acts on ONE block: a list of tensors that together form the vector
the constraint set is defined on (for the optimizer, one torch param_group).
A product set C = C_1 x ... x C_N has a separable LMO, so a multi-agent problem
with theta = (theta_1, ..., theta_N) and C = prod_i C_i is handled by giving
each agent its own param_group -- no cross-block coupling is needed.

    L2Ball(R)       C = {x : ||x||_2 <= R}      s = -R pi / ||pi||_2
    LinfBall(R)     C = {x : ||x||_inf <= R}    s_i = -R sign(pi_i)      (Lion-like)
    SpectralBall(R) C = prod_W {sigma_max(W) <= R}  s = -R U V^T       (Muon-like)
    Simplex()       C = Delta (per tensor row)  s = e_{argmin pi}

`Simplex` is not used for networks.  It is here so that `sanity_check.py` can
run the SAME optimizer class in the exact setting of the paper -- a matrix game
on a product of simplices, where (FW) with gamma_k = 1/k IS fictitious play --
and verify the implementation where the theorem really applies.

Each oracle also provides

    project(xs)          in-place map into C (used once, on x_0, because the
                         paper requires x_0 in C; a network initialisation is
                         generally not)
    support(pi)          min_{s in C} <pi, s>, so that the Frank-Wolfe gap
                         V(x) = <F(x), x> - min_s <F(x), s> is computed without
                         materialising s twice

When pi = 0 every point of C is a minimiser.  Following section 7 of the design
note we return s = x (the current point), i.e. the step does nothing.
"""

from __future__ import annotations

from typing import List, Sequence

import torch

Tensors = Sequence[torch.Tensor]


def _dot(a: Tensors, b: Tensors) -> torch.Tensor:
    return sum((x * y).sum() for x, y in zip(a, b))


# Below this, float32 squares of the entries start to underflow (x*x < 1e-38 for
# |x| < 1e-19), so sqrt(sum x^2) UNDER-estimates ||x|| and -R x/||x|| leaves the
# ball.  Observed: FW + momentum on rps, deterministic policy, D_k ~ 1e-25,
# ||theta|| reached 1.64 R.  Normal-sized vectors keep the plain formula, so
# runs that never hit the regime are bit-for-bit unchanged.
_SAFE_NORM = 1e-15


def _norm2(a: Tensors) -> torch.Tensor:
    n = torch.sqrt(sum((x * x).sum() for x in a))
    if float(n) >= _SAFE_NORM:
        return n
    m = max(float(x.abs().max()) for x in a) if len(a) else 0.0
    if m == 0.0:
        return n
    return m * torch.sqrt(sum(((x / m) * (x / m)).sum() for x in a))


class LMO:
    name = "lmo"

    def __call__(self, grads: Tensors, xs: Tensors) -> List[torch.Tensor]:
        raise NotImplementedError

    def project(self, xs: Tensors) -> None:
        raise NotImplementedError

    def support(self, grads: Tensors) -> torch.Tensor:
        raise NotImplementedError

    def contains(self, xs: Tensors, tol: float = 1e-5) -> bool:
        raise NotImplementedError


class L2Ball(LMO):
    name = "l2"

    def __init__(self, radius: float):
        if radius <= 0:
            raise ValueError("radius must be > 0")
        self.R = float(radius)

    def __call__(self, grads, xs):
        g = _norm2(grads)
        if float(g) == 0.0:
            return [x.detach().clone() for x in xs]
        if float(g) >= _SAFE_NORM:
            return [-self.R * gr / g for gr in grads]
        # tiny operator: rescale first so that the vertex has norm exactly R
        m = max(float(gr.abs().max()) for gr in grads)
        u = [gr / m for gr in grads]
        un = _norm2(u)
        return [-self.R * x / un for x in u]

    def project(self, xs):
        n = float(_norm2(xs))
        if n > self.R:
            for x in xs:
                x.mul_(self.R / n)

    def support(self, grads):
        return -self.R * _norm2(grads)

    def contains(self, xs, tol=1e-5):
        return float(_norm2(xs)) <= self.R * (1.0 + tol)


class LinfBall(LMO):
    name = "linf"

    def __init__(self, radius: float):
        if radius <= 0:
            raise ValueError("radius must be > 0")
        self.R = float(radius)

    def __call__(self, grads, xs):
        # sign(0) = 0 would put a coordinate at the centre; keep x there instead
        out = []
        for gr, x in zip(grads, xs):
            s = -self.R * torch.sign(gr)
            out.append(torch.where(gr == 0, x.detach(), s))
        return out

    def project(self, xs):
        for x in xs:
            x.clamp_(-self.R, self.R)

    def support(self, grads):
        return -self.R * sum(gr.abs().sum() for gr in grads)

    def contains(self, xs, tol=1e-5):
        return all(float(x.abs().max()) <= self.R * (1.0 + tol) for x in xs)


class Simplex(LMO):
    """Each tensor is a probability vector (1-D) or a stack of them (rows)."""

    name = "simplex"

    def __call__(self, grads, xs):
        out = []
        for gr in grads:
            g2 = gr.reshape(-1, gr.shape[-1])
            s = torch.zeros_like(g2)
            s[torch.arange(g2.shape[0]), g2.argmin(dim=-1)] = 1.0   # lexicographic ties
            out.append(s.reshape(gr.shape))
        return out

    def project(self, xs):
        for x in xs:
            x2 = x.reshape(-1, x.shape[-1])
            u, _ = torch.sort(x2, dim=-1, descending=True)
            css = u.cumsum(-1) - 1.0
            idx = torch.arange(1, x2.shape[-1] + 1, dtype=x.dtype, device=x.device)
            rho = ((u - css / idx) > 0).sum(-1, keepdim=True)
            theta = css.gather(-1, rho - 1) / rho.to(x.dtype)
            x.copy_(torch.clamp(x2 - theta, min=0.0).reshape(x.shape))

    def support(self, grads):
        return sum(gr.reshape(-1, gr.shape[-1]).min(-1).values.sum() for gr in grads)

    def contains(self, xs, tol=1e-5):
        for x in xs:
            x2 = x.reshape(-1, x.shape[-1])
            if float(x2.min()) < -tol or float((x2.sum(-1) - 1).abs().max()) > tol:
                return False
        return True


class SpectralBall(LMO):
    """Product over the tensors of a block of spectral-norm balls of radius R.

    Matrices (2-D weights):  C = {W : sigma_max(W) <= R},  s = -R U V^T  where
    pi = U S V^T is a reduced SVD -- the Muon direction (Sfyraki & Wang 2025;
    Pethick et al. 2025).  The dual norm is the nuclear norm, so
    min_{s in C} <pi, s> = -R ||pi||_*.  Vectors (biases): the spectral norm of
    a vector is its L2 norm, so they get the L2 ball of the same radius.
    Each tensor is its own ball; the block is their product.
    """

    name = "spectral"

    def __init__(self, radius: float):
        if radius <= 0:
            raise ValueError("radius must be > 0")
        self.R = float(radius)

    @staticmethod
    def _is_mat(t: torch.Tensor) -> bool:
        return t.dim() >= 2

    def __call__(self, grads, xs):
        out = []
        for gr, x in zip(grads, xs):
            if self._is_mat(gr):
                g2 = gr.reshape(gr.shape[0], -1)
                if float(g2.abs().max()) == 0.0:
                    out.append(x.detach().clone())
                    continue
                U, _, Vh = torch.linalg.svd(g2, full_matrices=False)
                out.append((-self.R * (U @ Vh)).reshape(gr.shape))
            else:
                n = _norm2([gr])
                out.append(x.detach().clone() if float(n) == 0.0 else -self.R * gr / n)
        return out

    def project(self, xs):
        for x in xs:
            if self._is_mat(x):
                x2 = x.reshape(x.shape[0], -1)
                U, S, Vh = torch.linalg.svd(x2, full_matrices=False)
                x.copy_((U @ torch.diag(S.clamp(max=self.R)) @ Vh).reshape(x.shape))
            else:
                n = float(_norm2([x]))
                if n > self.R:
                    x.mul_(self.R / n)

    def support(self, grads):
        tot = 0.0
        for gr in grads:
            if self._is_mat(gr):
                tot = tot + torch.linalg.matrix_norm(gr.reshape(gr.shape[0], -1), ord="nuc")
            else:
                tot = tot + _norm2([gr])
        return -self.R * tot

    def contains(self, xs, tol=1e-5):
        for x in xs:
            if self._is_mat(x):
                sig = float(torch.linalg.matrix_norm(x.reshape(x.shape[0], -1), ord=2))
            else:
                sig = float(_norm2([x]))
            if sig > self.R * (1.0 + tol):
                return False
        return True


def make_lmo(name: str, radius: float = 1.0) -> LMO:
    if name == "l2":
        return L2Ball(radius)
    if name == "linf":
        return LinfBall(radius)
    if name == "spectral":
        return SpectralBall(radius)
    if name == "simplex":
        return Simplex()
    raise KeyError("unknown lmo %r; have ['l2', 'linf', 'spectral', 'simplex']" % name)
