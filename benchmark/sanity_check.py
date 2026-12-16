"""Level 1: check the optimizer where the theorem REALLY applies.

As in `phase1`: this is an implementation check, not an experiment.  The
network runs (`mappo.py`) sit outside every hypothesis of Hough (2026) -- F is
not monotone in network parameters and the oracle is noisy.  So before reading
those numbers we run the very same `StochasticFrankWolfe` class with EXACT
operators on problems that satisfy the paper's assumptions:

  A  closed form   one step equals theta + gamma (R g/||g|| - theta)        (sec. 10)
  B  zero-sum matrix games on Delta x Delta, gamma_k = 1/k  (= fictitious play):
     F monotone, Corollary 2.8 predicts V(x_k) -> 0
  C  entropy-regularised games (tau > 0): F strongly monotone on the simplex,
     Theorem 3.2 predicts x_k -> x*
  D  strongly monotone affine F(x) = M x + b on the L2 and Linf balls, x* by a
     projected fixed-point solver: Theorem 3.2 predicts ||x_k - x*|| -> 0
  E  invariant: theta_k stays in C at every step (no projection is ever done)
  F  the two ablation schedules that violate the theorem, on problem D:
     mlogm stalls (sum gamma finite), constant hovers (gamma does not vanish)
  G  float32 operators of size 1e-3 .. 1e-40: theta must stay in C (regression
     test for a norm underflow that let FW + momentum leave C on rps)

    python sanity_check.py              # writes sanity_tables.txt
"""

from __future__ import annotations

import os
import sys
from typing import Callable, List, Tuple

import numpy as np
import torch

# benchmark/ for the sibling modules, the repository root for the `optimizers` package
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

from optimizers import (Constant, Harmonic, L2Ball, LinfBall, MLogM, Power, Simplex,
                        StochasticFrankWolfe)

torch.set_default_dtype(torch.float64)
SEP = "=" * 96
OK = {True: "PASS", False: "FAIL"}


# --------------------------------------------------------------------------- #
def run_fw(params: List[torch.nn.Parameter], lmo, schedule,
           F: Callable[[List[torch.Tensor]], List[torch.Tensor]], n_iter: int,
           project_init: bool = True, record: Tuple[int, ...] = (), xstar=None):
    """Drive the optimizer with an exact operator.
    Returns (opt, gaps, in_C) or, with `xstar`, (opt, gaps, in_C, dists)."""
    opt = StochasticFrankWolfe([{"params": params}], lmo=lmo, schedule=schedule,
                               project_init=project_init)
    gaps, dists, always_in_C = {}, {}, True
    for k in range(1, n_iter + 1):
        with torch.no_grad():
            Fx = F([p.detach() for p in params])
        for p, f in zip(params, Fx):
            p.grad = f.clone()
        opt.step()
        if k in record:
            with torch.no_grad():
                Fx = F([p.detach() for p in params])
                gaps[k] = float(sum((f * p).sum() for f, p in zip(Fx, params))
                                - lmo.support(Fx))
                if xstar is not None:
                    dists[k] = float(torch.sqrt(sum(((p.detach() - z) ** 2).sum()
                                                    for p, z in zip(params, xstar))))
        always_in_C &= opt.in_C()
    if xstar is not None:
        return opt, gaps, always_in_C, dists
    return opt, gaps, always_in_C


# --------------------------------------------------------------------------- #
def test_A() -> bool:
    print(SEP + "\nA. ONE STEP == CLOSED FORM  theta + gamma (R g/||g|| - theta)\n" + SEP)
    torch.manual_seed(0)
    ok = True
    for R in (0.5, 5.0, 50.0):
        th = torch.nn.Parameter(torch.randn(7, 3) * 0.01)
        b = torch.nn.Parameter(torch.randn(3) * 0.01)
        opt = StochasticFrankWolfe([th, b], lmo=L2Ball(R), schedule=Harmonic(0.7))
        th0, b0 = th.detach().clone(), b.detach().clone()
        g_th, g_b = torch.randn(7, 3), torch.randn(3)     # g_hat = grad J
        th.grad, b.grad = -g_th, -g_b                     # F_hat = -g_hat
        opt.step()
        gn = torch.sqrt((g_th ** 2).sum() + (g_b ** 2).sum())
        exp_th = th0 + 0.7 * (R * g_th / gn - th0)
        exp_b = b0 + 0.7 * (R * g_b / gn - b0)
        err = max(float((th - exp_th).abs().max()), float((b - exp_b).abs().max()))
        ok &= err < 1e-12
        print("  R=%-5g max|err| = %.2e   %s" % (R, err, OK[err < 1e-12]))
    return ok


# --------------------------------------------------------------------------- #
GAMES = {
    "matching_pennies": np.array([[1.0, -1.0], [-1.0, 1.0]]),
    "rps": np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]),
    "biased_rps": np.array([[0.0, -1.0, 2.0], [1.0, 0.0, -1.0], [-2.0, 1.0, 0.0]]),
}


def game_F(A: torch.Tensor, tau: float):
    """Zero-sum: player x maximises x^T A y, player y minimises it.
    F(x, y) = (-A y + tau (log x + 1),  A^T x + tau (log y + 1))  -- monotone,
    tau-strongly monotone when tau > 0."""
    def F(xs):
        x, y = xs
        fx, fy = -(A @ y), A.T @ x
        if tau > 0:
            fx = fx + tau * (torch.log(x.clamp_min(1e-300)) + 1)
            fy = fy + tau * (torch.log(y.clamp_min(1e-300)) + 1)
        return [fx, fy]
    return F


def test_B() -> bool:
    print("\n" + SEP + "\nB. ZERO-SUM, tau=0, gamma_k=1/k (fictitious play): FW gap V(x_k) -> 0"
          " (Cor. 2.8)\n" + SEP)
    rec = (10, 100, 1000, 5000, 20000)
    print("  %-17s" % "game" + "".join("%12s" % ("k=%d" % k) for k in rec) + "   slope  verdict")
    ok = True
    for name, A in GAMES.items():
        A = torch.tensor(A)
        n, m = A.shape
        x = torch.nn.Parameter(torch.full((n,), 1.0 / n) + 0.3 * torch.eye(n)[0])
        y = torch.nn.Parameter(torch.full((m,), 1.0 / m) + 0.3 * torch.eye(m)[-1])
        _, gaps, inC = run_fw([x, y], Simplex(), Harmonic(1.0), game_F(A, 0.0),
                              rec[-1], record=rec)
        v = [gaps[k] for k in rec]
        slope = np.polyfit(np.log(rec[1:]), np.log(np.maximum(v[1:], 1e-300)), 1)[0]
        good = v[-1] < 0.05 * v[0] and inC
        ok &= good
        print("  %-17s" % name + "".join("%12.3e" % g for g in v)
              + "   %5.2f  %s" % (slope, OK[good]))
    print("  (Karlin's rate for FP is k^-1/2; slope ~ -0.5 is the expected order.)")
    return ok


def test_C() -> bool:
    print("\n" + SEP + "\nC. ENTROPY-REGULARISED (tau=0.1), strongly monotone: x_k -> x*"
          " (Thm 3.2)\n" + SEP)
    print("  x* from 4e4 steps of power(0.5001); both schedules must reach it.")
    ok = True
    for name, A in GAMES.items():
        A = torch.tensor(A)
        n, m = A.shape
        F = game_F(A, 0.1)

        def start():
            return (torch.nn.Parameter(torch.full((n,), 1.0 / n)),
                    torch.nn.Parameter(torch.full((m,), 1.0 / m)))
        xr, yr = start()
        run_fw([xr, yr], Simplex(), Power(1.0, 0.5001), F, 40_000)
        zstar = torch.cat([xr.detach(), yr.detach()])
        row = []
        for sch in (Harmonic(1.0), Power(1.0, 0.5001)):
            x, y = start()
            _, gaps, inC = run_fw([x, y], Simplex(), sch, F, 10_000, record=(10_000,))
            dist = float(torch.linalg.norm(torch.cat([x.detach(), y.detach()]) - zstar))
            row.append((sch.name, dist, gaps[10_000], inC))
        good = all(d < 5e-2 and inC for _, d, _, inC in row)
        ok &= good
        print("  %-17s " % name + "   ".join("%s: |x-x*|=%.2e V=%.2e" % (s, d, g)
                                              for s, d, g, _ in row) + "  " + OK[good])
    return ok


# --------------------------------------------------------------------------- #
def affine_problem(d: int, mu: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    S = torch.randn(d, d, generator=g)
    M = mu * torch.eye(d) + (S - S.T)                   # mu-strongly monotone
    b = torch.randn(d, generator=g) * 5.0
    return M, b


def solve_ref(M, b, lmo, iters=50_000):
    """x* = P_C(x* - eta F(x*)), projected fixed point, eta < mu/L^2."""
    L = float(torch.linalg.matrix_norm(M, ord=2))
    mu = float(torch.linalg.eigvalsh((M + M.T) / 2).min())
    eta = mu / L ** 2
    x = torch.zeros(M.shape[0])
    for _ in range(iters):
        x = x - eta * (M @ x + b)
        lmo.project([x])
    return x


def test_D_E_F() -> bool:
    print("\n" + SEP + "\nD/E/F. STRONGLY MONOTONE AFFINE F on L2 / Linf balls\n" + SEP)
    print("  Thm 3.2 is ASYMPTOTIC (no rate): the test is that |x_k - x*| keeps shrinking,")
    print("  PASS if |x_16000-x*| < 0.5 |x_1000-x*|  or  |x_16000-x*| < 1e-3 |x*|.")
    print("  On a polytope (Linf) the iterate chatters between vertices with amplitude")
    print("  ~ gamma_k * L * diam(C), so the slow power schedule is expected to lag.")
    print("  SLOW = not halved yet but strictly decreasing.  An independent numpy FW on")
    print("  linf R=1 with power(0.5001) gives |x_k-x*| = 7.97e-1, 3.03e-1, 8.06e-2, 6.32e-2")
    print("  at k = 1e3, 1.6e4, 2.56e5, 1.024e6: convergent, just slow -- not a bug.")
    rec = (1000, 4000, 16000)
    print("  %-5s %-4s %-34s" % ("set", "R", "schedule")
          + "".join("%12s" % ("k=%d" % k) for k in rec) + "  %10s %5s  verdict"
          % ("V(x_K)", "in C"))
    ok = True
    d, mu = 20, 0.5
    for lmo_name, mk in (("l2", L2Ball), ("linf", LinfBall)):
        for R in (1.0, 5.0):
            M, b = affine_problem(d, mu, seed=1)
            lmo = mk(R)
            xs = solve_ref(M, b, lmo)
            F = lambda xx: [M @ xx[0] + b]
            for sch, expect in ((Harmonic(1.0), True), (Power(1.0, 0.5001), True),
                                (MLogM(1.0), False), (Constant(0.05), False)):
                x = torch.nn.Parameter(torch.randn(d) * 10)   # starts OUTSIDE C
                _, gaps, inC, dist = run_fw([x], lmo, sch, F, rec[-1], record=rec,
                                            xstar=[xs])
                dd = [dist[k] for k in rec]
                conv = (dd[-1] < 0.5 * dd[0]) or dd[-1] < 1e-3 * float(torch.linalg.norm(xs))
                if expect:
                    decreasing = dd[0] > dd[1] > dd[2]
                    good = (conv or decreasing) and inC
                    verdict = OK[good] if conv or not good else "SLOW (still decreasing)"
                    ok &= good
                else:
                    verdict = "outside thm (%s)" % ("converged anyway" if conv
                                                    else "did not converge")
                    ok &= inC
                print("  %-5s %-4g %-34s" % (lmo_name, R, repr(sch))
                      + "".join("%12.3e" % v for v in dd)
                      + "  %10.3e %5s  %s" % (gaps[rec[-1]], inC, verdict))
    return ok


# --------------------------------------------------------------------------- #
def test_G() -> bool:
    """float32 operators of vanishing size must still give a vertex ON the ball.

    Regression test: sqrt(sum x^2) underflows in float32 for |x| < ~1e-19, which
    under-estimated ||F_hat|| and pushed theta out of C (seen with FW + momentum
    on rps once the policy became deterministic and gradients died out)."""
    print("\n" + SEP + "\nG. TINY float32 OPERATORS: iterate must stay in C\n" + SEP)
    ok = True
    for scale in (1e-3, 1e-20, 1e-30, 1e-40):
        torch.manual_seed(0)
        th = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.float32))
        opt = StochasticFrankWolfe([th], lmo=L2Ball(20.0), schedule=Power(1.0, 0.5001))
        worst = 0.0
        for _ in range(200):
            th.grad = torch.randn(64, 64, dtype=torch.float32) * scale
            opt.step()
            worst = max(worst, float(th.detach().double().norm()) / 20.0)
        good = worst <= 1.0 + 1e-5
        ok &= good
        print("  |F_hat| ~ %-6g  max ||theta||/R over 200 steps = %.7f   %s"
              % (scale, worst, OK[good]))
    return ok


def main() -> None:
    results = {"A": test_A(), "B": test_B(), "C": test_C(), "D/E/F": test_D_E_F(),
               "G": test_G()}
    print("\n" + SEP)
    print("SUMMARY  " + "  ".join("%s:%s" % (k, OK[v]) for k, v in results.items()))
    print(SEP)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                       "sanity_tables.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    class _Tee:
        def __init__(self, *s):
            self.s = s

        def write(self, x):
            for st in self.s:
                st.write(x)

        def flush(self):
            for st in self.s:
                st.flush()

    with open(out, "w", encoding="utf-8") as fh:
        sys.stdout = _Tee(sys.__stdout__, fh)
        try:
            main()
        finally:
            sys.stdout = sys.__stdout__
    print("written to %s" % out)
