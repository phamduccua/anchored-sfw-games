"""Section-5 checks for direction 2.  Run: python -m pytest -q direction2/tests"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from direction2.actor_optimizers import BallActorOptimizer, project_ball_, flat  # noqa: E402

TOL = 1e-5


def mk(vals):
    return [torch.nn.Parameter(torch.tensor(v, dtype=torch.float64)) for v in vals]


def adam_dir(gs, t, ms, vs, b1=0.9, b2=0.999, eps=1e-5):
    ds = []
    for i, g in enumerate(gs):
        ms[i] = b1 * ms[i] + (1 - b1) * g
        vs[i] = b2 * vs[i] + (1 - b2) * g * g
        mh, vh = ms[i] / (1 - b1 ** t), vs[i] / (1 - b2 ** t)
        ds.append(mh / (np.sqrt(vh) + eps))
    return ds


def reference_step(mode, theta, c, R, eta1, gs, t, ms, vs):
    """Literal transcription of the protocol formulas in numpy (one block)."""
    d = np.concatenate([x.ravel() for x in adam_dir(gs, t, ms, vs)])
    th = np.concatenate([x.ravel() for x in theta])
    cc = np.concatenate([x.ravel() for x in c])
    nd = np.linalg.norm(d)
    u = np.zeros_like(d) if nd < 1e-12 else d / nd
    gamma = min(1.0, eta1 / math.sqrt(t + 1))
    if mode == "sgfw":
        new = (1 - gamma) * th + gamma * (cc - R * u)
    else:
        y = th - gamma * R * u
        dist = np.linalg.norm(y - cc)
        new = y if dist <= R else cc + (y - cc) * R / dist
    return new


THETA = [np.array([[0.3, -1.2], [0.5, 2.0]]), np.array([0.7, -0.4])]
GRADS = [[np.array([[1.0, -2.0], [0.5, 0.1]]), np.array([0.3, -0.9])],
         [np.array([[-0.2, 0.4], [1.5, -0.3]]), np.array([0.0, 2.0])],
         [np.array([[0.0, 0.0], [0.0, 0.0]]), np.array([0.0, 0.0])]]


@pytest.mark.parametrize("mode", ["sgfw", "projected"])
@pytest.mark.parametrize("centre", ["zero", "theta0"])
@pytest.mark.parametrize("R", [0.5, 2.0, 50.0])  # theta0 outside / on the edge / inside
@pytest.mark.parametrize("eta1", [0.3, 1.0])
def test_step_matches_formula(mode, centre, R, eta1):
    params = mk([x.copy() for x in THETA])
    c = [torch.zeros_like(p) for p in params] if centre == "zero" else [p.detach().clone() for p in params]
    opt = BallActorOptimizer(params, mode, c, R, eta1)
    opt.project_()
    th = [p.detach().numpy().copy() for p in params]
    cn = [x.numpy() for x in opt.center]
    ms = [np.zeros_like(x) for x in THETA]
    vs = [np.zeros_like(x) for x in THETA]
    for t, gs in enumerate(GRADS, start=1):
        for p, g in zip(params, gs):
            p.grad = torch.tensor(g)
        expected = reference_step(mode, th, cn, R, eta1, gs, t, ms, vs)
        opt.step()
        got = flat([p.detach() for p in params]).numpy()
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)
        th = [p.detach().numpy().copy() for p in params]
        dist = np.linalg.norm(got - np.concatenate([x.ravel() for x in cn]))
        assert dist <= R + TOL
    # the zero gradient at t=3 still has non-zero Adam momentum, so d_3 != 0
    assert opt.zero_direction_count == 0
    assert opt.t == len(GRADS)


def test_zero_gradient_counted_and_no_nan():
    params = mk([x.copy() for x in THETA])
    opt = BallActorOptimizer(params, "sgfw", [p.detach().clone() for p in params], 1.0, 1.0)
    for p in params:
        p.grad = torch.zeros_like(p)
    opt.step()
    assert opt.zero_direction_count == 1
    assert all(torch.isfinite(p).all() for p in params)


@pytest.mark.parametrize("centre", ["zero", "theta0"])
def test_same_moments_and_direction_before_branching(centre):
    pa, pb = mk([x.copy() for x in THETA]), mk([x.copy() for x in THETA])
    ca = [torch.zeros_like(p) for p in pa] if centre == "zero" else [p.detach().clone() for p in pa]
    cb = [x.clone() for x in ca]
    oa = BallActorOptimizer(pa, "sgfw", ca, 3.0, 0.3)
    ob = BallActorOptimizer(pb, "projected", cb, 3.0, 0.3)
    assert oa.radius == ob.radius and all(torch.equal(x, y) for x, y in zip(oa.center, ob.center))
    for p, q, g in zip(pa, pb, GRADS[0]):
        p.grad = torch.tensor(g)
        q.grad = torch.tensor(g)
    oa.t += 1
    ob.t += 1
    da, db = oa.direction(), ob.direction()
    for x, y in zip(da, db):
        assert torch.equal(x, y)
    for p, q in zip(pa, pb):
        assert torch.equal(oa.state[p]["exp_avg"], ob.state[q]["exp_avg"])
        assert torch.equal(oa.state[p]["exp_avg_sq"], ob.state[q]["exp_avg_sq"])


@pytest.mark.parametrize("method", ["adam", "sgfw", "projected"])
def test_first_step_decreases_convex_loss(method):
    torch.manual_seed(0)
    target = torch.randn(20, dtype=torch.float64)
    w = torch.nn.Parameter(target + 0.5 * torch.randn(20, dtype=torch.float64))
    loss = lambda: ((w - target) ** 2).sum()  # noqa: E731
    if method == "adam":
        opt = torch.optim.Adam([w], lr=1e-2, eps=1e-5)
    else:
        # centre at the optimum, ball wide enough to contain w: the step must decrease the loss
        opt = BallActorOptimizer([w], method, [target.clone()], 10.0, 0.05)
    l0 = loss().item()
    opt.zero_grad()
    loss().backward()
    opt.step()
    assert loss().item() < l0


def test_projection_function():
    p = mk([np.array([3.0, 4.0])])
    d = project_ball_(p, [torch.zeros(2, dtype=torch.float64)], 1.0)
    assert abs(d - 5.0) < 1e-12
    np.testing.assert_allclose(p[0].detach().numpy(), [0.6, 0.8])
    q = mk([np.array([0.3, 0.4])])
    project_ball_(q, [torch.zeros(2, dtype=torch.float64)], 1.0)
    np.testing.assert_allclose(q[0].detach().numpy(), [0.3, 0.4])


def test_state_dict_roundtrip():
    params = mk([x.copy() for x in THETA])
    opt = BallActorOptimizer(params, "projected", [torch.zeros_like(p) for p in params], 2.0, 0.3)
    for g in GRADS[:2]:
        for p, x in zip(params, g):
            p.grad = torch.tensor(x)
        opt.step()
    import copy
    sd = copy.deepcopy(opt.state_dict())  # as if written to disk
    params2 = mk([p.detach().numpy().copy() for p in params])
    opt2 = BallActorOptimizer(params2, "projected", [torch.ones_like(p) for p in params2], 9.0, 1.0)
    opt2.load_state_dict(sd)
    assert opt2.t == 2 and opt2.radius == 2.0 and opt2.eta1 == 0.3
    for p, x in zip(params + params2, GRADS[0] + GRADS[0]):
        p.grad = torch.tensor(x)
    opt.step()
    opt2.step()
    for p, q in zip(params, params2):
        assert torch.equal(p, q)


# ------------------------------------------------------- exploratory: moving anchor

@pytest.mark.parametrize("mode", ["sgfw", "projected"])
def test_recenter_matches_reference(mode):
    """K=2: centre jumps to theta_t after steps 2 and 4; t (gamma clock) is not reset."""
    K, R, eta1 = 2, 0.8, 1.0
    params = mk([x.copy() for x in THETA])
    opt = BallActorOptimizer(params, mode, [p.detach().clone() for p in params], R, eta1, recenter=K)
    th = [x.copy() for x in THETA]
    c = [x.copy() for x in THETA]
    ms = [np.zeros_like(x) for x in THETA]
    vs = [np.zeros_like(x) for x in THETA]
    seq = [GRADS[0], GRADS[1], GRADS[0], GRADS[1], GRADS[0]]
    for t, gs in enumerate(seq, start=1):
        if t > 1 and (t - 1) % K == 0:
            c = [x.copy() for x in th]
        new = reference_step(mode, th, c, R, eta1, gs, t, ms, vs)
        sizes = [x.size for x in THETA]
        th = [new[sum(sizes[:i]):sum(sizes[:i + 1])].reshape(THETA[i].shape) for i in range(len(THETA))]
        for p, x in zip(params, gs):
            p.grad = torch.tensor(x)
        opt.step()
        got = flat([p.detach() for p in params]).numpy()
        assert np.allclose(got, new, atol=1e-12), (t, got, new)
        assert flat([p - cc for p, cc in zip(params, opt.center)]).norm().item() <= R + TOL
    assert opt.t == 5 and opt.recenter_count == 2


@pytest.mark.parametrize("mode", ["sgfw", "projected"])
def test_recenter_zero_is_frozen_rule(mode):
    """recenter=0 (default) is bitwise the frozen-protocol optimizer (= K larger than the run)."""
    outs = []
    for K in (0, 10_000):
        params = mk([x.copy() for x in THETA])
        opt = BallActorOptimizer(params, mode, [p.detach().clone() for p in params], 0.8, 1.0, recenter=K)
        for gs in GRADS * 3:
            for p, x in zip(params, gs):
                p.grad = torch.tensor(x)
            opt.step()
        outs.append(flat([p.detach() for p in params]))
        assert opt.recenter_count == 0
    assert torch.equal(outs[0], outs[1])


def test_recenter_state_dict_roundtrip():
    import copy
    params = mk([x.copy() for x in THETA])
    opt = BallActorOptimizer(params, "sgfw", [p.detach().clone() for p in params], 0.8, 1.0, recenter=2)
    for gs in GRADS[:2] * 2:
        for p, x in zip(params, gs):
            p.grad = torch.tensor(x)
        opt.step()
    sd = copy.deepcopy(opt.state_dict())
    params2 = mk([p.detach().numpy().copy() for p in params])
    opt2 = BallActorOptimizer(params2, "sgfw", [torch.zeros_like(p) for p in params2], 0.8, 1.0)
    opt2.load_state_dict(sd)
    assert opt2.recenter == 2 and opt2.recenter_count == opt.recenter_count
    for c1, c2 in zip(opt.center, opt2.center):
        assert torch.equal(c1, c2)
    for gs in GRADS[:2] * 2:
        for p, q, x in zip(params, params2, gs):
            p.grad = torch.tensor(x)
            q.grad = torch.tensor(x)
        opt.step()
        opt2.step()
    for p, q in zip(params, params2):
        assert torch.equal(p, q)


# --------------------------------------------------------------- trainer-level

def build(method, seed=7, centre="theta0", r=1.0, eta1=0.3, tmp="/tmp"):
    from direction2.run import Trainer, parse_args
    args = ["--method", method, "--seed", str(seed), "--max-steps", "2048", "--out", str(tmp),
            "--device", "cuda" if torch.cuda.is_available() else "cpu"]
    if method in ("ppo_sgfw", "ppo_projected"):
        args += ["--r", str(r), "--eta1", str(eta1), "--centre", centre]
    tr = Trainer(parse_args(args))
    tr.build()
    return tr


def test_same_seed_same_init_across_branches(tmp_path):
    trs = {m: build(m, tmp=tmp_path) for m in ["ppo_adam", "ppo_sgfw", "ppo_projected"]}
    hashes = {m: t.init_hash_raw for m, t in trs.items()}
    assert len(set(hashes.values())) == 1, hashes
    # c = theta0: projection is the identity (theta_raw_0 is the centre)
    for m in ["ppo_sgfw", "ppo_projected"]:
        assert trs[m].actor_init_hash_raw == trs[m].actor_init_hash_proj
    assert trs["ppo_sgfw"].ball == trs["ppo_projected"].ball
    assert trs["ppo_sgfw"].ball["dist_raw0_to_centre"] == 0.0
    # different seed -> different init
    assert build("ppo_adam", seed=8, tmp=tmp_path).init_hash_raw != hashes["ppo_adam"]


def test_zero_centre_projection_changes_init_identically(tmp_path):
    a = build("ppo_sgfw", centre="zero", r=0.25, tmp=tmp_path)
    b = build("ppo_projected", centre="zero", r=0.25, tmp=tmp_path)
    assert a.actor_init_hash_raw == b.actor_init_hash_raw
    assert a.actor_init_hash_proj == b.actor_init_hash_proj != a.actor_init_hash_raw
    assert abs(a.actor_dist() - a.ball["R"]) < 1e-3 * a.ball["R"]


def test_critic_untouched_by_ball(tmp_path):
    from direction2.actor_optimizers import SplitOptimizer
    tr = build("ppo_sgfw", tmp=tmp_path)
    opt = tr.agent.optimizer
    assert isinstance(opt, SplitOptimizer)
    actor_ids = {id(p) for p in tr.agent.network.actor.parameters()}
    critic_ids = {id(p) for p in tr.agent.network.critic.parameters()}
    assert {id(p) for p in opt.actor_opt.params} == actor_ids
    assert {id(p) for g in opt.critic_opt.param_groups for p in g["params"]} == critic_ids
    assert set(id(p) for p in tr.agent.parameters()) == actor_ids | critic_ids


# ---------------------------------------------------------- short runs (subprocess)

PY = sys.executable


def run(args, tmp):
    cmd = [PY, os.path.join(REPO, "direction2", "run.py"), "--out", str(tmp)] + args
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return out.stdout


def summary(tmp, run_id):
    with open(os.path.join(tmp, run_id, "summary.json")) as f:
        return json.load(f)


BASE = ["--method", "ppo_sgfw", "--r", "1", "--eta1", "0.3", "--seed", "11", "--max-steps", "40000",
        "--milestones", "20000"]


def test_rerun_same_seed_bitwise(tmp_path):
    run(BASE + ["--run-id", "a"], tmp_path)
    run(BASE + ["--run-id", "b"], tmp_path)
    sa, sb = summary(tmp_path, "a"), summary(tmp_path, "b")
    assert sa["final_network_hash"] == sb["final_network_hash"]
    assert sa["minibatch_backward"] == sb["minibatch_backward"]


def test_resume_equals_uninterrupted(tmp_path):
    run(BASE + ["--run-id", "full"], tmp_path)
    run(BASE + ["--run-id", "res", "--stop-after-steps", "20000"], tmp_path)
    assert not os.path.exists(os.path.join(tmp_path, "res", "summary.json"))
    run(BASE + ["--run-id", "res", "--resume"], tmp_path)
    a, b = summary(tmp_path, "full"), summary(tmp_path, "res")
    assert a["final_network_hash"] == b["final_network_hash"]
    for k in ["env_step", "rollouts", "minibatch_backward", "actor_updates", "critic_updates"]:
        assert a[k] == b[k]


def test_counters_equal_sgfw_projected(tmp_path):
    common = ["--r", "1", "--eta1", "0.3", "--seed", "12", "--max-steps", "20000"]
    run(["--method", "ppo_sgfw", "--run-id", "f"] + common, tmp_path)
    run(["--method", "ppo_projected", "--run-id", "p"] + common, tmp_path)
    a, b = summary(tmp_path, "f"), summary(tmp_path, "p")
    for k in ["env_step", "rollouts", "ppo_learn_calls", "minibatch_backward", "actor_updates", "critic_updates"]:
        assert a[k] == b[k], k
    assert a["final_actor_hash"] != b["final_actor_hash"]  # branches do diverge


# ----------------------------------------------------------------- exact evaluator

@pytest.fixture(scope="module")
def pttt():
    from direction2.evaluate import get_traverser
    return get_traverser("classical_phantom_ttt")


def test_zero_logits_equal_uniform(pttt):
    from algorithms.eas_exploitability import build_probability_table, get_legality_indicies

    class Zero(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 9)

    unif = pttt.construct_uniform_strategies()
    for pl in (0, 1):
        info = pttt.compute_openspiel_infostates(pl)
        probs = build_probability_table(Zero(), info, get_legality_indicies("classical_phantom_ttt"), "sto").numpy()
        assert probs.shape == unif[pl].shape
        np.testing.assert_allclose(probs, unif[pl], atol=1e-6)
        np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-6)
        legal = info[:, :9] == 1
        assert np.all(probs[~legal] == 0)
    r_ref = pttt.ev_and_exploitability(*unif)
    from direction2.evaluate import OnDevice, compute_exploitability
    ev0, e0, e1 = compute_exploitability(OnDevice(Zero(), "cpu"), OnDevice(Zero(), "cpu"), pttt,
                                         game_name="classical_phantom_ttt")
    # adapter builds float32 probability tables: agreement to float32 precision
    assert abs(ev0 - r_ref.ev0) < 1e-6 and abs(e0 - r_ref.expl[0]) < 1e-6 and abs(e1 - r_ref.expl[1]) < 1e-6


def test_trained_like_actor_valid_and_nonneg(pttt, tmp_path):
    from algorithms.eas_exploitability import build_probability_table, get_legality_indicies
    from direction2.evaluate import evaluate_actor
    tr = build("ppo_adam", seed=3, tmp=tmp_path)
    actor = tr.agent.network.actor
    with torch.no_grad():  # make the policy far from uniform
        for p in actor.parameters():
            p.mul_(30.0)
    res = evaluate_actor(actor, pttt, "classical_phantom_ttt")
    assert res["nashconv"] >= -1e-9
    assert abs(res["nashconv"] - 2 * res["exploitability"]) < 1e-12
    from direction2.evaluate import OnDevice
    for pl in (0, 1):
        info = pttt.compute_openspiel_infostates(pl)
        probs = build_probability_table(OnDevice(actor, next(actor.parameters()).device), info,
                                        get_legality_indicies("classical_phantom_ttt"), "sto").numpy()
        np.testing.assert_allclose(probs.sum(1), 1.0, atol=1e-6)
        assert np.all(probs[info[:, :9] != 1] == 0)
        assert pttt.is_valid_strategy(pl, probs.astype(np.float64))
