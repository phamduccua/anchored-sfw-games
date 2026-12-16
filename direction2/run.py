"""Direction-2 launcher: PPO-Adam / PPO-SGFW / PPO-projected / MMD on PTTT or DH3.

Rollout, actor/critic networks, PPO loss, clipping, advantages, entropy, batching,
epochs, sampling and critic Adam are those of the reference IIG-RL-Benchmark
classes (algorithms.ppo.ppo.PPO / algorithms.mmd.mmd.MMD), used unmodified.
Only the *actor* optimizer is replaced for the sgfw / projected branches.

Training writes full checkpoints (actor, critic, optimizer states, RNG, env states,
counters) at the requested env-step milestones; exact evaluation is done by a
separate process (direction2/evaluate.py) unless --inline-eval is given.
"""

import argparse
import json
import os
import sys
import time

# determinism / threading must be configured before importing torch
_ap = argparse.ArgumentParser()
_ap.add_argument("--threads", type=int, default=8)
_known, _ = _ap.parse_known_args()
os.environ.setdefault("OMP_NUM_THREADS", str(_known.threads))
os.environ.setdefault("MKL_NUM_THREADS", str(_known.threads))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pyspiel  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.ppo.ppo import PPO, PPOAgent  # noqa: E402
from algorithms.mmd.mmd import MMD, MMDAgent  # noqa: E402
from open_spiel.python.rl_environment import ChanceEventSampler, Environment  # noqa: E402
from open_spiel.python.vector_env import SyncVectorEnv  # noqa: E402

from direction2 import common  # noqa: E402
from direction2.actor_optimizers import BallActorOptimizer, CountingAdam, SplitOptimizer, project_ball_  # noqa: E402

HPARAM_DIR = os.path.join(common.REPO, "best_hyperparameters", "min_final_expl_hparams")
METHODS = ("ppo_adam", "ppo_sgfw", "ppo_projected", "mmd")
PPO_KEYS = ["learning_rate", "num_envs", "num_steps", "anneal_lr", "gae", "gamma", "gae_lambda",
            "num_minibatches", "update_epochs", "norm_adv", "clip_coef", "clip_vloss", "ent_coef",
            "vf_coef", "max_grad_norm", "target_kl"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="classical_phantom_ttt")
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--centre", choices=["theta0", "zero"], default="theta0")
    ap.add_argument("--r", type=float, default=None, help="relative radius R = r * ||theta_raw_0||")
    ap.add_argument("--eta1", type=float, default=None)
    ap.add_argument("--recenter", type=int, default=0,
                    help="EXPLORATORY moving anchor: c <- theta every K actor steps (0 = frozen protocol)")
    ap.add_argument("--lr", type=float, default=None, help="override PPO lr (ppo_adam tuning)")
    ap.add_argument("--milestones", type=str, default="", help="comma list of env steps to checkpoint")
    ap.add_argument("--save-step0", action="store_true", help="save actor at step 0 (raw and projected)")
    ap.add_argument("--inline-eval", action="store_true", help="exact eval inside the training process")
    ap.add_argument("--out", default=os.path.join(common.REPO, "direction2_gpu", "runs"))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--protocol-version", default="v1")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after-steps", type=int, default=None,
                    help="testing only: simulate a crash right after the checkpoint at this step")
    ap.add_argument("--no-deterministic", action="store_true")
    return ap.parse_args(argv)


def base_hparams(game, method):
    algo = "mmd" if method == "mmd" else "ppo"
    path = os.path.join(HPARAM_DIR, algo, game, "best_hparams.yaml")
    with open(path) as f:
        hp = yaml.safe_load(f)
    return hp, os.path.relpath(path, common.REPO)


def make_run_id(a, commit):
    hp = []
    if a.method in ("ppo_sgfw", "ppo_projected"):
        hp = [f"c{a.centre}", f"r{a.r:g}", f"eta{a.eta1:g}"]
    elif a.method == "ppo_adam":
        hp = [f"lr{a.lr:g}" if a.lr is not None else "lrref"]
    return "__".join([a.game, a.method] + hp + [f"s{a.seed}", f"n{a.max_steps}", commit[:8], a.protocol_version])


def make_envs(game_str, seed, n):
    def gen(i):
        game = pyspiel.load_game(game_str)
        return Environment(game, chance_event_sampler=ChanceEventSampler(seed=seed + i))
    return SyncVectorEnv([gen(i) for i in range(n)])


def env_states(envs):
    return [dict(state=e._state.serialize() if e._state is not None else None,
                 should_reset=e._should_reset) for e in envs.envs]


def restore_env_states(envs, sts):
    for e, st in zip(envs.envs, sts):
        e._state = e._game.deserialize_state(st["state"]) if st["state"] is not None else None
        e._should_reset = st["should_reset"]
    return envs.reset(envs_to_reset=[False] * len(envs.envs))


class Trainer:
    def __init__(self, a):
        self.a = a
        if not a.no_deterministic:
            torch.use_deterministic_algorithms(True)
        torch.set_num_threads(a.threads)
        self.device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.commit = common.git_commit()
        self.run_id = a.run_id or make_run_id(a, self.commit)
        self.dir = os.path.join(a.out, self.run_id)
        self.ckdir = os.path.join(self.dir, "checkpoints")
        os.makedirs(self.ckdir, exist_ok=True)
        self.hp, self.hp_src = base_hparams(a.game, a.method)
        if a.lr is not None:
            self.hp["learning_rate"] = a.lr
        self.milestones = sorted(set([int(x) for x in a.milestones.split(",") if x] + [a.max_steps]))
        self.game_str = common.OPENSPIEL_GAMES[a.game]
        self.metrics_path = os.path.join(self.dir, "metrics.csv")
        self.t_train = 0.0
        self.t_eval = 0.0

    # ------------------------------------------------------------------ build
    def build(self):
        a, hp = self.a, self.hp
        common.set_seed(a.seed)
        self.envs = make_envs(self.game_str, a.seed, hp["num_envs"])
        game = self.envs.envs[0]._game
        self.batch_size = hp["num_envs"] * hp["num_steps"]
        self.num_updates = a.max_steps // self.batch_size + 1
        cls, agent_fn = (MMD, MMDAgent) if a.method == "mmd" else (PPO, PPOAgent)
        kw = dict(
            input_shape=game.information_state_tensor_shape(),
            num_actions=game.num_distinct_actions(), num_players=game.num_players(),
            num_envs=hp["num_envs"], steps_per_batch=hp["num_steps"],
            num_minibatches=hp["num_minibatches"], update_epochs=hp["update_epochs"],
            learning_rate=hp["learning_rate"], gae=hp["gae"], gamma=hp["gamma"],
            gae_lambda=hp["gae_lambda"], normalize_advantages=hp["norm_adv"],
            clip_coef=hp["clip_coef"], clip_vloss=hp["clip_vloss"], entropy_coef=hp["ent_coef"],
            value_coef=hp["vf_coef"], max_grad_norm=hp["max_grad_norm"], target_kl=hp["target_kl"],
            device=self.device, agent_fn=agent_fn, log_file=None)
        if a.method == "mmd":
            kw["kl_coef"] = hp["kl_coef"]
        self.agent = cls(**kw)
        net = self.agent.network
        actor_params = list(net.actor.parameters())
        self.theta_raw0 = {k: v.detach().cpu().clone() for k, v in net.actor.state_dict().items()}
        self.init_hash_raw = common.state_dict_hash(net.state_dict())
        self.actor_init_hash_raw = common.state_dict_hash(self.theta_raw0)
        self.ball = None
        lr = hp["learning_rate"]
        if a.method in ("ppo_sgfw", "ppo_projected"):
            norm0 = common.flat_norm(actor_params)
            R = a.r * norm0
            centre = ([p.detach().clone() for p in actor_params] if a.centre == "theta0"
                      else [torch.zeros_like(p) for p in actor_params])
            critic_opt = torch.optim.Adam(net.critic.parameters(), lr=lr, eps=1e-5)
            actor_opt = BallActorOptimizer(actor_params, a.method.split("_")[1], centre, R, a.eta1,
                                           betas=(0.9, 0.999), eps=1e-5, recenter=a.recenter)
            dist0 = project_ball_(actor_params, actor_opt.center, R)  # theta_0 = Proj(theta_raw_0)
            self.agent.optimizer = SplitOptimizer(critic_opt, actor_opt)
            self.ball = dict(norm_theta_raw0=norm0, R=R, dist_raw0_to_centre=dist0)
        else:
            self.agent.optimizer = CountingAdam(self.agent.parameters(), lr=lr, eps=1e-5)
        self.actor_init_hash_proj = common.state_dict_hash(net.actor.state_dict())
        self.update = -1
        self.rollouts = 0
        self.done_milestones = []

    # ---------------------------------------------------------------- io
    def counters(self):
        opt = self.agent.optimizer
        backward = opt.step_calls
        if isinstance(opt, SplitOptimizer):
            actor_updates, critic_updates = opt.actor_opt.t, opt.step_calls
            zero_dir = opt.actor_opt.zero_direction_count
        else:
            actor_updates = critic_updates = opt.step_calls
            zero_dir = 0
        return dict(env_step=self.agent.total_steps_done, rollouts=self.rollouts,
                    ppo_learn_calls=self.agent.updates_done, minibatch_backward=backward,
                    actor_updates=actor_updates, critic_updates=critic_updates,
                    zero_direction_count=zero_dir)

    def checkpoint_payload(self):
        opt = self.agent.optimizer
        return dict(
            run_id=self.run_id, args=vars(self.a), hparams=self.hp,
            network=self.agent.network.state_dict(),
            actor=self.agent.network.actor.state_dict(),
            optimizer=opt.state_dict(), rng=common.rng_state(), env_states=env_states(self.envs),
            total_steps_done=self.agent.total_steps_done, updates_done=self.agent.updates_done,
            update=self.update, rollouts=self.rollouts, done_milestones=list(self.done_milestones),
            counters=self.counters(), t_train=self.t_train, t_eval=self.t_eval,
            ball=self.ball, commit=self.commit)

    def log_metrics(self, row):
        import csv
        new = not os.path.exists(self.metrics_path)
        with open(self.metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)

    def actor_dist(self):
        if not self.ball:
            return float("nan")
        o = self.agent.optimizer.actor_opt
        return common.flat_norm([p - c for p, c in zip(o.params, o.center)])

    def save_milestone(self, m, inline_result=None):
        payload = self.checkpoint_payload()
        payload["milestone"] = m
        path = os.path.join(self.ckdir, f"step_{m}.pt")
        common.atomic_torch_save(payload, path)
        common.atomic_torch_save(payload, os.path.join(self.ckdir, "latest.pt"))
        row = dict(game=self.a.game, method=self.a.method, seed=self.a.seed, milestone=m,
                   **self.counters(), actor_hash=common.state_dict_hash(payload["actor"]),
                   dist_to_centre=self.actor_dist(), R=self.ball["R"] if self.ball else float("nan"),
                   time_train_s=round(self.t_train, 3), time_eval_s=round(self.t_eval, 3),
                   steps_per_s=self.agent.total_steps_done / max(self.t_train, 1e-9),
                   peak_ram_gb=round(common.peak_rss_gb(), 3), peak_vram_gb=round(common.peak_vram_gb(), 3),
                   checkpoint=os.path.relpath(path, self.dir))
        if self.a.recenter > 0:  # exploratory columns only (frozen-protocol CSV format unchanged)
            opt = self.agent.optimizer.actor_opt
            row.update(recenter=self.a.recenter, recenter_count=opt.recenter_count,
                       dist_to_theta0=common.flat_norm([p.detach().cpu() - self.theta_raw0[k] for k, p in
                                                        self.agent.network.actor.state_dict().items()]))
        if inline_result:
            row.update(inline_result)
        self.log_metrics(row)

    def save_step0(self):
        raw = os.path.join(self.ckdir, "step_0_raw_actor.pt")
        proj = os.path.join(self.ckdir, "step_0_actor.pt")
        common.atomic_torch_save(dict(actor=self.theta_raw0, run_id=self.run_id, args=vars(self.a),
                                      kind="theta_raw_0"), raw)
        common.atomic_torch_save(dict(actor=self.agent.network.actor.state_dict(), run_id=self.run_id,
                                      args=vars(self.a), kind="theta_0_after_projection"), proj)

    # ------------------------------------------------------------- inline eval
    def inline_eval(self):
        from direction2.evaluate import evaluate_actor, get_traverser
        t0 = time.time()
        trav = get_traverser(self.a.game)
        res = evaluate_actor(self.agent.network.actor, trav, self.a.game)
        self.t_eval += time.time() - t0
        return {f"inline_{k}": v for k, v in res.items()}

    # ------------------------------------------------------------------ run
    def resume(self):
        path = os.path.join(self.ckdir, "latest.pt")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.agent.network.load_state_dict(ck["network"])
        self.agent.optimizer.load_state_dict(ck["optimizer"])
        self.agent.total_steps_done = ck["total_steps_done"]
        self.agent.updates_done = ck["updates_done"]
        self.update = ck["update"]
        self.rollouts = ck["rollouts"]
        self.done_milestones = ck["done_milestones"]
        self.t_train, self.t_eval = ck["t_train"], ck["t_eval"]
        time_steps = restore_env_states(self.envs, ck["env_states"])
        common.set_rng_state(ck["rng"])  # last: nothing above consumes RNG
        print(f"[resume] from {path} at env_step={self.agent.total_steps_done}", flush=True)
        return time_steps

    def run(self):
        a = self.a
        self.build()
        meta = dict(run_id=self.run_id, args=vars(a), hparams=self.hp, hparams_source=self.hp_src,
                    commit=self.commit, device=str(self.device), torch=str(torch.__version__),
                    cuda=torch.version.cuda, deterministic=not a.no_deterministic,
                    batch_size=self.batch_size, num_updates_for_anneal=self.num_updates,
                    init_hash_raw=self.init_hash_raw, actor_init_hash_raw=self.actor_init_hash_raw,
                    actor_init_hash_after_projection=self.actor_init_hash_proj, ball=self.ball,
                    command=" ".join([sys.executable] + sys.argv),
                    env={k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG"]})
        if a.resume and os.path.exists(os.path.join(self.ckdir, "latest.pt")):
            time_steps = self.resume()
        else:
            with open(os.path.join(self.dir, "config.yaml"), "w") as f:
                yaml.safe_dump(meta, f, sort_keys=False)
            if a.save_step0:
                self.save_step0()
            time_steps = self.envs.reset()
        assert next(self.agent.network.actor.parameters()).device.type == self.device.type
        hp = self.hp
        pending = [m for m in self.milestones if m not in self.done_milestones]
        t_last = time.time()
        while self.agent.total_steps_done < a.max_steps:
            self.update += 1
            for _ in range(hp["num_steps"]):
                outs = self.agent.step(time_steps)
                time_steps, rewards, dones, _ = self.envs.step(outs, reset_if_done=True)
                self.agent.post_step([r[0] for r in rewards], dones)
            if hp["anneal_lr"]:
                self.agent.anneal_learning_rate(self.update, self.num_updates)
            if a.method == "mmd":
                self.agent.learn(time_steps, self.agent.total_steps_done, a.max_steps)
            else:
                self.agent.learn(time_steps)
            self.rollouts += 1
            now = time.time()
            self.t_train += now - t_last
            t_last = now
            last_iter = self.agent.total_steps_done >= a.max_steps
            while pending and (self.agent.total_steps_done >= pending[0] or last_iter):
                m = pending.pop(0)
                self.done_milestones.append(m)
                inline = self.inline_eval() if a.inline_eval else None
                self.save_milestone(m, inline)
                print(f"[ckpt] milestone={m} env_step={self.agent.total_steps_done} "
                      f"t_train={self.t_train:.1f}s sps={self.agent.total_steps_done / self.t_train:.0f}"
                      + (f" {inline}" if inline else ""), flush=True)
                t_last = time.time()
                if a.stop_after_steps is not None and m >= a.stop_after_steps:
                    print("[test] simulated stop", flush=True)
                    return
        summary = dict(run_id=self.run_id, status="completed", **self.counters(),
                       time_train_s=self.t_train, time_eval_s=self.t_eval,
                       steps_per_s=self.agent.total_steps_done / max(self.t_train, 1e-9),
                       peak_ram_gb=common.peak_rss_gb(), peak_vram_gb=common.peak_vram_gb(),
                       final_actor_hash=common.state_dict_hash(self.agent.network.actor.state_dict()),
                       final_network_hash=common.state_dict_hash(self.agent.network.state_dict()))
        with open(os.path.join(self.dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("[done]", json.dumps(summary), flush=True)
        return summary


def main(argv=None):
    a = parse_args(argv)
    if a.method in ("ppo_sgfw", "ppo_projected"):
        assert a.r is not None and a.eta1 is not None, "--r and --eta1 required"
    Trainer(a).run()


if __name__ == "__main__":
    main()
