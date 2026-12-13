import argparse
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.config import load_config, repo_path
from src.env.sim_camera_env import SimCameraEnv
from src.eval.evaluate import print_table, run_trace
from src.eval.metrics import summarize


class PPOPolicy:
    # wraps a trained model so it has the same interface as the baselines
    name = "ppo"

    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def __call__(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


def load_ppo(cfg, path=None):
    model = PPO.load(str(repo_path(path or cfg["ppo"]["best_model"])), device="cpu")
    return PPOPolicy(model)


def pick_device(cfg):
    want = cfg["ppo"]["device"]
    device = "cuda" if want == "cuda" and torch.cuda.is_available() else "cpu"
    print("Device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    return device


class ValCallback(BaseCallback):
    # runs the policy over every validation target, logs metrics and keeps the best model by in-view ratio
    def __init__(self, cfg, best_path):
        super().__init__()
        self.cfg = cfg
        self.env = SimCameraEnv(cfg, cfg["sim"]["val_seqs"])
        self.freq = cfg["ppo"]["eval_freq"]
        self.best_path = best_path
        self.best = -1.0
        self.next_eval = self.freq

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.freq
        policy = PPOPolicy(self.model)
        rows = [run_trace(self.env, policy, i) for i in range(len(self.env.episodes))]
        s = summarize(rows)
        for k in ("in_view", "center_err", "loss_count", "smoothness", "completion"):
            self.logger.record(f"val/{k}", s[k])
        ep_rew = [e["r"] for e in self.model.ep_info_buffer]
        mark = ""
        if s["in_view"] > self.best:
            self.best = s["in_view"]
            self.model.save(str(self.best_path))
            mark = "  best, saved"
        print(f"  {self.num_timesteps:8d} steps  train reward {np.mean(ep_rew) if ep_rew else float('nan'):7.1f}  "
              f"val in view {s['in_view']:.1%}  complete {s['completion']:.1%}  changes {s['smoothness']:.1%}{mark}", flush=True)
        return True


def make_env(cfg):
    return make_vec_env(lambda: Monitor(SimCameraEnv(cfg, cfg["sim"]["train_seqs"])), n_envs=cfg["ppo"]["n_envs"],
                        seed=cfg["ppo"]["seed"], vec_env_cls=DummyVecEnv)


def make_model(cfg, env, device, log_dir=None):
    p = cfg["ppo"]
    return PPO("MlpPolicy", env, learning_rate=p["learning_rate"], n_steps=p["n_steps"], batch_size=p["batch_size"],
               n_epochs=p["n_epochs"], gamma=p["gamma"], gae_lambda=p["gae_lambda"], clip_range=p["clip_range"],
               ent_coef=p["ent_coef"], policy_kwargs={"net_arch": list(p["net_arch"])}, seed=p["seed"],
               device=device, tensorboard_log=log_dir, verbose=0)


def benchmark(cfg):
    # same short training run on each device, reports steps per second
    n = cfg["ppo"]["benchmark_steps"]
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        model = make_model(cfg, make_env(cfg), device)
        t0 = time.time()
        model.learn(total_timesteps=n)
        dt = time.time() - t0
        print(f"{device:5s} {n} steps in {dt:6.1f} s = {n / dt:6.0f} steps/s, 1M steps would take about {1e6 / (n / dt) / 60:.0f} min")


def train(cfg):
    device = pick_device(cfg)
    p = cfg["ppo"]
    model_dir = repo_path(p["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(cfg)
    print(f"Train episodes {len(env.envs[0].unwrapped.episodes)}, {p['n_envs']} envs, {p['total_timesteps']} steps")
    model = make_model(cfg, env, device, str(model_dir / "tb"))
    callbacks = [ValCallback(cfg, repo_path(p["best_model"])),
                 CheckpointCallback(max(p["checkpoint_freq"] // p["n_envs"], 1), str(model_dir / "checkpoints"), name_prefix="ppo")]
    t0 = time.time()
    model.learn(total_timesteps=p["total_timesteps"], callback=callbacks, tb_log_name="ppo")
    model.save(str(model_dir / "final_model"))
    print(f"Training done in {(time.time() - t0) / 60:.1f} min, best val in view {callbacks[0].best:.1%}")

    # test the best model next to the baselines
    from src.eval.evaluate import evaluate
    rows = evaluate(cfg, "ppo", load_ppo(cfg), cfg["sim"]["test_seqs"])
    import pandas as pd
    s = pd.DataFrame([dict(controller="ppo", **summarize(rows))])
    print("\nTest split, best PPO model:")
    print_table(s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="time a short run on cpu and cuda, then stop")
    args = parser.parse_args()
    cfg = load_config()
    if args.benchmark:
        benchmark(cfg)
    else:
        train(cfg)


if __name__ == "__main__":
    main()
