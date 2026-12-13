import argparse
import copy
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from src.config import load_config, repo_path
from src.env.sim_camera_env import SimCameraEnv
from src.eval.evaluate import print_table, run_trace
from src.eval.metrics import summarize


class PPOPolicy:
    # wraps a trained model so it has the same interface as the baselines, stacks past states like VecFrameStack
    name = "ppo"

    def __init__(self, model):
        self.model = model
        self.size = model.observation_space.shape[0]
        self.stack = None

    def reset(self):
        self.stack = None

    def __call__(self, obs):
        if self.stack is None:
            self.stack = np.zeros(self.size, dtype=np.float32)
        # newest state at the end, older ones shift left, zeros before the episode start
        n = len(obs)
        self.stack = np.roll(self.stack, -n)
        self.stack[-n:] = obs
        action, _ = self.model.predict(self.stack, deterministic=True)
        return int(action)


def load_ppo(cfg, path=None):
    model = PPO.load(str(repo_path(path or cfg["ppo"]["best_model"])), device="cpu")
    return PPOPolicy(model)


def apply_overrides(cfg, overrides):
    # copy of the config with "section.key" values replaced
    cfg = copy.deepcopy(cfg)
    for key, value in (overrides or {}).items():
        section, name = key.split(".")
        cfg[section][name] = value
    return cfg


def pick_device(cfg):
    want = cfg["ppo"]["device"]
    device = "cuda" if want == "cuda" and torch.cuda.is_available() else "cpu"
    print("Device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    return device


class ValCallback(BaseCallback):
    # runs the policy over every validation target, logs metrics and keeps the best model by in-view ratio
    def __init__(self, cfg, best_path):
        super().__init__()
        self.env = SimCameraEnv(cfg, cfg["sim"]["val_seqs"])
        self.freq = cfg["ppo"]["eval_freq"]
        self.best_path = best_path
        self.best = -1.0
        self.best_step = 0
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
            self.best, self.best_step = s["in_view"], self.num_timesteps
            self.model.save(str(self.best_path))
            mark = "  best, saved"
        print(f"  {self.num_timesteps:8d} steps  train reward {np.mean(ep_rew) if ep_rew else float('nan'):7.1f}  "
              f"val in view {s['in_view']:.1%}  complete {s['completion']:.1%}  changes {s['smoothness']:.1%}{mark}", flush=True)
        return True


def make_env(cfg):
    env = make_vec_env(lambda: Monitor(SimCameraEnv(cfg, cfg["sim"]["train_seqs"])), n_envs=cfg["ppo"]["n_envs"],
                       seed=cfg["ppo"]["seed"], vec_env_cls=DummyVecEnv)
    if cfg["ppo"]["frame_stack"] > 1:
        env = VecFrameStack(env, cfg["ppo"]["frame_stack"])
    return env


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


def train(cfg, run_dir):
    # trains one run into run_dir, returns best validation in-view ratio and the step it was reached
    device = pick_device(cfg)
    p = cfg["ppo"]
    run_dir = repo_path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(cfg)
    print(f"Train episodes {len(env.unwrapped.envs[0].unwrapped.episodes)}, {p['n_envs']} envs, {p['total_timesteps']} steps, "
          f"frame stack {p['frame_stack']}, delay {'on' if cfg['sim']['use_delay'] else 'off'}")
    model = make_model(cfg, env, device, str(run_dir / "tb"))
    val = ValCallback(cfg, run_dir / "best_model.zip")
    ckpt = CheckpointCallback(max(p["checkpoint_freq"] // p["n_envs"], 1), str(run_dir / "checkpoints"), name_prefix="ppo")
    t0 = time.time()
    model.learn(total_timesteps=p["total_timesteps"], callback=[val, ckpt], tb_log_name="ppo")
    model.save(str(run_dir / "final_model"))
    print(f"Training done in {(time.time() - t0) / 60:.1f} min, best val in view {val.best:.1%} at {val.best_step} steps")
    return val.best, val.best_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="time a short run on cpu and cuda, then stop")
    args = parser.parse_args()
    cfg = load_config()
    if args.benchmark:
        benchmark(cfg)
        return
    run_dir = repo_path(cfg["ppo"]["model_dir"])
    train(cfg, run_dir)
    from src.eval.evaluate import evaluate
    import pandas as pd
    rows = evaluate(cfg, "ppo", load_ppo(cfg, run_dir / "best_model.zip"), cfg["sim"]["test_seqs"])
    print("\nTest split, best model of this run:")
    print_table(pd.DataFrame([dict(controller="ppo", **summarize(rows))]))


if __name__ == "__main__":
    main()
