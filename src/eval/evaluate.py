import argparse
import time

import pandas as pd

from src.baselines.controllers import CONTROLLERS
from src.config import load_config, repo_path
from src.env.sim_camera_env import SimCameraEnv
from src.eval.metrics import episode_metrics, summarize


def make_controller(name, cfg):
    # baselines by name, ppo loads the best model from training
    if name == "ppo":
        from src.rl.train_ppo import load_ppo
        return load_ppo(cfg)
    if name not in CONTROLLERS:
        raise ValueError(f"unknown controller {name}, choose from {list(CONTROLLERS) + ['ppo']}")
    return CONTROLLERS[name](cfg)


def run_trace(env, policy, episode):
    obs, info = env.reset(options={"episode": episode})
    if hasattr(policy, "reset"):
        policy.reset()
    full_steps = len(env.idx) - 1
    in_view, errs, actions = [], [], []
    while True:
        a = int(policy(obs))
        obs, r, term, trunc, info = env.step(a)
        in_view.append(info["in_view"])
        errs.append(info["center_err"])
        actions.append(a)
        if term or trunc:
            m = episode_metrics(in_view, errs, actions, term, full_steps)
            m.update({"seq": info["seq"], "track": info["track"]})
            return m


def evaluate(cfg, name, policy, seq_names):
    env = SimCameraEnv(cfg, seq_names)
    return [dict(run_trace(env, policy, i), controller=name) for i in range(len(env.episodes))]


def print_table(summary):
    cols = ["controller", "episodes", "in_view", "center_err", "loss_count", "reacquire_steps", "smoothness", "completion"]
    print(f"{'controller':10s} {'eps':>4s} {'in view':>8s} {'ctr err':>8s} {'losses':>7s} {'reacq':>6s} {'changes':>8s} {'complete':>9s}")
    for _, r in summary[cols].iterrows():
        print(f"{r['controller']:10s} {int(r['episodes']):4d} {r['in_view']:8.1%} {r['center_err']:8.3f} {r['loss_count']:7.2f} "
              f"{r['reacquire_steps']:6.1f} {r['smoothness']:8.1%} {r['completion']:9.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controllers", nargs="+", default=list(CONTROLLERS), help="controllers to evaluate")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()
    cfg = load_config()
    seqs = cfg["sim"][f"{args.split}_seqs"]
    out_dir = repo_path(cfg["paths"]["output_dir"]) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, summary = [], []
    for name in args.controllers:
        t0 = time.time()
        ep_rows = evaluate(cfg, name, make_controller(name, cfg), seqs)
        rows += ep_rows
        summary.append(dict(controller=name, **summarize(ep_rows)))
        print(f"{name}: {len(ep_rows)} episodes in {time.time() - t0:.1f} s")
    ep_df = pd.DataFrame(rows)
    ep_df["reacquire_steps"] = ep_df["reacquire_steps"].apply(lambda v: ";".join(map(str, v)))
    sum_df = pd.DataFrame(summary)
    ep_df.to_csv(out_dir / f"{args.split}_episodes.csv", index=False)
    sum_df.to_csv(out_dir / f"{args.split}_summary.csv", index=False)
    print(f"\n{args.split} split: {', '.join(seqs)}")
    print_table(sum_df)
    print(f"\nSaved {out_dir / f'{args.split}_summary.csv'} and {args.split}_episodes.csv")


if __name__ == "__main__":
    main()
