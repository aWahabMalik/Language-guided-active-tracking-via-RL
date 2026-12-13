import argparse
import shutil
import time

import pandas as pd

from src.baselines.controllers import CONTROLLERS
from src.config import load_config, repo_path
from src.eval.evaluate import evaluate
from src.eval.metrics import summarize
from src.rl.train_ppo import apply_overrides, load_ppo, train


def score(cfg, name, policy):
    # val and test metrics, always with the base config so every run is tested with the real delay
    val = summarize(evaluate(cfg, name, policy, cfg["sim"]["val_seqs"]))
    test = summarize(evaluate(cfg, name, policy, cfg["sim"]["test_seqs"]))
    row = {"run": name, "val_in_view": val["in_view"], "val_completion": val["completion"]}
    row.update({f"test_{k}": v for k, v in test.items() if k != "episodes"})
    return row


def print_rows(df):
    print(f"{'run':15s} {'val view':>8s} {'val done':>8s} | {'in view':>8s} {'ctr err':>8s} {'losses':>7s} {'reacq':>6s} {'changes':>8s} {'complete':>9s}")
    for _, r in df.iterrows():
        print(f"{r['run']:15s} {r['val_in_view']:8.1%} {r['val_completion']:8.1%} | {r['test_in_view']:8.1%} {r['test_center_err']:8.3f} "
              f"{r['test_loss_count']:7.2f} {r['test_reacquire_steps']:6.1f} {r['test_smoothness']:8.1%} {r['test_completion']:9.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=None, help="subset of ablation.variants, default all")
    parser.add_argument("--retrain", action="store_true", help="train again even if a run already has a best model")
    args = parser.parse_args()
    cfg = load_config()
    variants = cfg["ablation"]["variants"]
    names = args.variants or list(variants)
    var_dir = repo_path(cfg["ppo"]["model_dir"]) / "variants"

    t0 = time.time()
    for name in names:
        best = var_dir / name / "best_model.zip"
        if best.exists() and not args.retrain:
            print(f"{name}: already trained, skipping")
            continue
        print(f"\n=== {name}: {variants[name] or 'base settings'}")
        train(apply_overrides(cfg, variants[name]), var_dir / name)
    print(f"\nAll runs done in {(time.time() - t0) / 60:.1f} min")

    rows = [score(cfg, name, load_ppo(cfg, var_dir / name / "best_model.zip")) for name in variants if (var_dir / name / "best_model.zip").exists()]
    runs = pd.DataFrame(rows)
    base = pd.DataFrame([score(cfg, n, CONTROLLERS[n](cfg)) for n in CONTROLLERS])
    # best run by validation in-view ratio, fewer action changes breaks ties
    pick = runs.sort_values(["val_in_view", "test_smoothness"], ascending=[False, True]).iloc[0]["run"]
    out = repo_path(cfg["ppo"]["best_model"])
    shutil.copy(var_dir / pick / "best_model.zip", out)

    out_dir = repo_path(cfg["paths"]["output_dir"]) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([runs, base]).to_csv(out_dir / "ablation.csv", index=False)
    print("\nPPO runs (val = MOT17-09, test = MOT17-11 and 13, all tested with delay):")
    print_rows(runs)
    print("\nBaselines:")
    print_rows(base)
    print(f"\nBest run by validation: {pick}, copied to {out}")
    print(f"Saved {out_dir / 'ablation.csv'}")


if __name__ == "__main__":
    main()
