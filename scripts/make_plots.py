import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, repo_path  # noqa: E402

BLUE, GREY, INK, INK2, GRID, AXIS = "#257de0", "#9a9a9a", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABELS = {"center": "Center", "pid": "PID", "kalman": "Kalman", "ppo": "PPO"}
# metric, title, is a share, better direction
METRICS = [("in_view", "In-view ratio", True, "higher"), ("completion", "Track completion", True, "higher"),
           ("center_err", "Center error", False, "lower"), ("loss_count", "Losses per episode", False, "lower"),
           ("reacquire_steps", "Steps to reacquire", False, "lower"), ("smoothness", "Action changes", True, "lower")]


def fmt(v, share):
    if pd.isna(v):
        return "n/a"
    return f"{v:.1%}" if share else f"{v:.2f}"


def style(ax, grid):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom" if grid == "y" else "left"].set_visible(True)
    ax.spines["bottom" if grid == "y" else "left"].set_color(AXIS)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK2, labelsize=9)


def save(fig, cfg, name):
    out = repo_path(cfg["results"]["plots_dir"]) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=cfg["results"]["dpi"], facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def percent_axis(axis):
    axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def plot_metrics(cfg, df, split):
    # one panel per metric, PPO in blue and the baselines in grey
    names = list(df["controller"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, (key, title, share, better) in zip(axes.flat, METRICS):
        values = df[key].fillna(0)
        ax.bar(range(len(names)), values, width=0.45, color=[BLUE if n == "ppo" else GREY for n in names])
        style(ax, "y")
        top = max(values.max(), 1e-6)
        for i, v in enumerate(df[key]):
            ax.text(i, values.iloc[i] + top * 0.03, fmt(v, share), ha="center", color=INK, fontsize=9)
        ax.set_ylim(0, top * 1.15)
        ax.set_xticks(range(len(names)), [LABELS[n] for n in names])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
        if share:
            percent_axis(ax.yaxis)
        ax.set_title(f"{title} ({better} is better)", loc="left", fontsize=10, color=INK)
    fig.suptitle(f"Controllers on the {split} split, {int(df['episodes'].iloc[0])} targets", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    save(fig, cfg, f"metrics_{split}.png")


def plot_training(cfg, run, kalman_val):
    # reward and validation in-view ratio of the chosen run
    runs = repo_path(cfg["ppo"]["model_dir"]) / "variants" / run / "tb"
    folder = max(runs.glob("ppo_*"), key=lambda p: p.stat().st_mtime)
    ev = EventAccumulator(str(folder))
    ev.Reload()
    rew = pd.DataFrame([(s.step, s.value) for s in ev.Scalars("rollout/ep_rew_mean")], columns=["step", "v"])
    val = pd.DataFrame([(s.step, s.value) for s in ev.Scalars("val/in_view")], columns=["step", "v"])
    best = val.loc[val["v"].idxmax()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    n = cfg["results"]["reward_window"]
    axes[0].plot(rew["step"], rew["v"].rolling(n, min_periods=1).mean(), color=BLUE, linewidth=2)
    axes[0].set_title(f"Training reward per episode (mean of {n} points)", loc="left", fontsize=10, color=INK)
    axes[1].plot(val["step"], val["v"], color=BLUE, linewidth=2)
    axes[1].axhline(kalman_val, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    axes[1].plot(best["step"], best["v"], "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=2)
    axes[1].annotate(f"saved model {best['v']:.1%}", (best["step"], best["v"]), xytext=(8, 6), textcoords="offset points", color=INK, fontsize=9)
    axes[1].text(val["step"].min(), kalman_val + 0.01, f"Kalman {kalman_val:.1%}", ha="left", color=INK, fontsize=9)
    axes[1].set_ylim(0, max(val["v"].max(), kalman_val) * 1.15)
    percent_axis(axes[1].yaxis)
    axes[1].set_title("In-view ratio on the validation video", loc="left", fontsize=10, color=INK)
    for ax in axes:
        style(ax, "y")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}K"))
        ax.set_xlabel("training steps", color=INK2, fontsize=9)
    fig.suptitle(f"PPO training, run {run}", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(w_pad=3.0)
    save(fig, cfg, "training_curve.png")


def grounding_table(df, cfg):
    # accuracy per split next to the accuracy of a random pick
    split_of = {s: k for k in cfg["grounding"]["query_splits"] for s in cfg["sim"][f"{k}_seqs"]}
    df = df.assign(split=df["sequence"].map(split_of))
    rows = []
    for name, g in [("all", df)] + [(k, df[df["split"] == k]) for k in cfg["grounding"]["query_splits"]]:
        rows.append({"split": name, "queries": len(g), "top1": g["top1"].mean(), "top3": g["top3"].mean(),
                     "random1": (1 / g["people"]).mean(), "random3": (g["people"].clip(upper=3) / g["people"]).mean()})
    return pd.DataFrame(rows)


def plot_grounding(cfg, table):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, k in zip(axes, (1, 3)):
        for i, r in table.iterrows():
            for dx, key, color, label in ((-0.16, f"top{k}", BLUE, "CLIP"), (0.16, f"random{k}", GREY, "Random pick")):
                ax.bar(i + dx, r[key], width=0.28, color=color, label=label if i == 0 else None)
                ax.text(i + dx, r[key] + 0.015, f"{r[key]:.1%}", ha="center", color=INK, fontsize=9)
        style(ax, "y")
        ax.set_ylim(0, 1)
        percent_axis(ax.yaxis)
        ax.set_xticks(range(len(table)), [f"{r['split']} ({r['queries']})" for _, r in table.iterrows()])
        ax.set_title("Right person ranked first" if k == 1 else "Right person in the first three", loc="left", fontsize=10, color=INK)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    fig.suptitle("Finding the person from the text, number of queries in brackets", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(w_pad=3.0)
    save(fig, cfg, "grounding_accuracy.png")


def plot_variants(cfg, df, best):
    # reward variants and the no delay ablation, chosen run in blue
    df = df.iloc[::-1].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, key, title in ((axes[0], "val_in_view", "Validation video, used to choose"), (axes[1], "test_in_view", "Test videos")):
        ax.barh(range(len(df)), df[key], height=0.5, color=[BLUE if r == best else GREY for r in df["run"]])
        for i, v in enumerate(df[key]):
            ax.text(v + 0.01, i, f"{v:.1%}", va="center", color=INK, fontsize=9)
        style(ax, "x")
        ax.set_xlim(0, 1.08)
        percent_axis(ax.xaxis)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks(range(len(df)), df["run"])
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    fig.suptitle("In-view ratio of the PPO variants, chosen run in blue", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(w_pad=3.0)
    save(fig, cfg, "ablation.png")


def live_table(cfg):
    # summary of the listed real camera logs, missing logs are skipped
    rows = []
    for r in cfg["results"]["live_runs"]:
        path = repo_path(cfg["live"]["output_dir"]) / r["file"]
        if not path.exists():
            print(f"No live log {path}, skipped")
            continue
        d = pd.read_csv(path)
        d = d[(d["time"] >= r["start_s"]) & (d["time"] <= r["end_s"])]
        seen = d[d["visible"]]
        rows.append([r["name"], f"{r['end_s'] - r['start_s']:.0f} s", f"{d['visible'].mean():.1%}", f"{seen['center_err'].mean():.2f}",
                     f"{(seen['action'] > 0).mean():.1%}", r["note"]])
    return rows


def md(header, rows):
    return "\n".join(["| " + " | ".join(map(str, r)) + " |" for r in [header, ["---"] * len(header)] + rows])


def write_report(cfg, summaries, abl, best, ground, pipe, live):
    out = ["# Results", "", "Made by `python scripts/make_plots.py` from the files in `outputs`.", ""]
    for split, df in summaries.items():
        out += [f"## Controllers, {split} split ({', '.join(cfg['sim'][f'{split}_seqs'])}, {int(df['episodes'].iloc[0])} targets)", "",
                md(["Controller"] + [m[1] for m in METRICS], [[LABELS[r["controller"]]] + [fmt(r[m[0]], m[2]) for m in METRICS] for _, r in df.iterrows()]), ""]
    out += ["Reacquire time is n/a when a lost target never came back into view. One step is 0.1 s.", "",
            "## PPO variants", "",
            md(["Run", "Val in view", "Test in view", "Test completion", "Test action changes"],
               [[r["run"], fmt(r["val_in_view"], True), fmt(r["test_in_view"], True), fmt(r["test_completion"], True), fmt(r["test_smoothness"], True)] for _, r in abl.iterrows()]),
            "", f"Chosen by the validation video: {best}. All runs are tested with the camera delay.", "",
            "## Text grounding", "",
            md(["Split", "Queries", "Top-1", "Random top-1", "Top-3", "Random top-3"],
               [[r["split"], r["queries"]] + [fmt(r[k], True) for k in ("top1", "random1", "top3", "random3")] for _, r in ground.iterrows()]), "",
            "## Full pipeline in simulation", "",
            "Success means that the right person was picked and the episode completed. Matched uses the ground truth identity, bytetrack uses the tracker identity only.", ""]
    rows = []
    for (identity, name), g in pipe.groupby(["identity", "controller"], sort=False):
        rows.append([identity, LABELS[name], len(g), fmt(g["grounded"].mean(), True), fmt(g["success"].mean(), True)]
                    + [fmt(g.loc[g["split"] == s, "success"].mean(), True) for s in cfg["grounding"]["query_splits"]])
    out += [md(["Identity", "Controller", "Episodes", "Right person picked", "Success"] + [f"Success {s}" for s in cfg["grounding"]["query_splits"]], rows), ""]
    if live:
        out += ["## Real camera", "", md(["Run", "Length", "Person followed", "Center error", "Camera moving while following", "Note"], live), "",
                "Query: a man in a black shirt. One person in one room with different walks, so the runs are not a strict comparison.", ""]
    out += ["## Limits", "",
            "- One training seed per PPO run, so differences of 2 to 3 points are noise.",
            "- The validation split is one video with 13 targets, the test split is two videos with 28 targets.",
            "- The 41 text queries were written by an AI assistant (Claude) from the images, before CLIP was run on them.",
            "- In the full pipeline, CLIP searches the whole frame and the camera starts on the true target.",
            "- A wrong pick counts as a failure without simulating what the camera would do.",
            "- On the real camera a mirror image of the person can be followed, and fast walking can outrun the 1.3 s delay.", ""]
    path = repo_path(cfg["results"]["report"])
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"Saved {path}")


def main():
    cfg = load_config()
    eval_dir = repo_path(cfg["paths"]["output_dir"]) / "eval"
    names = cfg["results"]["controllers"]
    need = [f"{s}_summary.csv" for s in ("val", "test")] + ["ablation.csv", "grounding.csv", "pipeline.csv"]
    missing = [n for n in need if not (eval_dir / n).exists()]
    if missing:
        sys.exit(f"Missing in {eval_dir}: {', '.join(missing)}. Run the evaluation steps in the README first.")
    summaries = {}
    for split in ("test", "val"):
        df = pd.read_csv(eval_dir / f"{split}_summary.csv").set_index("controller")
        absent = [n for n in names if n not in df.index]
        if absent:
            sys.exit(f"{split}_summary.csv has no {', '.join(absent)}. Run src.eval.evaluate with --controllers {' '.join(names)}")
        summaries[split] = df.loc[names].reset_index()
    abl = pd.read_csv(eval_dir / "ablation.csv")
    abl = abl[~abl["run"].isin(names)].reset_index(drop=True)
    best = abl.sort_values(["val_in_view", "test_smoothness"], ascending=[False, True]).iloc[0]["run"]
    ground = grounding_table(pd.read_csv(eval_dir / "grounding.csv"), cfg)
    pipe = pd.read_csv(eval_dir / "pipeline.csv")

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    for split, df in summaries.items():
        plot_metrics(cfg, df, split)
    val = summaries["val"].set_index("controller")
    plot_training(cfg, best, val.loc["kalman", "in_view"])
    plot_variants(cfg, abl, best)
    plot_grounding(cfg, ground)
    write_report(cfg, summaries, abl, best, ground, pipe, live_table(cfg))


if __name__ == "__main__":
    main()
