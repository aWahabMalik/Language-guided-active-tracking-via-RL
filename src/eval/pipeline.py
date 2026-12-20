import argparse

import cv2
import numpy as np
import pandas as pd

from src.config import load_config, repo_path
from src.env.sim_camera_env import SimCameraEnv, render_episode
from src.eval.evaluate import make_controller, run_trace
from src.grounding.clip_grounder import ground, query_targets


def track_boxes(cfg, sequence, tid, start_frame):
    # boxes of one ByteTrack id from the grounding frame on, this is all a live system would have
    dets = np.load(repo_path(cfg["paths"]["cache_dir"]) / f"{sequence}.npz")["dets"]
    rows = dets[(dets[:, 1] == tid) & (dets[:, 0] >= start_frame)]
    return {int(r[0]): r[2:6] for r in rows}


def ground_all(cfg):
    # run CLIP once per query, keep the chosen box and its ByteTrack id
    queries = pd.read_csv(repo_path(cfg["grounding"]["query_csv"]))
    queries = queries[queries["query"].fillna("").str.strip() != ""]
    text = {(q["sequence"], int(q["track_id"])): q["query"] for _, q in queries.iterrows()}
    rows = []
    for t in query_targets(cfg):
        key = (t["sequence"], t["track_id"])
        if key not in text:
            continue
        best, _ = ground(cv2.imread(str(t["path"])), t["boxes"], text[key], cfg)
        rows.append(dict(t, query=text[key], grounded=best == t["correct"], tid=int(t["tids"][t["correct"]])))
    return rows


def set_target(env, cfg, row, identity):
    # episode index of the target, "bytetrack" replaces the ground truth matched boxes by the chosen track
    i = next(i for i, e in enumerate(env.episodes)
             if env.seqs[e["seq"]]["info"]["name"] == row["sequence"] and int(e["track"]) == row["track_id"])
    if identity == "bytetrack":
        boxes = track_boxes(cfg, row["sequence"], row["tid"], row["frame"])
        env.episodes[i] = dict(env.episodes[i], dets=boxes)
    return i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="play the example videos in a cv2 window")
    args = parser.parse_args()
    cfg = load_config()
    p = cfg["pipeline"]
    targets = ground_all(cfg)
    seqs = [s for split in cfg["grounding"]["query_splits"] for s in cfg["sim"][f"{split}_seqs"]]

    results = []
    envs = {}
    for identity in ["matched", "bytetrack"]:
        env = envs[identity] = SimCameraEnv(cfg, seqs)
        for t in targets:
            t["episode"] = set_target(env, cfg, t, identity)
        for name in p["controllers"]:
            policy = make_controller(name, cfg)
            for t in targets:
                # the camera starts on the true target, so wrong picks count as failed whatever happens next
                m = run_trace(env, policy, t["episode"])
                results.append({"identity": identity, "controller": name, "split": t["split"], "sequence": t["sequence"],
                                "track_id": t["track_id"], "episode": t["episode"], "query": t["query"],
                                "grounded": t["grounded"], "completed": bool(m["completion"]), "in_view": m["in_view"],
                                "steps": m["steps"], "success": t["grounded"] and bool(m["completion"])})
    df = pd.DataFrame(results)
    out = repo_path(cfg["paths"]["output_dir"]) / "eval" / "pipeline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print("\nsuccess = grounding picked the right person and the episode completed")
    print(f"{'identity':10s} {'controller':10s} {'split':5s} {'eps':>4s} {'grounded':>9s} {'complete':>9s} {'success':>9s} {'in view if grounded':>20s}")
    for (identity, name), g in df.groupby(["identity", "controller"], sort=False):
        for split, s in [(k, g[g["split"] == k]) for k in cfg["grounding"]["query_splits"]] + [("all", g)]:
            print(f"{identity:10s} {name:10s} {split:5s} {len(s):4d} {s['grounded'].mean():9.1%} {s['completed'].mean():9.1%} "
                  f"{s['success'].mean():9.1%} {s.loc[s['grounded'], 'in_view'].mean():20.1%}")
    print(f"Saved {out}")

    # example videos: longest successful episodes of the first controller on ByteTrack ids, different sequences first
    ok = df[(df["identity"] == "bytetrack") & (df["controller"] == p["controllers"][0]) & df["success"]]
    ok = ok.sort_values("steps", ascending=False)
    ok = pd.concat([ok.drop_duplicates("sequence"), ok[ok.duplicated("sequence")]])
    policy = make_controller(p["controllers"][0], cfg)
    for _, r in ok.head(p["example_videos"]).iterrows():
        path = repo_path(cfg["paths"]["output_dir"]) / "videos" / f"pipeline_{r['sequence']}_id{r['track_id']:03d}.mp4"
        _, steps, stats = render_episode(envs["bytetrack"], policy, path, int(r["episode"]), args.show, f"query: {r['query']}")
        print(f"Saved {path} ({steps} steps, in view {stats['in_view']:.0%}) query: {r['query']}")


if __name__ == "__main__":
    main()
