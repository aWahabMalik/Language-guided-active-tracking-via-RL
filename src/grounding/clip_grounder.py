import argparse

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import load_config, repo_path
from src.env.sim_camera_env import load_episodes

_GROUNDER = None


class ClipGrounder:
    # CLIP image and text encoders, loaded once on the GPU
    def __init__(self, cfg):
        import open_clip
        g = cfg["grounding"]
        self.cfg = g
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("CLIP device:", self.device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(g["clip_model"], pretrained=g["clip_pretrained"])
        self.model = self.model.to(self.device).eval()
        self.text_cache = {}
        self.tokenizer = open_clip.get_tokenizer(g["clip_model"])

    def crops(self, frame, boxes):
        # person crops padded by crop_pad, boxes as x, y, w, h
        h, w = frame.shape[:2]
        pad = self.cfg["crop_pad"]
        out = []
        for x, y, bw, bh in boxes:
            x1, y1 = int(max(x - pad * bw, 0)), int(max(y - pad * bh, 0))
            x2, y2 = int(min(x + bw * (1 + pad), w)), int(min(y + bh * (1 + pad), h))
            crop = frame[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
            out.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        return out

    def scores(self, frame, boxes, query):
        # cosine similarity of every person crop with the text prompt
        return self.similarity(frame, boxes, [self.cfg["prompt_template"].format(query=query)])[:, 0]

    def other_colours(self, query):
        # the query with its first colour word replaced by every other colour, empty if it names no colour
        words = query.lower().replace("gray", "grey").split()
        for i, w in enumerate(words):
            if w.strip(",.") in self.cfg["colours"]:
                return [" ".join(words[:i] + [c] + words[i + 1:]) for c in self.cfg["colours"] if c != w.strip(",.")]
        return []

    def margins(self, frame, boxes, query):
        # description score minus a plain person (low for objects) and minus other colours (low for other clothes)
        prompt = self.cfg["prompt_template"].format
        others = [prompt(query=q) for q in self.other_colours(query)]
        s = self.similarity(frame, boxes, ["a photo of a person", prompt(query=query)] + others)
        colour = s[:, 1] - s[:, 2:].mean(axis=1) if others else np.full(len(s), np.inf)
        return np.column_stack([s[:, 1] - s[:, 0], colour])

    @torch.no_grad()
    def text_features(self, texts):
        # the same texts are used every step, so keep the result
        if texts not in self.text_cache:
            txt = self.model.encode_text(self.tokenizer(list(texts)).to(self.device))
            self.text_cache[texts] = txt / txt.norm(dim=-1, keepdim=True)
        return self.text_cache[texts]

    @torch.no_grad()
    def similarity(self, frame, boxes, texts):
        # crops x texts
        if len(boxes) == 0:
            return np.zeros((0, len(texts)))
        images = torch.stack([self.preprocess(c) for c in self.crops(frame, boxes)]).to(self.device)
        img = self.model.encode_image(images)
        txt = self.text_features(tuple(texts))
        img = img / img.norm(dim=-1, keepdim=True)
        return (img @ txt.T).float().cpu().numpy()


def ground(frame, person_boxes, query, cfg=None):
    # best box index and all scores, the model is loaded on the first call
    global _GROUNDER
    if _GROUNDER is None:
        _GROUNDER = ClipGrounder(cfg or load_config())
    s = _GROUNDER.scores(frame, person_boxes, query)
    return (int(np.argmax(s)) if len(s) else -1), s


def query_targets(cfg):
    # one row per target: first episode frame where the target has a detection, all detections there, correct index
    cache_dir = repo_path(cfg["paths"]["cache_dir"])
    rows = []
    for split in cfg["grounding"]["query_splits"]:
        seqs, episodes = load_episodes(cfg, cfg["sim"][f"{split}_seqs"])
        for ep in episodes:
            seq = seqs[ep["seq"]]
            dets = np.load(cache_dir / f"{seq['info']['name']}.npz")["dets"]
            frame = next(int(f) for f in ep["frames"] if int(f) in ep["dets"])
            rows_f = dets[dets[:, 0] == frame]
            cand = rows_f[:, 2:6]
            correct = int(np.argmin(np.abs(cand - ep["dets"][frame]).sum(axis=1)))
            rows.append({"split": split, "sequence": seq["info"]["name"], "frame": frame, "track_id": int(ep["track"]),
                         "boxes": cand, "tids": rows_f[:, 1].astype(int), "correct": correct, "path": seq["paths"][frame - 1]})
    return rows


def evaluate(cfg):
    queries = pd.read_csv(repo_path(cfg["grounding"]["query_csv"]))
    queries = queries[queries["query"].fillna("").str.strip() != ""]
    targets = {(r["sequence"], r["track_id"]): r for r in query_targets(cfg)}
    results = []
    for _, q in queries.iterrows():
        t = targets[(q["sequence"], int(q["track_id"]))]
        frame = cv2.imread(str(t["path"]))
        best, s = ground(frame, t["boxes"], q["query"], cfg)
        rank = int(np.sum(s > s[t["correct"]])) + 1
        results.append({"sequence": q["sequence"], "track_id": int(q["track_id"]), "query": q["query"], "people": len(s),
                        "rank": rank, "top1": rank == 1, "top3": rank <= 3})
        print(f"  {q['sequence']} id {int(q['track_id']):3d}  rank {rank:2d} of {len(s):2d}  {'OK ' if rank == 1 else '   '} {q['query']}")
    df = pd.DataFrame(results)
    out = repo_path(cfg["paths"]["output_dir"]) / "eval" / "grounding.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    chance1 = float(np.mean(1 / df["people"]))
    chance3 = float(np.mean(np.minimum(3, df["people"]) / df["people"]))
    print(f"\nQueries {len(df)}, people per frame {df['people'].mean():.1f} on average")
    print(f"Top-1 accuracy {df['top1'].mean():.1%}  (random pick {chance1:.1%})")
    print(f"Top-3 accuracy {df['top3'].mean():.1%}  (random pick {chance3:.1%})")
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default=None, help="try one query on one target: --query 'text' --sequence S --track_id N")
    parser.add_argument("--sequence", default=None)
    parser.add_argument("--track_id", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config()
    if args.query:
        t = next(r for r in query_targets(cfg) if r["sequence"] == args.sequence and r["track_id"] == args.track_id)
        best, s = ground(cv2.imread(str(t["path"])), t["boxes"], args.query, cfg)
        print(f"best {best}, correct {t['correct']}, scores {np.round(s, 3)}")
        return
    evaluate(cfg)


if __name__ == "__main__":
    main()
