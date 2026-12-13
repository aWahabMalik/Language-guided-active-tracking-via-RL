import argparse
import time

import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from src.config import load_config, repo_path
from src.data.mot import frame_paths, load_sequence

# dets columns: frame, track_id (-1 if none), x, y, w, h, conf
# matched columns: frame, gt_id, x, y, w, h, det_track_id, iou


def iou_matrix(a, b):
    # boxes as x, y, w, h, returns len(a) x len(b)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def greedy_match(iou, thr):
    # one to one pairs, highest IoU first
    pairs = []
    iou = iou.copy()
    while iou.size and iou.max() > thr:
        i, j = np.unravel_index(np.argmax(iou), iou.shape)
        pairs.append((i, j, iou[i, j]))
        iou[i, :] = -1
        iou[:, j] = -1
    return pairs


def detect_sequence(cfg, info, device):
    # fresh model per sequence so ByteTrack ids start clean
    d = cfg["detector"]
    model = YOLO(d["model"])
    rows = []
    for f, path in enumerate(tqdm(frame_paths(info), desc=info["name"], leave=False), start=1):
        r = model.track(str(path), persist=True, classes=[d["person_class"]], conf=d["conf"], imgsz=d["imgsz"],
                        tracker=d["tracker"], device=device, verbose=False)[0]
        if len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy() if r.boxes.id is not None else np.full(len(conf), -1)
        for (x1, y1, x2, y2), tid, c in zip(xyxy, ids, conf):
            rows.append((f, tid, x1, y1, x2 - x1, y2 - y1, c))
    return np.array(rows, dtype=np.float32).reshape(-1, 7)


def match_tracks(tracks, dets, thr):
    # gt boxes per frame against detections per frame
    gt = np.concatenate([np.column_stack([t[:, 0], np.full(len(t), tid), t[:, 1:5]]) for tid, t in tracks.items()])
    gt[:, 2:4] -= 1  # MOT boxes are 1-based
    rows = []
    for f in np.unique(gt[:, 0]):
        g = gt[gt[:, 0] == f]
        dd = dets[dets[:, 0] == f]
        if len(dd) == 0:
            continue
        for i, j, v in greedy_match(iou_matrix(g[:, 2:6], dd[:, 2:6]), thr):
            rows.append((f, g[i, 1], *dd[j, 2:6], dd[j, 1], v))
    return np.array(rows, dtype=np.float32).reshape(-1, 8)


def match_rate(tracks, matched, min_visibility):
    # share of ground truth boxes with a matched detection, all boxes and visible boxes only
    hit = {(int(f), int(g)) for f, g in matched[:, :2]}
    total = vis_total = n = vis_n = 0
    for tid, t in tracks.items():
        for f, v in zip(t[:, 0].astype(int), t[:, 5]):
            m = (f, tid) in hit
            total += 1
            n += m
            if v >= min_visibility:
                vis_total += 1
                vis_n += m
    return n / max(total, 1), vis_n / max(vis_total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recompute sequences that are already cached")
    args = parser.parse_args()

    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    cache_dir = repo_path(cfg["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    seqs = cfg["sim"]["train_seqs"] + cfg["sim"]["val_seqs"] + cfg["sim"]["test_seqs"]
    min_vis = cfg["sim"]["min_visibility"]

    print(f"{'sequence':16s} {'frames':>6s} {'dets/frame':>10s} {'match all':>9s} {'match vis':>9s} {'target match vis':>16s} {'time s':>7s}")
    total_t = 0.0
    for name in seqs:
        info, tracks, targets = load_sequence(cfg, name)
        out = cache_dir / f"{name}.npz"
        t0 = time.time()
        if out.exists() and not args.force:
            data = np.load(out)
            dets, matched = data["dets"], data["matched"]
            note = " cached"
        else:
            dets = detect_sequence(cfg, info, device)
            matched = match_tracks(tracks, dets, cfg["detector"]["match_iou"])
            np.savez_compressed(out, dets=dets, matched=matched)
            note = ""
        dt = time.time() - t0
        total_t += dt
        all_rate, vis_rate = match_rate(tracks, matched, min_vis)
        _, tgt_vis = match_rate(targets, matched, min_vis)
        print(f"{name:16s} {info['length']:6d} {len(dets) / info['length']:10.1f} {all_rate:9.1%} {vis_rate:9.1%} {tgt_vis:16.1%} {dt:7.1f}{note}")
    print(f"Total time {total_t:.0f} s, cache in {cache_dir}")


if __name__ == "__main__":
    main()
