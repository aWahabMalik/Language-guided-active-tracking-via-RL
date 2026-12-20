import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, repo_path  # noqa: E402
from src.grounding.clip_grounder import query_targets  # noqa: E402


def draw_target(frame, boxes, correct, track_id, panel_h):
    # full frame with every person (grey) and the target (red), plus an enlarged crop of the target on the right
    img = frame.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        if i != correct:
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (180, 180, 180), 2)
    x, y, w, h = boxes[correct]
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 5)
    cv2.putText(img, f"TARGET id {track_id}", (int(x), max(int(y) - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    scale = panel_h / img.shape[0]
    full = cv2.resize(img, (int(img.shape[1] * scale), panel_h))
    pad_w, pad_h = 0.3 * w, 0.15 * h
    x1, y1 = int(max(x - pad_w, 0)), int(max(y - pad_h, 0))
    x2, y2 = int(min(x + w + pad_w, frame.shape[1])), int(min(y + h + pad_h, frame.shape[0]))
    crop = frame[y1:y2, x1:x2]
    crop = cv2.resize(crop, (max(int(crop.shape[1] * panel_h / crop.shape[0]), 1), panel_h))
    return np.hstack([full, crop])


def main():
    cfg = load_config()
    g = cfg["grounding"]
    out_dir = repo_path(g["query_frames_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = query_targets(cfg)
    for r in rows:
        frame = cv2.imread(str(r["path"]))
        img = draw_target(frame, r["boxes"], r["correct"], r["track_id"], 720)
        cv2.imwrite(str(out_dir / f"{r['sequence']}_id{r['track_id']:03d}.jpg"), img)
    csv = repo_path(g["query_csv"])
    if csv.exists():
        print(f"{csv} already exists, not overwritten")
    else:
        df = pd.DataFrame([{"sequence": r["sequence"], "frame": r["frame"], "track_id": r["track_id"], "query": ""} for r in rows])
        df.to_csv(csv, index=False)
        print(f"Wrote {csv} with {len(df)} rows, fill in the query column")
    print(f"Saved {len(rows)} images to {out_dir}")
    print(f"People per image: min {min(len(r['boxes']) for r in rows)}, max {max(len(r['boxes']) for r in rows)}")


if __name__ == "__main__":
    main()
