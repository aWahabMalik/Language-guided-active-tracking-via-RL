import configparser
import sys
from pathlib import Path

import numpy as np

from src.config import load_config, repo_path

# gt.txt columns: frame, id, x, y, w, h, flag, class, visibility
PEDESTRIAN_CLASS = 1


def print_download_help(mot17_dir, url):
    print(f"MOT17 not found at {mot17_dir}")
    print(f"Download {url} (about 5.5 GB) and unzip it so the folders look like this:")
    seq = Path(mot17_dir) / "MOT17-02-FRCNN"
    print(f"  {seq / 'seqinfo.ini'}")
    print(f"  {seq / 'img1' / '000001.jpg'} ...")
    print(f"  {seq / 'gt' / 'gt.txt'}")
    print("Only the -FRCNN folders are used, the DPM and SDP copies have the same frames and can be deleted.")


def read_seqinfo(seq_dir):
    parser = configparser.ConfigParser()
    parser.read(Path(seq_dir) / "seqinfo.ini")
    s = parser["Sequence"]
    return {
        "name": s["name"],
        "dir": Path(seq_dir),
        "fps": float(s["frameRate"]),
        "width": int(s["imWidth"]),
        "height": int(s["imHeight"]),
        "length": int(s["seqLength"]),
        "im_dir": s["imDir"],
        "im_ext": s["imExt"],
    }


def frame_paths(info):
    # frame numbers start at 1, index 0 of the list is frame 1
    d = info["dir"] / info["im_dir"]
    return [d / f"{i:06d}{info['im_ext']}" for i in range(1, info["length"] + 1)]


def read_gt(seq_dir):
    # pedestrian rows only, one array per track: frame, x, y, w, h, visibility, sorted by frame
    gt = np.loadtxt(Path(seq_dir) / "gt" / "gt.txt", delimiter=",", ndmin=2)
    keep = (gt[:, 6] == 1) & (gt[:, 7] == PEDESTRIAN_CLASS)
    gt = gt[keep]
    tracks = {}
    for tid in np.unique(gt[:, 1]).astype(int):
        rows = gt[gt[:, 1] == tid]
        rows = rows[np.argsort(rows[:, 0])]
        tracks[tid] = rows[:, [0, 2, 3, 4, 5, 8]]
    return tracks


def valid_tracks(tracks, min_track_len, min_visibility):
    # targets: tracks visible above min_visibility on at least min_track_len frames
    return {tid: t for tid, t in tracks.items() if np.sum(t[:, 5] >= min_visibility) >= min_track_len}


def load_sequence(cfg, name):
    seq_dir = repo_path(cfg["paths"]["mot17_dir"]) / name
    info = read_seqinfo(seq_dir)
    tracks = read_gt(seq_dir)
    targets = valid_tracks(tracks, cfg["sim"]["min_track_len"], cfg["sim"]["min_visibility"])
    return info, tracks, targets


def main():
    cfg = load_config()
    mot17_dir = repo_path(cfg["paths"]["mot17_dir"])
    splits = [("train", cfg["sim"]["train_seqs"]), ("val", cfg["sim"]["val_seqs"]), ("test", cfg["sim"]["test_seqs"])]
    missing = [n for _, seqs in splits for n in seqs if not (mot17_dir / n / "seqinfo.ini").exists()]
    if missing:
        print_download_help(mot17_dir, cfg["paths"]["mot17_url"])
        print("Missing:", ", ".join(missing))
        sys.exit(1)

    print(f"{'split':6s} {'sequence':16s} {'fps':>4s} {'resolution':>10s} {'frames':>6s} {'tracks':>6s} {'targets':>7s}  frames found")
    for split, seqs in splits:
        for name in seqs:
            info, tracks, targets = load_sequence(cfg, name)
            found = sum(p.exists() for p in frame_paths(info))
            res = f"{info['width']}x{info['height']}"
            print(f"{split:6s} {name:16s} {info['fps']:4.0f} {res:>10s} {info['length']:6d} {len(tracks):6d} {len(targets):7d}  {found}/{info['length']}")


if __name__ == "__main__":
    main()
