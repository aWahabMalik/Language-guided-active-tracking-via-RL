import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.ptz.camera import PTZCamera  # noqa: E402

# name, pan_dir, tilt_dir, one axis at a time, ordered so the camera ends near where it started
DIRECTIONS = [("right", 1, 0), ("left", -1, 0), ("down", 0, 1), ("up", 0, -1)]


def small_gray(frame, width):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def orb_shift(a, b, n_features):
    # median image shift from a to b using matched ORB features, None if unreliable
    orb = cv2.ORB_create(n_features)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    matches = sorted(matches, key=lambda m: m.distance)[:300]
    if len(matches) < 15:
        return None
    d = np.array([np.array(kb[m.trainIdx].pt) - np.array(ka[m.queryIdx].pt) for m in matches])
    med = np.median(d, axis=0)
    inliers = np.sum(np.linalg.norm(d - med, axis=1) < 3.0)
    if inliers < 15:
        return None
    return float(med[0]), float(med[1])


def wait_new_frame(camera, after_time, timeout):
    # first frame that arrived after a given time
    t0 = time.time()
    while time.time() - t0 < timeout:
        frame, t, _ = camera.read_frame_info()
        if frame is not None and t > after_time:
            return frame
        time.sleep(0.005)
    raise RuntimeError("No new frame from the stream")


def still_frame(camera, c):
    time.sleep(c["settle_s"])
    return wait_new_frame(camera, time.time(), 2.0)


def sign_word(v, thr, pos, neg):
    if abs(v) < thr:
        return "none"
    return pos if v > 0 else neg


def test_moves(camera, c):
    print("\nMove test: the camera moves in 4 directions for", c["test_move_s"], "s each")
    thr = c["move_check_px"]
    width = c["analysis_width"]
    all_ok, wrong_sign = True, False
    for name, p, t in DIRECTIONS:
        a = small_gray(still_frame(camera, c), width)
        pos_a = safe_position(camera)
        camera.move(p, t)
        time.sleep(c["test_move_s"])
        camera.stop()
        b = small_gray(still_frame(camera, c), width)
        pos_b = safe_position(camera)
        shift = orb_shift(a, b, c["orb_features"])
        if shift is None:
            print(f"  {name:11s} could not measure image shift (moved too far or scene has no texture)")
            continue
        # camera turning right makes the scene move left in the image
        pan_seen = sign_word(-shift[0], thr, "right", "left")
        tilt_seen = sign_word(-shift[1], thr, "down", "up")
        pan_want = {1: "right", -1: "left", 0: "none"}[p]
        tilt_want = {1: "down", -1: "up", 0: "none"}[t]
        # only commanded axes are judged, panning a tilted camera also shifts the scene vertically
        ok = (p == 0 or pan_seen == pan_want) and (t == 0 or tilt_seen == tilt_want)
        pos_txt = ""
        if pos_a is not None and pos_b is not None:
            pos_txt = f"  onvif position change ({pos_b[0] - pos_a[0]:+.3f}, {pos_b[1] - pos_a[1]:+.3f})"
        print(f"  {name:11s} shift ({shift[0]:+6.1f}, {shift[1]:+6.1f}) px  seen pan {pan_seen:5s} tilt {tilt_seen:4s}  {'OK' if ok else 'WRONG'}{pos_txt}")
        if not ok:
            all_ok = False
            pan_reversed = p != 0 and pan_seen not in ("none", pan_want)
            tilt_reversed = t != 0 and tilt_seen not in ("none", tilt_want)
            if pan_reversed or tilt_reversed:
                wrong_sign = True
    if wrong_sign:
        print("A direction is reversed. Set camera.invert_pan or camera.invert_tilt in configs/config.yaml and run again.")
    if all_ok:
        print("All 4 directions moved correctly and the camera stopped after each one.")


def safe_position(camera):
    try:
        return camera.get_position()
    except Exception:
        return None


def preview(camera, text):
    # live view with a center cross and edge marks, q to close
    print(text)
    while True:
        frame = camera.read_frame()
        h, w = frame.shape[:2]
        cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 255, 0), 1)
        cv2.line(frame, (0, h // 2), (w, h // 2), (0, 255, 0), 1)
        cv2.putText(frame, "q to close", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("camera", cv2.resize(frame, (960, round(h * 960 / w))))
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


def ask_float(prompt):
    while True:
        try:
            return float(input(prompt).strip())
        except ValueError:
            print("Please type a number.")


def measure_fov(camera, results):
    print("\nField of view")
    h, w = camera.read_frame().shape[:2]
    typed = input("If you know the horizontal FOV in degrees from the datasheet, type it, otherwise press Enter: ").strip()
    if typed:
        hfov = float(typed)
    else:
        preview(camera, "Point the camera straight at a flat wall. Put a tape mark on the wall at the left and right edge of the image. Press q when done.")
        dist = ask_float("Distance from the camera lens to the wall in cm: ")
        width = ask_float("Distance between the two tape marks in cm: ")
        hfov = math.degrees(2 * math.atan(width / (2 * dist)))
    # vertical FOV from the image aspect ratio with a pinhole model
    vfov = math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * h / w))
    print(f"Frame {w}x{h}, hfov {hfov:.1f} deg, vfov {vfov:.1f} deg")
    results["hfov_deg"] = round(hfov, 2)
    results["vfov_deg"] = round(vfov, 2)


def motion_profile(camera, c, pan_dir, tilt_dir):
    # frame to frame image shift while moving, list of (seconds since command, speed along the moved axis in px/s)
    aw = c["analysis_width"]
    frame = still_frame(camera, c)
    _, _, last_id = camera.read_frame_info()
    prev = small_gray(frame, aw).astype(np.float32)
    window = cv2.createHanningWindow(prev.shape[::-1], cv2.CV_32F)
    samples = []
    t0 = time.time()
    camera.move(pan_dir, tilt_dir)
    while time.time() - t0 < c["speed_move_s"]:
        frame, t, fid = camera.read_frame_info()
        if fid == last_id:
            time.sleep(0.002)
            continue
        cur = small_gray(frame, aw).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(prev, cur, window)
        # frame ids count every decoded frame, so skipped frames are accounted for
        n = fid - last_id
        shift = abs(dx) if pan_dir != 0 else abs(dy)
        samples.append((t - t0, shift * camera.fps / n))
        prev, last_id = cur, fid
    camera.stop()
    return samples


def print_profile(samples, bin_s):
    # mean speed per time bin so acceleration is visible
    line = []
    edges = np.arange(0, samples[-1][0] + bin_s, bin_s)
    for lo in edges:
        v = [s for t, s in samples if lo <= t < lo + bin_s]
        if v:
            line.append(f"{lo:.1f}s:{np.mean(v):.0f}")
    print("    speed px/s by time:", " ".join(line))


def measure_speed(camera, c, results, hfov, vfov):
    print(f"\nSpeed: move {c['speed_move_s']} s per run and track the image frame by frame")
    h, w = camera.read_frame().shape[:2]
    aw = c["analysis_width"]
    ah = round(h * aw / w)
    print(f"  stream fps {camera.fps:.1f}, speeds are in pixels of a {aw}x{ah} image")
    for axis, size, fov in (("pan", aw, hfov), ("tilt", ah, vfov)):
        tops, onsets, rises = [], [], []
        for r in range(c["speed_repeats"]):
            sign = 1 if r % 2 == 0 else -1
            samples = motion_profile(camera, c, sign, 0) if axis == "pan" else motion_profile(camera, c, 0, sign)
            if len(samples) < 10:
                print(f"  {axis} run {r + 1}: too few frames")
                continue
            # top speed is the median over the last part of the move
            tail = [s for t, s in samples if t >= c["speed_move_s"] * (1 - c["speed_steady_frac"])]
            top = float(np.median(tail))
            moving = [t for t, s in samples if s > c["speed_onset_frac"] * top]
            near_top = [t for t, s in samples if s > 0.9 * top]
            onset = moving[0] if moving else float("nan")
            rise = (near_top[0] - onset) if near_top else float("nan")
            tops.append(top)
            onsets.append(onset)
            rises.append(rise)
            print(f"  {axis} run {r + 1}: top {top:.0f} px/s, starts after {onset * 1000:.0f} ms, reaches 90% after another {rise * 1000:.0f} ms")
            if r == 0:
                print_profile(samples, c["speed_bin_s"])
        if not tops:
            continue
        top = float(np.median(tops))
        frac = top / size
        print(f"  {axis}: top speed {top:.0f} px/s = {frac:.3f} of the view per second, start {np.median(onsets) * 1000:.0f} ms, ramp {np.median(rises) * 1000:.0f} ms")
        results[f"{axis}_speed_view_frac_s"] = round(frac, 4)
        results[f"{axis}_ramp_ms"] = int(round(float(np.median(rises)) * 1000))
        if fov > 0:
            results[f"{axis}_speed_deg_s"] = round(frac * fov, 2)
        else:
            print(f"  {axis} speed in deg/s needs the FOV, run --fov or fill it in the config")


def measure_delay(camera, c, results):
    print("\nDelay: time from move command to visible motion in the stream")
    print("This includes network, motor start and video stream latency, which is the delay the controller sees.")
    aw = c["analysis_width"]
    delays = []
    for r in range(c["delay_repeats"]):
        sign = 1 if r % 2 == 0 else -1
        ref = small_gray(still_frame(camera, c), aw).astype(np.float32)
        window = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
        last_id = camera.read_frame_info()[2]
        t0 = time.time()
        camera.move(sign, 0)
        onset = None
        while time.time() - t0 < c["delay_timeout_s"]:
            frame, t, fid = camera.read_frame_info()
            if fid == last_id or t <= t0:
                time.sleep(0.002)
                continue
            last_id = fid
            cur = small_gray(frame, aw).astype(np.float32)
            (dx, dy), _ = cv2.phaseCorrelate(ref, cur, window)
            if math.hypot(dx, dy) > c["delay_shift_px"]:
                onset = t
                break
        camera.stop()
        if onset is None:
            print(f"  try {r + 1}: no motion seen within {c['delay_timeout_s']} s")
            continue
        delays.append((onset - t0) * 1000)
        print(f"  try {r + 1}: {delays[-1]:.0f} ms")
    if delays:
        med = float(np.median(delays))
        print(f"  median delay {med:.0f} ms")
        results["delay_ms"] = int(round(med))


def frame_diff(a, b):
    # mean absolute pixel change between two small gray frames
    return float(np.mean(cv2.absdiff(a, b)))


def run_until_still(camera, c, pan_dir, tilt_dir):
    # move until the image stops changing (end stop), return video times of first and last motion
    aw = c["analysis_width"]
    prev = small_gray(still_frame(camera, c), aw)
    last_id = camera.read_frame_info()[2]
    t0 = time.time()
    first, last = None, None
    camera.move(pan_dir, tilt_dir)
    try:
        while time.time() - t0 < c["sweep_timeout_s"]:
            frame, t, fid = camera.read_frame_info()
            if fid == last_id or t <= t0:
                time.sleep(0.002)
                continue
            last_id = fid
            cur = small_gray(frame, aw)
            if frame_diff(prev, cur) > c["sweep_motion_diff"]:
                if first is None:
                    first = t
                last = t
            elif last is not None and t - last > c["sweep_still_s"]:
                break
            prev = cur
    finally:
        camera.stop()
    return first, last, t0


def measure_sweep(camera, c, cam_cfg, results):
    print("\nSweep: move from one end stop to the other and time it from the video")
    print("Start and end are both seen in the video, so the command delay cancels out.")
    for axis, range_deg, sign_dirs in (("pan", cam_cfg["pan_range_deg"], ((1, 0), (-1, 0))),
                                       ("tilt", cam_cfg["tilt_range_deg"], ((0, 1), (0, -1)))):
        speeds = []
        print(f"  {axis}: going to the first end stop")
        run_until_still(camera, c, *sign_dirs[0])
        for r in range(c["sweep_repeats"]):
            d = sign_dirs[(r + 1) % 2]
            first, last, _ = run_until_still(camera, c, *d)
            if first is None or last is None or last - first < 1.0:
                print(f"  {axis} sweep {r + 1}: no clear motion seen")
                continue
            dur = last - first
            speeds.append(range_deg / dur)
            print(f"  {axis} sweep {r + 1}: {dur:.2f} s over {range_deg} deg = {speeds[-1]:.2f} deg/s")
        if speeds:
            sp = float(np.median(speeds))
            results[f"{axis}_speed_deg_s"] = round(sp, 2)
            print(f"  {axis}: median {sp:.2f} deg/s")
        # back to the middle of the range
        if speeds:
            back = sign_dirs[c["sweep_repeats"] % 2]
            camera.move(*back)
            time.sleep(range_deg / 2 / sp)
            camera.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="show the live stream")
    parser.add_argument("--test_moves", action="store_true", help="move in 4 directions and check each one")
    parser.add_argument("--fov", action="store_true", help="measure the field of view")
    parser.add_argument("--speed", action="store_true", help="measure pan and tilt speed")
    parser.add_argument("--delay", action="store_true", help="measure command to motion delay")
    parser.add_argument("--sweep", action="store_true", help="measure pan and tilt speed by timing end stop to end stop")
    args = parser.parse_args()
    if not (args.preview or args.test_moves or args.fov or args.speed or args.delay or args.sweep):
        parser.print_help()
        return

    cfg = load_config()
    c = cfg["calib"]
    results = {}
    camera = PTZCamera(cfg)
    try:
        h, w = camera.read_frame().shape[:2]
        print(f"Stream frame size {w}x{h}, move_speed {cfg['camera']['move_speed']}")
        if args.preview:
            preview(camera, "Live view. Press q to close.")
        if args.test_moves:
            test_moves(camera, c)
        if args.fov:
            measure_fov(camera, results)
        if args.speed:
            hfov = results.get("hfov_deg", cfg["camera"]["hfov_deg"])
            vfov = results.get("vfov_deg", cfg["camera"]["vfov_deg"])
            measure_speed(camera, c, results, hfov, vfov)
        if args.delay:
            measure_delay(camera, c, results)
        if args.sweep:
            measure_sweep(camera, c, cfg["camera"], results)
    finally:
        camera.close()
        cv2.destroyAllWindows()

    if results:
        print("\nCopy into the camera section of configs/config.yaml:")
        for k, v in results.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
