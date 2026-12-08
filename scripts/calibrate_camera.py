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

# name, pan_dir, tilt_dir, ordered so the camera ends near where it started
DIRECTIONS = [
    ("right", 1, 0), ("left", -1, 0), ("down", 0, 1), ("up", 0, -1),
    ("right-down", 1, 1), ("left-up", -1, -1), ("right-up", 1, -1), ("left-down", -1, 1),
]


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
    print("\nMove test: the camera moves in 8 directions for", c["test_move_s"], "s each")
    thr = c["move_check_px"]
    width = c["analysis_width"]
    single_ok, diag_fail, wrong_sign = True, 0, False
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
        ok = pan_seen == pan_want and tilt_seen == tilt_want
        pos_txt = ""
        if pos_a is not None and pos_b is not None:
            pos_txt = f"  onvif position change ({pos_b[0] - pos_a[0]:+.3f}, {pos_b[1] - pos_a[1]:+.3f})"
        print(f"  {name:11s} shift ({shift[0]:+6.1f}, {shift[1]:+6.1f}) px  seen pan {pan_seen:5s} tilt {tilt_seen:4s}  {'OK' if ok else 'WRONG'}{pos_txt}")
        if not ok:
            if p != 0 and t != 0:
                diag_fail += 1
            else:
                single_ok = False
            if (pan_seen != "none" and pan_seen != pan_want) or (tilt_seen != "none" and tilt_seen != tilt_want):
                wrong_sign = True
    if wrong_sign:
        print("A direction is reversed. Set camera.invert_pan or camera.invert_tilt in configs/config.yaml and run again.")
    if single_ok and diag_fail:
        print("Single axis moves work but diagonals do not. The camera may move one axis at a time. Tell Claude before step 4.")
    if single_ok and not diag_fail and not wrong_sign:
        print("All 8 directions moved correctly and the camera stopped after each one.")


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


def measure_speed(camera, c, results, hfov, vfov):
    print("\nSpeed: short moves of", c["speed_durations_s"], "s, speed is the slope so start and stop delays cancel")
    if hfov <= 0 or vfov <= 0:
        print("FOV is unknown. Run --fov first or fill hfov_deg and vfov_deg in the config.")
        return
    h, w = camera.read_frame().shape[:2]
    aw = c["analysis_width"]
    ah = round(h * aw / w)
    for axis, ppd in (("pan", aw / hfov), ("tilt", ah / vfov)):
        durs, degs = [], []
        for d in c["speed_durations_s"]:
            for r in range(c["speed_repeats"]):
                sign = 1 if r % 2 == 0 else -1
                a = small_gray(still_frame(camera, c), aw)
                if axis == "pan":
                    camera.move(sign, 0)
                else:
                    camera.move(0, sign)
                t0 = time.time()
                time.sleep(d)
                t1 = time.time()
                camera.stop()
                b = small_gray(still_frame(camera, c), aw)
                shift = orb_shift(a, b, c["orb_features"])
                if shift is None:
                    print(f"  {axis} {d}s could not measure, shorten speed_durations_s or lower move_speed")
                    continue
                px = abs(shift[0] if axis == "pan" else shift[1])
                durs.append(t1 - t0)
                degs.append(px / ppd)
                print(f"  {axis} {t1 - t0:.2f}s moved {px:6.1f} px = {px / ppd:5.2f} deg")
        if len(set(np.round(durs, 1))) < 2:
            print(f"  not enough {axis} samples")
            continue
        slope, intercept = np.polyfit(durs, degs, 1)
        print(f"  {axis} speed {slope:.2f} deg/s (offset {intercept:+.2f} deg)")
        results[f"{axis}_speed_deg_s"] = round(float(slope), 2)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="show the live stream")
    parser.add_argument("--test_moves", action="store_true", help="move in 8 directions and check each one")
    parser.add_argument("--fov", action="store_true", help="measure the field of view")
    parser.add_argument("--speed", action="store_true", help="measure pan and tilt speed")
    parser.add_argument("--delay", action="store_true", help="measure command to motion delay")
    args = parser.parse_args()
    if not (args.preview or args.test_moves or args.fov or args.speed or args.delay):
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
    finally:
        camera.close()
        cv2.destroyAllWindows()

    if results:
        print("\nCopy into the camera section of configs/config.yaml:")
        for k, v in results.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
