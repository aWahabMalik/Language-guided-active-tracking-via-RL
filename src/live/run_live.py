import argparse
import threading
import time
from collections import deque

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from src.baselines.controllers import delay_steps
from src.config import load_config, repo_path
from src.env.sim_camera_env import ACTION_NAMES, ACTIONS
from src.eval.evaluate import make_controller
from src.grounding.clip_grounder import ClipGrounder
from src.live.steady import SteadyPolicy


# manual aiming keys to action index
AIM_KEYS = {ord("s"): 0, ord("a"): 1, ord("d"): 2, ord("w"): 3, ord("x"): 4}


class LiveState:
    # builds the same state vector as the simulator, the camera frame is the window
    def __init__(self, cfg):
        self.s = cfg["sim"]
        self.queue = deque([0] * delay_steps(cfg))
        self.motion = (0, 0)
        self.lost = 0
        self.new_target()

    def new_target(self):
        self.last_vis = None
        self.vel = (0.0, 0.0)
        self.last_dir = (0.0, 0.0)

    def sent(self, action):
        # the command sent delay_steps ago is the one moving the camera now
        self.queue.append(action)
        self.motion = ACTIONS[self.queue.popleft()]

    def observe(self, box, width, height, t):
        if box is not None:
            x, y, w, h = box
            rx, ry = (x + w / 2) / (width / 2) - 1, (y + h / 2) / (height / 2) - 1
            bw, bh = (min(x + w, width) - max(x, 0)) / width, (min(y + h, height) - max(y, 0)) / height
            if self.last_vis is not None and t > self.last_vis[0]:
                t0, px, py = self.last_vis
                vc = self.s["vel_clip"]
                self.vel = (float(np.clip((rx - px) / (t - t0), -vc, vc)), float(np.clip((ry - py) / (t - t0), -vc, vc)))
            self.last_vis = (t, rx, ry)
            self.last_dir = (rx, ry)
            self.lost = 0
        else:
            rx = ry = bw = bh = 0.0
            self.lost += 1
        obs = [float(box is not None), rx, ry, bw, bh, *self.vel, min(self.lost / self.s["max_lost_steps"], 1.0),
               *self.last_dir, *self.motion]
        if self.s["obs_pending_actions"]:
            q = [ACTIONS[a] for a in self.queue] or [(0, 0)]
            obs += [float(np.mean([p for p, _ in q])), float(np.mean([k for _, k in q]))]
        return np.array(obs, dtype=np.float32)


class Matcher:
    # decides if a tracked person fits the description, from scores averaged over a few steps
    def __init__(self, cfg, query):
        self.clip = ClipGrounder(cfg)
        self.query = query
        self.live = cfg["live"]
        self.history = {}
        self.bags = {}
        # a query like "without a bag" is not checked
        words = query.lower().replace(",", " ").replace(".", " ").split()
        self.needs_bag = any(w in self.live["bag_words"] for w in words) and not {"without", "no"} & set(words)
        # own copy of the detector, the tracking one keeps ByteTrack state
        self.bag_model = YOLO(cfg["detector"]["model"]) if self.needs_bag else None
        self.imgsz = cfg["detector"]["imgsz"]

    def reset(self):
        self.history = {}
        self.bags = {}

    def add_bags(self, frame, boxes, ids):
        # YOLO score of the best bag on each person, and how much CLIP prefers "with a bag"
        if len(ids) == 0:
            return
        r = self.bag_model.predict(frame, classes=self.live["bag_classes"], conf=self.live["bag_conf"], imgsz=self.imgsz,
                                   device=self.clip.device, verbose=False)[0].boxes
        found = list(zip(r.xyxy.cpu().numpy(), r.conf.cpu().numpy()))
        s = self.clip.similarity(frame, boxes, ["a photo of a person", "a photo of a person with a bag"])
        for i, (x, y, w, h), (plain, with_bag) in zip(ids, boxes, s):
            best = 0.0
            for (x1, y1, x2, y2), conf in found:
                inside = max(min(x + w, x2) - max(x, x1), 0) * max(min(y + h, y2) - max(y, y1), 0)
                if inside >= self.live["bag_overlap"] * (x2 - x1) * (y2 - y1):
                    best = max(best, float(conf))
            self.bags.setdefault(int(i), deque(maxlen=self.live["bag_checks"])).append((best, with_bag - plain))

    def has_bag(self, i):
        # None while there are too few checks
        h = self.bags.get(int(i), [])
        if len(h) < self.live["bag_checks"]:
            return None
        yolo, clip = np.mean(h, axis=0)
        return bool(yolo >= self.live["bag_yolo"] and clip >= self.live["bag_clip"])

    def add(self, frame, boxes, ids):
        for i, m in zip(ids, self.clip.margins(frame, boxes, self.query)):
            self.history.setdefault(int(i), deque(maxlen=self.live["drop_checks"])).append(m)

    def mean(self, i, n):
        # average person and colour margin of the last n checks, None if there are fewer
        h = list(self.history.get(int(i), []))[-n:]
        return np.mean(h, axis=0) if len(h) == n else None

    def find(self, frame, boxes, ids):
        # best person that fits, or None, and whether someone is still being checked
        self.history = {i: h for i, h in self.history.items() if i in ids}
        self.add(frame, boxes, ids)
        means = {int(i): self.mean(i, self.live["confirm_steps"]) for i in ids}
        fits = [i for i, m in means.items() if m is not None and m[0] >= self.live["match_person"] and m[1] >= self.live["match_colour"]]
        checking = any(m is None for m in means.values())
        if self.needs_bag:
            self.bags = {i: h for i, h in self.bags.items() if i in ids}
            self.add_bags(frame, boxes, ids)
            bag = {i: self.has_bag(i) for i in fits}
            checking = checking or None in bag.values()
            fits = [i for i in fits if bag[i]]
        return max(fits, key=lambda i: means[i][0], default=None), checking

    def still_fits(self, frame, box, i):
        self.add(frame, box[None], [i])
        m = self.mean(i, self.live["drop_checks"])
        return m is None or (m[0] >= self.live["drop_person"] and m[1] >= self.live["drop_colour"])


class TiltLimit:
    # the camera is at its top limit when tilting up does not shift the picture
    def __init__(self, cfg):
        live = cfg["live"]
        self.width, self.min_px = live["limit_width"], live["limit_min_px"]
        self.after, self.hold = live["limit_after_steps"], live["limit_hold_steps"]
        self.top_cut, self.bottom_cut = live["limit_mask_top"], live["limit_mask_bottom"]
        self.orb = cv2.ORB_create(live["limit_features"])
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev, self.total, self.left, self.age, self.at_top = None, 0.0, 0, 0, False

    def features(self, frame):
        g = cv2.cvtColor(cv2.resize(frame, (self.width, round(frame.shape[0] * self.width / frame.shape[1]))), cv2.COLOR_BGR2GRAY)
        # the camera prints its clock and name at the top and bottom, they never move
        mask = np.zeros(g.shape, np.uint8)
        mask[int(self.top_cut * g.shape[0]):int((1 - self.bottom_cut) * g.shape[0])] = 255
        return self.orb.detectAndCompute(g, mask)

    def shift_y(self, a, b):
        (ka, da), (kb, db) = a, b
        if da is None or db is None or len(ka) < 10 or len(kb) < 10:
            return 0.0
        m = self.matcher.match(da, db)
        if len(m) < 10:
            return 0.0
        pa = np.float32([ka[x.queryIdx].pt for x in m])
        pb = np.float32([kb[x.trainIdx].pt for x in m])
        M, _ = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        return 0.0 if M is None else float(M[1, 2])

    def update(self, frame, tilt):
        # tilt is the motion the camera should have now, -1 up, 1 down, the picture is only measured during an up move
        if tilt > 0:
            self.prev, self.at_top, self.total, self.left, self.age = None, False, 0.0, 0, 0
        elif tilt < 0 or self.left > 0:
            cur = self.features(frame)
            if self.prev is not None:
                self.total += self.shift_y(self.prev, cur)
            self.prev = cur
            if tilt < 0:
                self.left = self.after
            else:
                # the up move and the steps after it are over, decide from the size of the total shift
                self.left -= 1
                if self.left == 0:
                    self.at_top, self.age, self.total, self.prev = abs(self.total) < self.min_px, 0, 0.0, None
        # try again after a while, the decision can be wrong
        if self.at_top:
            self.age += 1
            if self.age > self.hold:
                self.at_top, self.age = False, 0
        return self.at_top


class CommandSender:
    # sends the newest command in the background so a slow camera reply does not slow the loop
    def __init__(self, camera):
        self.camera = camera
        self.want = 0
        self.have = 0
        self.errors = 0
        self.running = True
        self.wake = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def set(self, action):
        self.want = action
        self.wake.set()

    def loop(self):
        while self.running:
            self.wake.wait(0.1)
            self.wake.clear()
            action = self.want
            if action == self.have or not self.running:
                continue
            try:
                self.camera.move(*ACTIONS[action])
                self.have = action
            except Exception as ex:
                # have is unchanged, so the command is tried again
                self.errors += 1
                print("Camera command failed:", type(ex).__name__)

    def close(self):
        # wait for a command in progress, so nothing is sent after the final stop
        self.running = False
        self.wake.set()
        self.thread.join(timeout=self.camera.timeout + 1)


def detect(model, frame, cfg, device):
    # person boxes as x, y, w, h and their ByteTrack ids, only people with an id
    d = cfg["detector"]
    r = model.track(frame, persist=True, classes=[d["person_class"]], conf=cfg["live"]["conf"], imgsz=d["imgsz"],
                    tracker=d["tracker"], device=device, verbose=False)[0]
    if len(r.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros((0, 4))
    b = r.boxes.xyxy.cpu().numpy()
    b = np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])
    if r.boxes.id is None:
        return np.zeros((0, 4)), np.zeros(0, dtype=int), b
    return b, r.boxes.id.cpu().numpy().astype(int), b


class FaceFinder:
    # runs a pose model in the background on the newest frame, gives head squares as center x, y and half size
    def __init__(self, cfg, device):
        live = cfg["live"]
        self.model = YOLO(live["pose_model"])
        self.device, self.imgsz = device, live["pose_imgsz"]
        self.kp_conf, self.face_scale, self.face_pad = live["face_kp_conf"], live["face_scale"], live["face_pad"]
        self.model.predict(np.zeros((360, 640, 3), np.uint8), imgsz=self.imgsz, device=device, verbose=False)
        self.frame, self.heads = None, np.zeros((0, 3))
        self.lock, self.wake, self.running = threading.Lock(), threading.Event(), True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def set(self, frame):
        with self.lock:
            self.frame = frame
        self.wake.set()

    def get(self):
        with self.lock:
            return self.heads.copy()

    def loop(self):
        while self.running:
            if not self.wake.wait(0.1):
                continue
            self.wake.clear()
            with self.lock:
                frame, self.frame = self.frame, None
            if frame is None:
                continue
            r = self.model.predict(frame, imgsz=self.imgsz, device=self.device, verbose=False)[0]
            heads = []
            if len(r.boxes) and r.keypoints is not None and r.keypoints.conf is not None:
                xy, conf, w = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy(), r.boxes.xywh[:, 2].cpu().numpy()
                for i in range(len(xy)):
                    # nose, eyes and ears
                    pts = xy[i, :5][conf[i, :5] > self.kp_conf]
                    if len(pts):
                        c = pts.mean(axis=0)
                        half = max(self.face_scale * w[i], self.face_pad * np.abs(pts - c).max())
                        heads.append((c[0], c[1], half))
            with self.lock:
                self.heads = np.array(heads).reshape(-1, 3)

    def close(self):
        self.running = False
        self.wake.set()
        self.thread.join(timeout=2.0)


def blur_square(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(max(x1, 0)), int(max(y1, 0)), int(min(x2, w)), int(min(y2, h))
    part = img[y1:y2, x1:x2]
    if part.size:
        k = max(part.shape[:2]) // 2 * 2 + 1
        img[y1:y2, x1:x2] = cv2.blur(part, (k, k))


def blur_faces(img, boxes, heads, keep_box, frac):
    # blur every head found by the pose model, and the top of each person box without one, except inside keep_box
    def inside(px, py, b):
        return b is not None and b[0] <= px <= b[0] + b[2] and b[1] <= py <= b[1] + b[3]
    for cx, cy, half in heads:
        if not inside(cx, cy, keep_box):
            blur_square(img, cx - half, cy - half, cx + half, cy + half)
    for b in boxes:
        x, y, w, h = b
        if keep_box is not None and np.allclose(b, keep_box):
            continue
        if not any(inside(cx, cy, b) for cx, cy, _ in heads):
            blur_square(img, x, y, x + w, y + frac * h)


def zoom_view(img, box, level):
    # digital zoom, crop around the target (or the middle) and scale back up
    if level <= 1:
        return img
    h, w = img.shape[:2]
    cw, ch = int(w / level), int(h / level)
    cx, cy = (box[0] + box[2] / 2, box[1] + box[3] / 2) if box is not None else (w / 2, h / 2)
    x, y = int(np.clip(cx - cw / 2, 0, w - cw)), int(np.clip(cy - ch / 2, 0, h - ch))
    return cv2.resize(img[y:y + ch, x:x + cw], (w, h))


def draw(frame, boxes, all_boxes, target, level, lines, cfg, blur, message=None, heads=None):
    live = cfg["live"]
    scale = live["display_width"] / frame.shape[1]
    img = cv2.resize(frame, (live["display_width"], int(round(frame.shape[0] * scale))))
    if blur:
        keep = None if blur == "all" or target is None else boxes[target] * scale
        heads = np.zeros((0, 3)) if heads is None else heads * scale
        blur_faces(img, all_boxes * scale, heads, keep, live["face_frac"])
    for i, (x, y, w, h) in enumerate(boxes * scale):
        color, thick = ((0, 0, 255), 3) if i == target else ((180, 180, 180), 1)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, thick)
    img = zoom_view(img, boxes[target] * scale if target is not None else None, level)
    if message:
        (tw, th), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
        x, y = (img.shape[1] - tw) // 2, img.shape[0] // 2
        cv2.rectangle(img, (x - 20, y - th - 20), (x + tw + 20, y + 25), (0, 0, 160), -1)
        cv2.putText(img, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    # black bar under the picture, the camera prints its own text inside the picture
    bar = np.zeros((28 * len(lines) + 10, img.shape[1], 3), dtype=np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (10, 25 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return np.vstack([img, bar])


def print_summary(log, sender):
    df = pd.DataFrame(log)
    # count from the first grounding on
    df = df[df["target_id"] >= 0]
    if df.empty:
        print("No person was grounded")
        return
    vis = df["visible"].astype(bool)
    hz = (len(df) - 1) / max(df["time"].iloc[-1] - df["time"].iloc[0], 1e-6)
    print(f"\nSteps {len(df)}, loop rate {hz:.1f} Hz, slowest step {df['work_ms'].max():.0f} ms")
    print(f"Target visible {vis.mean():.1%}, center error {df.loc[vis, 'center_err'].mean():.3f}, "
          f"losses {int((vis.shift(fill_value=True) & ~vis).sum())}, groundings {int(df['grounded'].sum())}, "
          f"moving {(df['action'] > 0).mean():.1%}, "
          f"action changes {(df['action'].diff().fillna(0) != 0).mean():.1%}, command errors {sender.errors if sender else 0}")


def run(cfg, args):
    live = cfg["live"]
    if live["control_hz"] != cfg["sim"]["control_hz"]:
        raise ValueError("live.control_hz must match sim.control_hz")
    from src.ptz.camera import PTZCamera
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    policy = SteadyPolicy(make_controller(args.controller, cfg), cfg)
    limit = TiltLimit(cfg)
    policy.reset()
    model = YOLO(cfg["detector"]["model"])
    state = LiveState(cfg)
    out_dir = repo_path(live["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{args.controller}_{time.strftime('%Y%m%d_%H%M%S')}"
    log, writer, sender = [], None, None
    target_id, held, level, action = -1, False, 0, 0
    aiming, aim_action = args.aim, 0
    period = 1.0 / live["control_hz"]

    with PTZCamera(cfg) as camera:
        # load both models before the loop, the first call is slow
        frame = camera.read_frame()
        detect(model, frame, cfg, device)
        matcher = Matcher(cfg, args.query)
        matcher.add(frame, np.array([[0, 0, 100, 200]]), [-1])
        if matcher.needs_bag:
            print("The query mentions a bag, a person is only followed once a bag is seen on them")
            matcher.add_bags(frame, np.array([[0, 0, 100, 200]]), [-1])
        matcher.reset()
        if not args.no_move:
            sender = CommandSender(camera)
        # face blur finds heads with a pose model in the background, so the loop rate stays the same
        blur = "all" if args.blur_all else "others" if args.blur_others else None
        faces = FaceFinder(cfg, device) if blur else None
        print(f"Looking for: {args.query}. Keys: q quit, g ground again, z zoom, space switch aiming and tracking")
        print("Aiming keys: a left, d right, w up, x down, s stop")
        start = next_t = time.time()
        force = False
        try:
            while True:
                t0 = time.time()
                frame, t_frame, _ = camera.read_frame_info()
                if t0 - t_frame > live["stale_frame_s"]:
                    print("Video stream stopped, quitting")
                    break
                fh, fw = frame.shape[:2]
                if faces:
                    faces.set(frame)
                boxes, ids, all_boxes = detect(model, frame, cfg, device)

                # search at the start, when lost for too long, when the target stops fitting, or on the g key
                grounded = checking = False
                if force:
                    target_id, force = -1, False
                    matcher.reset()
                if target_id in ids and len(log) % live["verify_every"] == 0:
                    if not matcher.still_fits(frame, boxes[ids == target_id][0], target_id):
                        print(f"Dropped id {target_id}, it does not fit the description")
                        target_id = -1
                        matcher.reset()
                searching = target_id not in ids and (target_id < 0 or state.lost >= cfg["grounding"]["regrounding_steps"])
                if searching and not aiming:
                    best, checking = matcher.find(frame, boxes, ids)
                    if best is not None:
                        print(f"Following id {best}, scores {matcher.mean(best, live['confirm_steps']).round(3)}, people {len(ids)}")
                        state.new_target()
                        target_id, grounded, searching = best, True, False

                hit = np.flatnonzero(ids == target_id)
                target = int(hit[0]) if len(hit) else None
                obs = state.observe(boxes[target] if target is not None else None, fw, fh, t_frame)
                policy.at_top = limit.update(frame, state.motion[1])
                if aiming:
                    action, held = aim_action, True
                elif target is None and (target_id < 0 or state.lost >= cfg["sim"]["max_lost_steps"]):
                    # lost as long as a simulated episode allows, stop and wait for a person to ground
                    action, held = 0, True
                else:
                    if held:
                        policy.reset()
                        held = False
                    action = int(policy(obs))
                state.sent(action if sender else 0)
                if sender:
                    sender.set(action)

                status = "AIMING a d w x, s stop, space start" if aiming else "following" if target is not None else "stopped" if held else f"lost {state.lost} steps"
                message = "Not found as described" if searching and not aiming and not checking else None
                lines = [f"query: {args.query}", f"{args.controller}  {ACTION_NAMES[action]}  {status}" + ("" if sender else "  (no move)")]
                img = draw(frame, boxes, all_boxes, target, live["zoom_levels"][level], lines, cfg, blur, message, faces.get() if faces else None)
                if args.record:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out_dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 live["control_hz"], (img.shape[1], img.shape[0]))
                    writer.write(img)
                cv2.imshow("live tracking", img)
                key = cv2.waitKey(1) & 0xFF
                log.append({"time": t0 - start, "target_id": target_id, "visible": target is not None, "rx": obs[1], "ry": obs[2],
                            "center_err": float(np.hypot(obs[1], obs[2]) / np.sqrt(2)), "action": action, "grounded": grounded, "not_found": message is not None,
                            "people": len(ids), "work_ms": (time.time() - t0) * 1000})
                closed = cv2.getWindowProperty("live tracking", cv2.WND_PROP_VISIBLE) < 1
                if key == ord("q") or closed or (args.seconds and time.time() - start > args.seconds):
                    break
                if key == ord("z"):
                    level = (level + 1) % len(live["zoom_levels"])
                force = force or key == ord("g")
                if key == ord(" "):
                    # stop, and ground from scratch when tracking starts
                    aiming, aim_action, target_id = not aiming, 0, -1
                    state.new_target()
                elif aiming and key in AIM_KEYS:
                    aim_action = AIM_KEYS[key]
                # hold the loop rate, skip ahead instead of catching up after a slow step
                next_t = max(next_t + period, time.time())
                time.sleep(max(next_t - time.time(), 0))
        except KeyboardInterrupt:
            print("Stopped with Ctrl+C")
        finally:
            # the camera itself is stopped when the with block closes it
            if sender:
                sender.close()
            if faces:
                faces.close()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            # saved here so an error does not lose the log
            if log:
                pd.DataFrame(log).to_csv(out_dir / f"{name}.csv", index=False)
    if log:
        print_summary(log, sender)
        print(f"Saved {out_dir / name}.csv" + (" and .mp4" if writer is not None else ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="description of the person to follow")
    parser.add_argument("--controller", default="ppo", choices=["ppo", "kalman"])
    parser.add_argument("--blur_others", action="store_true", help="blur the faces of everyone except the target")
    parser.add_argument("--blur_all", action="store_true", help="blur every face, the target too, only in the window and the recording")
    parser.add_argument("--record", action="store_true", help="save the displayed video")
    parser.add_argument("--no_move", action="store_true", help="show what would be sent without moving the camera")
    parser.add_argument("--aim", action="store_true", help="start in manual aiming, space starts the tracking")
    parser.add_argument("--seconds", type=float, default=0, help="stop after this many seconds, 0 means until q")
    run(load_config(), parser.parse_args())


if __name__ == "__main__":
    main()
