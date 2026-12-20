from collections import deque

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.config import load_config, repo_path
from src.data.mot import frame_paths, load_sequence

# action index to (pan, tilt), pan +1 right, tilt +1 down, one axis at a time
ACTIONS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES = ["stop", "left", "right", "up", "down"]


def load_episodes(cfg, seq_names):
    # one episode per target track, with ground truth boxes for every frame of the track
    seqs, episodes = [], []
    cache_dir = repo_path(cfg["paths"]["cache_dir"])
    for name in seq_names:
        info, _, targets = load_sequence(cfg, name)
        matched = np.load(cache_dir / f"{name}.npz")["matched"]
        seqs.append({"info": info, "paths": frame_paths(info)})
        for tid, t in targets.items():
            # MOT boxes are 1-based, then trim to the part where the target is visible with its center inside the image
            t = t.copy()
            t[:, 1:3] -= 1
            cx, cy = t[:, 1] + t[:, 3] / 2, t[:, 2] + t[:, 4] / 2
            good = np.where((t[:, 5] >= cfg["sim"]["min_visibility"]) & (cx >= 0) & (cx < info["width"])
                            & (cy >= 0) & (cy < info["height"]))[0]
            if len(good) < cfg["sim"]["min_track_len"]:
                continue
            t = t[good[0]:good[-1] + 1]
            frames = np.arange(int(t[0, 0]), int(t[-1, 0]) + 1)
            # fill gaps in the ground truth by interpolation
            gt = np.column_stack([np.interp(frames, t[:, 0], t[:, k]) for k in range(1, 5)])
            m = matched[matched[:, 1] == tid]
            dets = {int(r[0]): r[2:6] for r in m}
            episodes.append({"seq": len(seqs) - 1, "track": tid, "frames": frames, "gt": gt, "dets": dets})
    return seqs, episodes


class SimCameraEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, seq_names=None):
        super().__init__()
        self.cfg = cfg or load_config()
        s = self.cfg["sim"]
        c = self.cfg["camera"]
        self.seqs, self.episodes = load_episodes(self.cfg, seq_names or s["train_seqs"])
        self.control_hz = s["control_hz"]
        self.delay_steps = int(round(c["delay_ms"] / 1000 * self.control_hz)) if s["use_delay"] else 0
        self.pending = s["obs_pending_actions"]
        self.action_space = spaces.Discrete(len(ACTIONS))
        vc = s["vel_clip"]
        # visible, x, y, w, h, vx, vy, lost, last dir x, y, motion pan, tilt, pending pan, tilt
        low = [0, -1, -1, 0, 0, -vc, -vc, 0, -1, -1, -1, -1, -1, -1]
        high = [1, 1, 1, 1, 1, vc, vc, 1, 1, 1, 1, 1, 1, 1]
        n = 14 if self.pending else 12
        self.observation_space = spaces.Box(np.array(low[:n], dtype=np.float32), np.array(high[:n], dtype=np.float32))
        self.ep = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        idx = options["episode"] if options and "episode" in options else int(self.np_random.integers(len(self.episodes)))
        self.ep = self.episodes[idx]
        info = self.seqs[self.ep["seq"]]["info"]
        s = self.cfg["sim"]
        c = self.cfg["camera"]
        self.W, self.H = info["width"], info["height"]
        self.ww, self.wh = s["window_frac"] * self.W, s["window_frac"] * self.H
        frame_step = max(1, int(round(info["fps"] / self.control_hz)))
        dt = frame_step / info["fps"] if s["scale_speed_by_frame_dt"] else 1.0 / self.control_hz
        self.pan_px = c["pan_speed_view_frac_s"] * self.ww * dt
        self.tilt_px = c["tilt_speed_view_frac_s"] * self.wh * dt
        self.dt = dt
        # step k shows track frame index self.idx[k]
        self.idx = np.arange(0, len(self.ep["frames"]), frame_step)
        self.k = 0
        gx, gy = self.gt_center(0)
        self.cx, self.cy = self.clamp(gx, gy)
        self.queue = deque([0] * self.delay_steps)
        self.prev_action = 0
        self.motion = (0, 0)
        self.lost = 0
        self.out_steps = 0
        self.last_vis = None
        self.last_dir = (0.0, 0.0)
        self.vel = (0.0, 0.0)
        obs, vis = self.observe()
        return obs, self.step_info(vis)

    def clamp(self, x, y):
        x = min(max(x, self.ww / 2), self.W - self.ww / 2)
        y = min(max(y, self.wh / 2), self.H - self.wh / 2)
        return x, y

    def gt_center(self, k):
        x, y, w, h = self.ep["gt"][self.idx[k]]
        return x + w / 2, y + h / 2

    def frame_no(self):
        return int(self.ep["frames"][self.idx[self.k]])

    def rel(self, x, y):
        # position relative to window center in half window units
        return (x - self.cx) / (self.ww / 2), (y - self.cy) / (self.wh / 2)

    def detection(self):
        # matched detection box if its center is inside the window, else None
        box = self.ep["dets"].get(self.frame_no())
        if box is None:
            return None
        rx, ry = self.rel(box[0] + box[2] / 2, box[1] + box[3] / 2)
        return box if abs(rx) <= 1 and abs(ry) <= 1 else None

    def observe(self):
        box = self.detection()
        vis = box is not None
        s = self.cfg["sim"]
        if vis:
            x1, y1 = max(box[0], self.cx - self.ww / 2), max(box[1], self.cy - self.wh / 2)
            x2 = min(box[0] + box[2], self.cx + self.ww / 2)
            y2 = min(box[1] + box[3], self.cy + self.wh / 2)
            rx, ry = self.rel(box[0] + box[2] / 2, box[1] + box[3] / 2)
            bw, bh = (x2 - x1) / self.ww, (y2 - y1) / self.wh
            if self.last_vis is not None:
                k0, px, py = self.last_vis
                steps = (self.k - k0) * self.dt
                vc = s["vel_clip"]
                self.vel = (float(np.clip((rx - px) / steps, -vc, vc)), float(np.clip((ry - py) / steps, -vc, vc)))
            self.last_vis = (self.k, rx, ry)
            self.last_dir = (rx, ry)
            self.lost = 0
        else:
            rx = ry = bw = bh = 0.0
            self.lost += 1
        obs = [float(vis), rx, ry, bw, bh, self.vel[0], self.vel[1], min(self.lost / s["max_lost_steps"], 1.0),
               self.last_dir[0], self.last_dir[1], self.motion[0], self.motion[1]]
        if self.pending:
            q = [ACTIONS[a] for a in self.queue] or [(0, 0)]
            obs += [float(np.mean([p for p, _ in q])), float(np.mean([t for _, t in q]))]
        return np.array(obs, dtype=np.float32), vis

    def step_info(self, vis):
        gx, gy = self.gt_center(self.k)
        rx, ry = self.rel(gx, gy)
        in_view = abs(rx) <= 1 and abs(ry) <= 1
        err = float(np.hypot(rx, ry) / np.sqrt(2)) if in_view else float("nan")
        return {"in_view": in_view, "center_err": err, "visible": vis, "frame": self.frame_no(),
                "seq": self.seqs[self.ep["seq"]]["info"]["name"], "track": self.ep["track"],
                "window": (self.cx, self.cy, self.ww, self.wh)}

    def step(self, action):
        action = int(action)
        s = self.cfg["sim"]
        # command goes into the delay queue, the oldest command is applied now
        self.queue.append(action)
        applied = self.queue.popleft()
        self.motion = ACTIONS[applied]
        self.cx, self.cy = self.clamp(self.cx + self.motion[0] * self.pan_px, self.cy + self.motion[1] * self.tilt_px)
        self.k += 1
        obs, vis = self.observe()
        info = self.step_info(vis)
        reward = 1.0 - info["center_err"] if info["in_view"] else -1.0
        if action != self.prev_action:
            reward -= s["jerk_penalty"]
        self.prev_action = action
        # lost means the target itself is out of the window, detector misses alone do not end the episode
        self.out_steps = 0 if info["in_view"] else self.out_steps + 1
        terminated = self.out_steps >= s["max_lost_steps"]
        if terminated:
            reward -= s["lost_penalty"]
        truncated = not terminated and self.k >= len(self.idx) - 1
        return obs, float(reward), terminated, truncated, info


def draw_box(img, box, scale, color, thick=2):
    x, y, w, h = [v * scale for v in box]
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, thick)


def draw_view(img, env, info, scale, steps, action, total, caption=None):
    # window (yellow), ground truth (green), visible detection (red), and a status line
    cx, cy, ww, wh = info["window"]
    draw_box(img, (cx - ww / 2, cy - wh / 2, ww, wh), scale, (0, 255, 255), 3)
    draw_box(img, env.ep["gt"][env.idx[env.k]], scale, (0, 255, 0))
    det = env.detection()
    if det is not None:
        draw_box(img, det, scale, (0, 0, 255))
    lines = [f"{info['seq']} track {info['track']} frame {info['frame']} step {steps}",
             f"command {ACTION_NAMES[action]}  applied {ACTION_NAMES[ACTIONS.index(env.motion)]}  return {total:.1f}",
             f"in view {'yes' if info['in_view'] else 'NO'}  detected {'yes' if info['visible'] else 'no'}  out of view {env.out_steps} steps"]
    if caption:
        lines.append(caption)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, t, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def render_episode(env, policy, out_path, episode=None, show=False, caption=None):
    # mp4 of one episode, show=True also plays it in a cv2 window (q to stop)
    options = {"episode": episode} if episode is not None else None
    obs, info = env.reset(options=options)
    if hasattr(policy, "reset"):
        policy.reset()
    seq = env.seqs[env.ep["seq"]]
    scale = env.cfg["sim"]["render_width"] / env.W
    size = (env.cfg["sim"]["render_width"], int(round(env.H * scale)))
    out_path = repo_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), env.control_hz, size)
    total, steps, done, term = 0.0, 0, False, False
    in_view = changes = 0
    action = 0
    skipped = False
    while True:
        img = cv2.resize(cv2.imread(str(seq["paths"][info["frame"] - 1])), size)
        draw_view(img, env, info, scale, steps, action, total, caption)
        writer.write(img)
        if show:
            cv2.imshow("sim camera", img)
            if cv2.waitKey(int(1000 / env.control_hz)) & 0xFF == ord("q"):
                skipped = True
                break
        if done:
            if show:
                cv2.waitKey(1000)
            break
        new_action = int(policy(obs))
        changes += new_action != action
        action = new_action
        obs, r, term, trunc, info = env.step(action)
        total += r
        steps += 1
        in_view += info["in_view"]
        done = term or trunc
    writer.release()
    if show:
        cv2.destroyWindow("sim camera")
    stats = {"in_view": in_view / max(steps, 1), "changes": changes / max(steps, 1), "lost": term, "skipped": skipped}
    return total, steps, stats


def run_episode(env, policy, episode=None):
    options = {"episode": episode} if episode is not None else None
    obs, info = env.reset(options=options)
    if hasattr(policy, "reset"):
        policy.reset()
    total, steps, in_view, term = 0.0, 0, 0, False
    while True:
        obs, r, term, trunc, info = env.step(policy(obs))
        total += r
        steps += 1
        in_view += info["in_view"]
        if term or trunc:
            return total, steps, in_view / steps, term, info


def main():
    import argparse
    from gymnasium.utils.env_checker import check_env
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="play the random episodes in a cv2 window")
    args = parser.parse_args()
    cfg = load_config()
    env = SimCameraEnv(cfg, cfg["sim"]["train_seqs"])
    print(f"Train episodes {len(env.episodes)}, delay {env.delay_steps} steps, obs size {env.observation_space.shape[0]}")
    check_env(env, skip_render_check=True)
    print("check_env passed")
    env.action_space.seed(0)
    env.reset(seed=0)
    policy = lambda o: env.action_space.sample()  # noqa: E731
    print(f"pan {env.pan_px:.1f} px/step, tilt {env.tilt_px:.1f} px/step at 30 fps")
    for i in range(3):
        if args.show:
            render_episode(env, policy, repo_path(cfg["paths"]["output_dir"]) / "videos" / f"random_episode_{i + 1}.mp4", show=True)
            print(f"random episode {i + 1}: shown and saved")
            continue
        ret, steps, ratio, term, info = run_episode(env, policy)
        print(f"random episode {i + 1}: {info['seq']} track {info['track']}, {steps} steps, return {ret:.1f}, "
              f"in view {ratio:.0%}, {'lost' if term else 'track ended'}")
    if not args.show:
        out = repo_path(cfg["paths"]["output_dir"]) / "videos" / "random_episode.mp4"
        ret, steps, _ = render_episode(env, policy, out)
        print(f"Saved {out} ({steps} steps, return {ret:.1f})")


if __name__ == "__main__":
    main()
