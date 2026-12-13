import argparse
from collections import deque

import cv2
import numpy as np

from src.config import load_config, repo_path
from src.env.sim_camera_env import SimCameraEnv, render_episode

# state indices from the env
VIS, RX, RY, VX, VY, MPAN, MTILT = 0, 1, 2, 5, 6, 10, 11
STOP, LEFT, RIGHT, UP, DOWN = 0, 1, 2, 3, 4
# action index to (pan, tilt), same order as the env
MOTION = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


def to_action(ex, ey, dead_zone):
    # move along the axis with the larger error, one axis at a time
    if max(abs(ex), abs(ey)) < dead_zone:
        return STOP
    if abs(ex) >= abs(ey):
        return RIGHT if ex > 0 else LEFT
    return DOWN if ey > 0 else UP


def delay_steps(cfg):
    s = cfg["sim"]
    return int(round(cfg["camera"]["delay_ms"] / 1000 * s["control_hz"])) if s["use_delay"] else 0


class CenterController:
    name = "center"

    def __init__(self, cfg):
        self.dead = cfg["baselines"]["dead_zone"]

    def reset(self):
        pass

    def __call__(self, obs):
        if obs[VIS] < 0.5:
            return STOP
        return to_action(obs[RX], obs[RY], self.dead)


class KalmanController:
    name = "kalman"

    def __init__(self, cfg):
        b = cfg["baselines"]
        c = cfg["camera"]
        hz = cfg["sim"]["control_hz"]
        self.dead = b["dead_zone"]
        self.delay = delay_steps(cfg)
        # camera speed in half windows per step
        self.speed = np.array([c["pan_speed_view_frac_s"] * 2 / hz, c["tilt_speed_view_frac_s"] * 2 / hz])
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        self.Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        self.Q = np.diag([b["kalman_q_pos"]] * 2 + [b["kalman_q_vel"]] * 2)
        self.R = np.eye(2) * b["kalman_r"]
        self.reset()

    def reset(self):
        self.x = None
        self.P = np.eye(4)
        self.cam = np.zeros(2)
        # own commands not applied yet, the env queue starts full of stops
        self.sent = deque([STOP] * self.delay)

    def __call__(self, obs):
        # camera position from the motion applied this step, target tracked in the same fixed frame
        self.cam += np.array([obs[MPAN], obs[MTILT]]) * self.speed
        if self.x is not None:
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q
        if obs[VIS] > 0.5:
            z = np.array([obs[RX], obs[RY]]) + self.cam
            if self.x is None:
                self.x = np.array([z[0], z[1], 0.0, 0.0])
            else:
                S = self.Hm @ self.P @ self.Hm.T + self.R
                K = self.P @ self.Hm.T @ np.linalg.inv(S)
                self.x = self.x + K @ (z - self.Hm @ self.x)
                self.P = (np.eye(4) - K @ self.Hm) @ self.P
        if self.x is None:
            action = STOP
        else:
            # where the target will be when this command takes effect, and where the camera will be by then
            target = self.x[:2] + self.x[2:] * (self.delay + 1)
            cam_future = self.cam + sum(np.array(MOTION[a]) for a in self.sent) * self.speed if self.sent else self.cam
            e = target - cam_future
            action = to_action(e[0], e[1], self.dead)
        if self.delay:
            self.sent.append(action)
            self.sent.popleft()
        return action


class PIDController:
    name = "pid"

    def __init__(self, cfg):
        b = cfg["baselines"]
        self.kp, self.ki, self.kd = b["pid_kp"], b["pid_ki"], b["pid_kd"]
        self.thr = b["pid_threshold"]
        self.reset()

    def reset(self):
        self.integral = np.zeros(2)
        self.prev = None

    def __call__(self, obs):
        if obs[VIS] < 0.5:
            self.prev = None
            return STOP
        e = np.array([obs[RX], obs[RY]])
        self.integral += e
        d = e - self.prev if self.prev is not None else np.zeros(2)
        self.prev = e
        u = self.kp * e + self.ki * self.integral + self.kd * d
        return to_action(u[0], u[1], self.thr)


CONTROLLERS = {"center": CenterController, "kalman": KalmanController, "pid": PIDController}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="play each episode in a cv2 window")
    parser.add_argument("--episode", type=int, default=None, help="test episode index, default from config")
    parser.add_argument("--controllers", nargs="+", default=list(CONTROLLERS), help="center kalman pid ppo")
    args = parser.parse_args()
    cfg = load_config()
    env = SimCameraEnv(cfg, cfg["sim"]["test_seqs"])
    ep = args.episode if args.episode is not None else cfg["baselines"]["episode"]
    e = env.episodes[ep]
    print(f"Test episode {ep}: {env.seqs[e['seq']]['info']['name']} track {e['track']}, delay {env.delay_steps} steps")
    out_dir = repo_path(cfg["paths"]["output_dir"]) / "videos"
    from src.eval.evaluate import make_controller
    for name in args.controllers:
        ctrl = make_controller(name, cfg)
        out = out_dir / f"{name}_test.mp4"
        ret, steps, stats = render_episode(env, ctrl, out, episode=ep, show=args.show)
        print(f"{name:7s} {steps:4d} steps, return {ret:7.1f}, in view {stats['in_view']:.0%}, "
              f"action changes {stats['changes']:.0%}, {'skipped' if stats['skipped'] else 'lost' if stats['lost'] else 'track ended'}, saved {out.name}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
