import numpy as np

from src.baselines.controllers import DOWN, MTILT, RX, RY, STOP, UP, VIS, VY, delay_steps

BOX_H, LAST_Y = 4, 9
PEND_PAN, PEND_TILT = 12, 13


class SteadyPolicy:
    # wraps a controller: no move while the target is near the center, and every move lasts a minimum time
    def __init__(self, policy, cfg):
        if not cfg["sim"]["obs_pending_actions"]:
            raise ValueError("SteadyPolicy needs sim.obs_pending_actions")
        self.policy = policy
        c, s, hz = cfg["camera"], cfg["live"], cfg["sim"]["control_hz"]
        self.fill = s["fill_frac"]
        self.start, self.stop, self.hold = s["dead_zone_start"], s["dead_zone_stop"], s["min_hold_steps"]
        # half windows the camera still moves from all commands on the way
        self.pend = np.array([c["pan_speed_view_frac_s"], c["tilt_speed_view_frac_s"]]) * 2 / hz * delay_steps(cfg)
        self.reset()

    def reset(self):
        self.policy.reset()
        self.active = False
        self.action = STOP
        self.age = self.hold

    def __call__(self, obs):
        # cut off at the top and bottom, so the box says nothing about tilt
        full = obs[VIS] > 0.5 and obs[BOX_H] >= self.fill and abs(obs[RY]) <= 1 - self.fill
        if full:
            obs = obs.copy()
            obs[[RY, VY, LAST_Y, MTILT, PEND_TILT]] = 0
        want = self.policy(obs)
        if full and want in (UP, DOWN):
            want = STOP
        if obs[VIS] > 0.5:
            # error left once the commands already sent have taken effect
            e = np.abs(np.array([obs[RX], obs[RY]]) - obs[[PEND_PAN, PEND_TILT]] * self.pend).max()
            self.active = e > (self.stop if self.active else self.start)
            if not self.active:
                want = STOP
        if want != self.action and (self.age >= self.hold or (want == STOP and obs[VIS] > 0.5 and (full or not self.active))):
            self.action, self.age = want, 0
        self.age += 1
        # the kalman controller remembers its own commands, give it the one really sent
        if getattr(self.policy, "sent", None):
            self.policy.sent[-1] = self.action
        return self.action
