import numpy as np

from src.baselines.controllers import DOWN, LEFT, MPAN, MTILT, RIGHT, RX, RY, STOP, UP, VIS, VX, VY, delay_steps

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
        self.aim, self.edge, self.cut_step = s["aim_y"], s["top_edge"] * 2, s["head_cut_tilt"]
        self.start, self.stop, self.hold = s["dead_zone_start"], s["dead_zone_stop"], s["min_hold_steps"]
        # half windows the camera still moves from all commands on the way
        self.pend = np.array([c["pan_speed_view_frac_s"], c["tilt_speed_view_frac_s"]]) * 2 / hz * delay_steps(cfg)
        self.catch_up = s["catch_up"]
        # catch-up looks ahead by the camera delay, using the smoothed walking speed
        self.pan_rate = c["pan_speed_view_frac_s"] * 2
        self.lead, self.smooth = c["delay_ms"] / 1000 * s["catch_up_lead"], s["vel_smooth"]
        # set from outside by TiltLimit, which watches the picture
        self.at_top = False
        self.reset()

    def reset(self):
        self.policy.reset()
        self.active = False
        self.action = STOP
        self.age = self.hold
        self.vx = 0.0

    def __call__(self, obs):
        vis = obs[VIS] > 0.5
        obs = obs.copy()
        # box top in half windows, at the top edge means the head is cut off
        top = obs[RY] - obs[BOX_H]
        head_cut = vis and top <= -1 + self.edge
        # cut off at the top and bottom, so the box says nothing about tilt
        full = vis and not head_cut and obs[BOX_H] >= self.fill and abs(obs[RY]) <= 1 - self.fill
        # at the top limit a cut head says nothing useful about tilt either
        no_tilt = full or (head_cut and self.at_top)
        if no_tilt:
            obs[[RY, VY, LAST_Y, MTILT, PEND_TILT]] = 0
        elif head_cut:
            # ask for a fixed tilt up, repeated until the head is in view
            obs[RY] = -self.cut_step
        elif vis:
            # aim above the box center, leaves room for the head
            obs[RY] = top + self.aim * 2 * obs[BOX_H]
        wanted = want = self.policy(obs)
        if no_tilt and want in (UP, DOWN):
            want = STOP
        if vis:
            # error left once the commands already sent have taken effect
            err = np.array([obs[RX], obs[RY]]) - obs[[PEND_PAN, PEND_TILT]] * self.pend
            e = np.abs(err)
            # walking speed in half windows per second, the camera's own pan is added back
            self.vx += self.smooth * (obs[VX] + obs[MPAN] * self.pan_rate - self.vx)
            ahead = err[0] + self.vx * self.lead
            self.active = e.max() > (self.stop if self.active else self.start)
            # no move on an axis that is already close enough
            if not self.active or (want in (LEFT, RIGHT) and e[0] < self.stop) or (want in (UP, DOWN) and e[1] < self.stop):
                want = STOP
            # the policy never saw a cut head in training, so tilt up when it does nothing
            if head_cut and not self.at_top and want == STOP and e[1] > self.stop:
                want = UP
            # tilting up further does nothing, and it would hold up panning
            if want == UP and self.at_top:
                want = STOP
            # pan instead of a blocked tilt, and keep panning when the person will be far to the side
            blocked = wanted in (UP, DOWN) and want == STOP
            # only when the person is already off the middle on the side they walk to, so speed noise cannot start a swing
            catch = abs(ahead) > self.catch_up and obs[RX] * ahead > 0 and abs(obs[RX]) > self.start
            if want == STOP and (catch or (blocked and e[0] > self.stop)):
                want = RIGHT if (ahead if catch else err[0]) > 0 else LEFT
        elif want == UP and self.at_top:
            want = STOP
        if want != self.action and (self.age >= self.hold or (want == STOP and obs[VIS] > 0.5 and (full or not self.active))):
            self.action, self.age = want, 0
        self.age += 1
        # the kalman controller remembers its own commands, give it the one really sent
        if getattr(self.policy, "sent", None):
            self.policy.sent[-1] = self.action
        return self.action
