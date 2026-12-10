"""Predictive optimal start on top of the community analytical controller.

Appended after the contents of policies/deepfine.py (the public controller lineage by
Daniel Wu, jazivxt and penguin069; see that file's header for attribution).

Idea: the community controller recovers from deep setback only when the
one-hour-ahead `comfort_mode_soon` flag turns on, along a fixed one-hour ramp.
Whether one hour is too early (mild climate: energy wasted holding a warm empty
building) or too late (cold climate: occupants arrive to a cold zone) depends on
the building and the weather. Here each zone rolls its *identified* heat-balance
model forward under maximum heating (or cooling) to estimate how many decision
steps n_z it needs to reach the comfort band, and recovery starts only when the
time to the next scheduled occupancy r satisfies r <= kappa * n_z + buffer.
Before that point the zone floats in the deep standby band.

Only information already available to the policy is used: the schedule hours in
the building metadata, the time/day features, the comfort flags, the current
outside temperature (persistence forecast) and the online-identified model.
"""


class PredictiveStartPolicy(DeepFineLeanPolicy):
    name = "predictive_start"
    DEFAULTS = dict(DeepFineLeanPolicy.DEFAULTS,
                    start_safety=1.5,        # kappa: multiply predicted recovery steps
                    start_buffer_steps=3.0,  # extra steps of slack
                    start_horizon_steps=288.0,  # never pre-start more than 24 h ahead
                    start_flow_fraction=0.8,    # fraction of max zone flow assumed available
                    )

    def reset(self):
        super().reset()
        self.holiday_day = None

    # ---- schedule -------------------------------------------------------
    def _day(self, obs):
        s = self.field_index.get("dow_sin_000")
        c = self.field_index.get("dow_cos_000")
        if s is None or c is None:
            return None
        angle = math.atan2(float(obs[s]), float(obs[c])) % (2.0 * math.pi)
        return int(math.floor(7.0 * angle / (2.0 * math.pi))) % 7

    def _steps_to_start(self, obs, now_flag):
        """Decision steps until the next scheduled comfort period (weekdays, start..end)."""
        hour = self._hour(obs)
        day = self._day(obs)
        if day is None:
            return None
        start, end = self.start_hour, self.end_hour
        scheduled_now = day < 5 and start <= hour < end
        if scheduled_now and not now_flag:
            self.holiday_day = (self.step_count // 288, day)
        holiday_today = self.holiday_day is not None and self.holiday_day[1] == day and \
            self.step_count // 288 - self.holiday_day[0] <= 1
        hours = 0.0
        d, h = day, hour
        for _ in range(8):
            if d < 5 and h < start and not (holiday_today and d == day):
                hours += start - h
                return hours * 12.0
            # jump to next midnight
            hours += 24.0 - h
            h = 0.0
            d = (d + 1) % 7
            holiday_today = False
        return None

    # ---- model rollout --------------------------------------------------
    def _recovery_steps(self, temperature, outside, target_low, target_high, max_flow):
        """Steps for each zone to enter [target_low, target_high] at full effort, from the identified model."""
        n = self.n_zones
        horizon = int(self.parameters["start_horizon_steps"])
        gain = self.theta[:, 5] / 1000.0
        G = self.AIR_CAPACITY * max_flow * float(self.parameters["start_flow_fraction"])
        t = temperature.copy()
        need = np.full(n, float(horizon + 1))
        heating = t < target_low
        cooling = t > target_high
        done = ~(heating | cooling)
        need[done] = 0.0
        supply = np.where(heating, self.MAX_DISCHARGE_K, 286.0)
        for k in range(1, horizon + 1):
            if done.all():
                break
            features = self._features(t, outside, False, self.slow_temperature)
            drift = np.clip(np.einsum("ij,ij->i", self.theta[:, :5], features), -5.0, 5.0)
            t_new = (t + drift + gain * G * supply) / (1.0 + gain * G)
            reached = (~done) & ((heating & (t_new >= target_low)) | (cooling & (t_new <= target_high)))
            need[reached] = float(k)
            done |= reached
            t = np.where(done, t, t_new)
        return need

    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        if now:
            return low, high, now
        now_flag = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else False
        r = self._steps_to_start(obs, now_flag)
        if r is None or r > self.parameters["start_horizon_steps"]:
            return low, high, now
        margin = self.parameters["comfort_margin"]
        target_low = self.comfort_band[0] + margin
        target_high = self.comfort_band[1] - margin
        outside_ahu = np.array([
            self._temperature(obs, index, "outside_air_temperature_sensor", 290.0)
            for index in self.outside_obs
        ])
        outside = outside_ahu[self.zone_ahu]
        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            reading = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(reading) & (reading > 0.0), reading, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        need = self._recovery_steps(temperature, outside, target_low, target_high, max_flow)
        start_now = r <= self.parameters["start_safety"] * need + self.parameters["start_buffer_steps"]
        standby_low = np.full(self.n_zones, self.parameters["standby_minimum"])
        standby_high = np.full(self.n_zones, self.parameters["standby_maximum"])
        new_low = np.where(start_now, np.maximum(target_low, standby_low), standby_low)
        new_high = np.where(start_now, np.minimum(target_high, standby_high), standby_high)
        # zones already inside the comfort band and close to start: hold them there
        inside = (temperature >= target_low) & (temperature <= target_high)
        hold = inside & (r <= self.parameters["start_buffer_steps"] + 12.0)
        new_low = np.where(hold, target_low, new_low)
        new_high = np.where(hold, target_high, new_high)
        return new_low, new_high, now
