"""PID controller with output limits, anti-windup and derivative-on-measurement."""
from __future__ import annotations

import math


class PID:
    def __init__(self, kp: float, ki: float, kd: float,
                 out_min: float = -math.inf, out_max: float = math.inf,
                 anti_windup: bool = True):
        if out_min >= out_max:
            raise ValueError("out_min must be below out_max")
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min, self.out_max = out_min, out_max
        self.anti_windup = anti_windup
        self.reset()

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_measurement = None

    def update(self, setpoint: float, measurement: float, dt: float) -> float:
        if not dt > 0:
            raise ValueError("dt must be positive")
        error = setpoint - measurement
        p = self.kp * error
        # Derivative on the measurement avoids a spike when the setpoint jumps.
        d = 0.0
        if self._prev_measurement is not None:
            d = -self.kd * (measurement - self._prev_measurement) / dt
        self._prev_measurement = measurement

        candidate = self._integral + self.ki * error * dt
        unclamped = p + candidate + d
        if self.anti_windup:
            # Conditional integration: stop accumulating while saturated and the
            # error is pushing further into the limit.
            pushing_up = unclamped > self.out_max and error > 0
            pushing_down = unclamped < self.out_min and error < 0
            if not (pushing_up or pushing_down):
                self._integral = candidate
        else:
            self._integral = candidate
        out = p + self._integral + d
        return min(self.out_max, max(self.out_min, out))
