"""Altitude hold for a multirotor, one vertical axis.

Model: m * dv/dt = thrust - m*g - c*v. Thrust is limited to [0, max_thrust] and
the ground stops the vehicle. A feed-forward term holds the nominal hover thrust
so the PID only has to supply the correction.
"""
from __future__ import annotations

from dataclasses import dataclass

from .atmosphere import G0
from .integrators import rk4_step
from .pid import PID


@dataclass(frozen=True)
class Multirotor:
    mass: float          # kg (nominal, what the controller believes)
    max_thrust: float    # N
    drag: float = 0.1    # N per (m/s), linear damping

    def __post_init__(self):
        if self.mass <= 0 or self.max_thrust <= self.mass * G0 or self.drag < 0:
            raise ValueError("need mass > 0, max_thrust above hover thrust, drag >= 0")


@dataclass(frozen=True)
class Track:
    times: tuple
    altitudes: tuple
    velocities: tuple
    thrusts: tuple


def hold_altitude(vehicle: Multirotor, pid: PID, setpoint: float, duration: float,
                  dt: float = 0.01, h0: float = 0.0, payload_at: float | None = None,
                  payload_mass: float = 0.0) -> Track:
    """Simulate holding `setpoint` metres. At `payload_at` seconds the true mass
    increases by `payload_mass` kg without the controller being told."""
    if dt <= 0 or duration <= 0:
        raise ValueError("dt and duration must be positive")
    hover = vehicle.mass * G0
    h, v, t = h0, 0.0, 0.0
    ts, hs, vs, us = [t], [h], [v], [hover]
    steps = round(duration / dt)
    for _ in range(steps):
        cmd = hover + pid.update(setpoint, h, dt)
        thrust = min(vehicle.max_thrust, max(0.0, cmd))
        m = vehicle.mass + (payload_mass if payload_at is not None and t >= payload_at else 0.0)

        def f(_t, y, m=m, thrust=thrust):
            return [y[1], (thrust - m * G0 - vehicle.drag * y[1]) / m]

        h, v = rk4_step(f, t, [h, v], dt)
        if h <= 0.0:
            h, v = 0.0, max(v, 0.0)
        t += dt
        ts.append(t); hs.append(h); vs.append(v); us.append(thrust)
    return Track(tuple(ts), tuple(hs), tuple(vs), tuple(us))


def step_metrics(track: Track, setpoint: float, band: float = 0.02) -> dict:
    """Overshoot (% of the step), settling time into +/- band of the setpoint, and
    the mean error over the last 5% of the run."""
    hs, ts = track.altitudes, track.times
    start = hs[0]
    span = setpoint - start
    peak = max(hs) if span > 0 else min(hs)
    overshoot = max(0.0, (peak - setpoint) / span * 100.0) if span else 0.0
    settle = None
    for t, h in zip(reversed(ts), reversed(hs)):
        if abs(h - setpoint) > band * abs(span):
            break
        settle = t
    tail = hs[int(len(hs) * 0.95):]
    return {"overshoot_pct": overshoot, "settling_time_s": settle,
            "steady_error_m": setpoint - sum(tail) / len(tail)}
