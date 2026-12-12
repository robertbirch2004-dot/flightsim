"""Vertical flight of a single-stage rocket and a falling body, with drag.

A point-mass, one-axis model. Gravity falls off with altitude, air density comes
from the ISA model, and drag is 0.5 * rho * Cd * A * v|v|. It ignores wind, wind
shear, lift, rotation and Mach-dependent drag, and it treats density as 0 above
32 km (the end of the ISA table). It is a teaching model, not a flight-safety tool.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .atmosphere import G0, MAX_ALTITUDE, isa
from .integrators import integrate

R_EARTH = 6_371_000.0


@dataclass(frozen=True)
class Rocket:
    dry_mass: float        # kg, after burnout
    propellant_mass: float  # kg
    thrust: float          # N, constant while burning
    isp: float             # s, specific impulse
    cd: float              # drag coefficient
    area: float            # m^2, reference area

    def __post_init__(self):
        for name in ("dry_mass", "propellant_mass", "thrust", "isp", "cd", "area"):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                raise ValueError(f"{name} must be a positive finite number")

    @property
    def mass_flow(self) -> float:
        return self.thrust / (self.isp * G0)

    @property
    def burn_time(self) -> float:
        return self.propellant_mass / self.mass_flow


@dataclass(frozen=True)
class Flight:
    apogee_m: float | None
    apogee_time_s: float | None
    burnout_altitude_m: float
    burnout_velocity_ms: float
    max_velocity_ms: float
    times: tuple
    altitudes: tuple
    velocities: tuple


def gravity(h: float) -> float:
    return G0 * (R_EARTH / (R_EARTH + h)) ** 2


def air_density(h: float) -> float:
    if h > MAX_ALTITUDE:
        return 0.0
    return isa(max(h, 0.0)).density


def terminal_velocity(mass: float, cd: float, area: float, rho: float) -> float:
    return math.sqrt(2.0 * mass * G0 / (rho * cd * area))


def simulate_ascent(rocket: Rocket, dt: float = 0.01, drag: bool = True,
                    gravity_on: bool = True, t_max: float = 3600.0) -> Flight:
    """Launch straight up from sea level and fly to apogee.

    apogee_m is None if the rocket is still climbing at t_max.
    """
    m0 = rocket.dry_mass + rocket.propellant_mass
    if rocket.thrust <= m0 * gravity(0.0):
        raise ValueError("thrust must exceed launch weight to lift off")
    mdot = rocket.mass_flow

    def accel(h, v, m, thrust):
        g = gravity(h) if gravity_on else 0.0
        a = thrust / m - g
        if drag:
            a -= 0.5 * air_density(h) * rocket.cd * rocket.area * v * abs(v) / m
        return a

    def burning(t, y):
        h, v, m = y
        return [v, accel(h, v, m, rocket.thrust), -mdot]

    def coasting(t, y):
        h, v, m = y
        return [v, accel(h, v, m, 0.0), 0.0]

    t_burn = min(rocket.burn_time, t_max)
    ts, ys = integrate(burning, [0.0, 0.0, m0], 0.0, t_burn, dt)
    times, alts, vels = list(ts), [y[0] for y in ys], [y[1] for y in ys]
    h_bo, v_bo = alts[-1], vels[-1]
    apogee = apogee_t = None

    if t_burn < t_max:
        y = [h_bo, v_bo, rocket.dry_mass]
        t = t_burn
        step_ts, step_ys = integrate(coasting, y, t, t_max, dt,
                                     stop=lambda tt, yy: yy[1] <= 0.0)
        for tt, yy in zip(step_ts[1:], step_ys[1:]):
            times.append(tt)
            alts.append(yy[0])
            vels.append(yy[1])
        if vels[-1] <= 0.0 < vels[-2]:
            s = vels[-2] / (vels[-2] - vels[-1])      # linear interpolation to v = 0
            apogee = alts[-2] + s * (alts[-1] - alts[-2])
            apogee_t = times[-2] + s * (times[-1] - times[-2])
        elif vels[-1] <= 0.0:
            apogee, apogee_t = alts[-1], times[-1]

    return Flight(apogee, apogee_t, h_bo, v_bo, max(vels),
                  tuple(times), tuple(alts), tuple(vels))


def simulate_fall(mass: float, cd: float, area: float, h0: float,
                  dt: float = 0.005, t_max: float = 600.0) -> dict:
    """Drop a body from rest at height h0 (m). Returns impact speed and time."""
    if min(mass, cd, area, h0) <= 0:
        raise ValueError("mass, cd, area and h0 must be positive")

    def f(t, y):
        h, v = y
        drag = 0.5 * air_density(h) * cd * area * v * abs(v) / mass
        return [v, -gravity(h) - drag]

    ts, ys = integrate(f, [h0, 0.0], 0.0, t_max, dt, stop=lambda t, y: y[0] <= 0.0)
    if ys[-1][0] > 0.0:
        raise RuntimeError("body did not reach the ground within t_max")
    (h1, v1), (h2, v2) = ys[-2], ys[-1]
    s = h1 / (h1 - h2)
    return {"impact_speed": -(v1 + s * (v2 - v1)), "time": ts[-2] + s * (ts[-1] - ts[-2])}
