"""Fixed-step ODE integrators. State and derivative are plain lists of floats."""
from __future__ import annotations

import math


def euler_step(f, t, y, h):
    k = f(t, y)
    return [yi + h * ki for yi, ki in zip(y, k)]


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, [yi + h / 2 * ki for yi, ki in zip(y, k1)])
    k3 = f(t + h / 2, [yi + h / 2 * ki for yi, ki in zip(y, k2)])
    k4 = f(t + h, [yi + h * ki for yi, ki in zip(y, k3)])
    return [yi + h / 6 * (a + 2 * b + 2 * c + d)
            for yi, a, b, c, d in zip(y, k1, k2, k3, k4)]


def integrate(f, y0, t0, t1, h, step=rk4_step, stop=None):
    """Integrate dy/dt = f(t, y) from t0 to t1 with step h (last step shortened).

    `stop(t, y)` ends integration early; the step that triggered it is kept.
    Returns (times, states).
    """
    if h <= 0 or t1 < t0:
        raise ValueError("need h > 0 and t1 >= t0")
    n = math.ceil((t1 - t0) / h - 1e-9)
    ts, ys = [t0], [list(y0)]
    y = list(y0)
    t = t0
    for k in range(1, n + 1):
        t_next = t1 if k == n else t0 + k * h
        y = step(f, t, y, t_next - t)
        t = t_next
        ts.append(t)
        ys.append(y)
        if stop is not None and stop(t, y):
            break
    return ts, ys
