"""International Standard Atmosphere (ISA), 0 to 32 km geopotential altitude.

Layers: troposphere (to 11 km), isothermal (11-20 km), lower stratosphere (20-32 km).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

G0 = 9.80665          # m/s^2, standard gravity
R_AIR = 287.05287     # J/(kg K), specific gas constant for dry air
GAMMA = 1.4
MAX_ALTITUDE = 32000.0

# (base altitude m, base temperature K, lapse rate K/m)
_LAYERS = ((0.0, 288.15, -0.0065), (11000.0, 216.65, 0.0), (20000.0, 216.65, 0.001))


@dataclass(frozen=True)
class Atmosphere:
    temperature: float   # K
    pressure: float      # Pa
    density: float       # kg/m^3
    speed_of_sound: float  # m/s


def _pressure_in_layer(p_base: float, t_base: float, lapse: float, dh: float) -> float:
    if lapse == 0.0:
        return p_base * math.exp(-G0 * dh / (R_AIR * t_base))
    t = t_base + lapse * dh
    return p_base * (t / t_base) ** (-G0 / (lapse * R_AIR))


_BASE_PRESSURE = [101325.0]
for _i in range(1, len(_LAYERS)):
    _hb, _tb, _lapse = _LAYERS[_i - 1]
    _BASE_PRESSURE.append(
        _pressure_in_layer(_BASE_PRESSURE[-1], _tb, _lapse, _LAYERS[_i][0] - _hb))


def isa(altitude: float) -> Atmosphere:
    """Atmosphere at `altitude` metres. Raises ValueError outside 0..32000 m."""
    if not 0.0 <= altitude <= MAX_ALTITUDE:  # also rejects NaN
        raise ValueError(f"altitude must be within 0..{MAX_ALTITUDE:.0f} m, got {altitude}")
    idx = 0
    for i, (hb, _, _) in enumerate(_LAYERS):
        if altitude >= hb:
            idx = i
    hb, tb, lapse = _LAYERS[idx]
    dh = altitude - hb
    temperature = tb + lapse * dh
    pressure = _pressure_in_layer(_BASE_PRESSURE[idx], tb, lapse, dh)
    return Atmosphere(
        temperature=temperature,
        pressure=pressure,
        density=pressure / (R_AIR * temperature),
        speed_of_sound=math.sqrt(GAMMA * R_AIR * temperature),
    )
