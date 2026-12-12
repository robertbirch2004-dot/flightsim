"""Fly a small sounding rocket with and without air."""
from flightsim import Rocket, simulate_ascent

rocket = Rocket(dry_mass=10.0, propellant_mass=5.0, thrust=600.0, isp=200.0, cd=0.5, area=0.01)
print(f"burn time: {rocket.burn_time:.1f} s")
for label, drag in (("vacuum", False), ("with air", True)):
    f = simulate_ascent(rocket, drag=drag)
    print(f"{label:>9}: burnout {f.burnout_velocity_ms:6.1f} m/s at {f.burnout_altitude_m / 1000:5.2f} km, "
          f"apogee {f.apogee_m / 1000:6.2f} km at t={f.apogee_time_s:5.1f} s")
