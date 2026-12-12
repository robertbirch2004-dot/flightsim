"""Climb 10 m, then a 0.3 kg payload the controller doesn't know about is added."""
from flightsim import G0, PID, Multirotor, hold_altitude, step_metrics

drone = Multirotor(mass=1.5, max_thrust=30.0, drag=0.1)
hover = drone.mass * G0
limits = dict(out_min=-hover, out_max=drone.max_thrust - hover)


def final_altitude(track):
    tail = track.altitudes[int(len(track.altitudes) * 0.95):]
    return sum(tail) / len(tail)


print("step to 10 m (thrust saturates on the way up):")
for label, aw in (("anti-windup on ", True), ("anti-windup off", False)):
    m = step_metrics(hold_altitude(drone, PID(6.0, 1.0, 5.9, anti_windup=aw, **limits), 10.0, 40.0), 10.0)
    print(f"  {label}: overshoot {m['overshoot_pct']:5.1f}%  settles in {m['settling_time_s']:5.1f} s")

print("then +0.3 kg payload at t=30 s, final altitude:")
for label, ki in (("P+D only        ", 0.0), ("with integral   ", 1.0)):
    tr = hold_altitude(drone, PID(6.0, ki, 5.9, **limits), 10.0, 80.0, payload_at=30.0, payload_mass=0.3)
    print(f"  {label}: {final_altitude(tr):.2f} m")
print(f"  predicted droop without integral: {0.3 * G0 / 6.0:.2f} m  (payload * g / Kp)")
