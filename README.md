# flightsim

![tests](https://github.com/robertbirch2004-dot/flightsim/actions/workflows/tests.yml/badge.svg)

Small flight-dynamics building blocks in pure Python (standard library only):
a standard atmosphere, ODE integrators, a vertical rocket-and-drag model, and a PID
altitude controller for a multirotor. Each piece is checked against something
independent of the code: published tables, analytic solutions, or convergence theory.

## What is in it

| Module | What it does | How it is checked |
|---|---|---|
| `atmosphere.isa(h)` | International Standard Atmosphere, 0 to 32 km | published ICAO values; continuity at layer boundaries |
| `integrators` | Euler and RK4 with fixed step and early stop | RK4 error shrinks ~16x per halved step, Euler ~2x; oscillator energy conserved |
| `vertical.simulate_ascent` | Rocket with thrust, mass flow, altitude-dependent gravity and drag | burnout speed vs the rocket equation; vacuum apogee vs energy conservation |
| `vertical.simulate_fall` | Falling body with drag | impact speed vs terminal velocity formula |
| `pid.PID` | PID with output limits, anti-windup, derivative on measurement | windup and setpoint-kick behavior |
| `altitude.hold_altitude` | Multirotor altitude hold with saturation, ground contact and an unannounced payload | steady-state droop vs `delta_m * g / Kp` |

## Examples

`examples/rocket_flight.py`:
```
burn time: 16.3 s
   vacuum: burnout  635.0 m/s at  4.75 km, apogee  25.41 km at t= 81.5 s
 with air: burnout  402.8 m/s at  3.70 km, apogee   7.51 km at t= 41.5 s
```
Air takes the same rocket from about 25 km to about 7.5 km.

`examples/altitude_hold.py`:
```
step to 10 m (thrust saturates on the way up):
  anti-windup on : overshoot   8.5%  settles in  12.0 s
  anti-windup off: overshoot  15.6%  settles in  14.6 s
then +0.3 kg payload at t=30 s, final altitude:
  P+D only        : 9.51 m
  with integral   : 10.00 m
  predicted droop without integral: 0.49 m  (payload * g / Kp)
```
A hovering drone that picks up weight sags by exactly `payload * g / Kp` under P+D
control. The integral term removes it, and anti-windup keeps the climb from overshooting
while the motors are saturated.

## Tests

```
python -m unittest discover -s tests -v
```

35 tests. To check the tests themselves, I broke the code on purpose in nine ways (RK4
reduced to Euler, flipped pressure exponent, flipped derivative sign, anti-windup off,
drag pushing forward, gravity ignoring altitude, thrust limit removed, propellant burning
twice as fast, ground contact removed). The first pass missed two of them (the vehicle's
own thrust limit and the ground contact), so I added tests for those, and all nine are
now caught.

## Limits (read these)

- **One axis only.** Point mass, straight up and down. No attitude, no 6-DOF, no wind.
- **Constant drag coefficient.** The example rocket passes Mach 1, where real drag changes
  a lot, so the 7.5 km apogee is an illustration, not a prediction for any real rocket.
- **Density is 0 above 32 km** (end of the ISA table in this code).
- **Fixed-step integration.** Apogee is found by linear interpolation, accurate for small `dt`.
- This is a teaching model. Do not use it for flight-safety decisions.

## AI assistance

This project was written with help from Claude (Anthropic). The test suite, including the
deliberate-break checks described above, is the evidence that it behaves as described.

## License

MIT
