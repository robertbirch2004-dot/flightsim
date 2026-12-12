import math
import unittest

from flightsim import (G0, PID, R_EARTH, Multirotor, Rocket, euler_step, hold_altitude,
                       integrate, isa, rk4_step, simulate_ascent, simulate_fall,
                       step_metrics, terminal_velocity)


class AtmosphereTests(unittest.TestCase):
    def test_matches_published_isa_values(self):
        # ICAO standard atmosphere, geopotential altitude
        ref = [(0, 288.15, 101325.0, 1.2250), (11000, 216.65, 22632.06, 0.36391),
               (20000, 216.65, 5474.89, 0.08803), (32000, 228.65, 868.02, 0.013225)]
        for h, t, p, rho in ref:
            a = isa(h)
            self.assertAlmostEqual(a.temperature, t, places=2, msg=h)
            self.assertAlmostEqual(a.pressure / p, 1.0, delta=2e-4, msg=h)
            self.assertAlmostEqual(a.density / rho, 1.0, delta=2e-4, msg=h)

    def test_speed_of_sound_at_sea_level(self):
        self.assertAlmostEqual(isa(0).speed_of_sound, 340.29, delta=0.01)

    def test_continuous_across_layer_boundaries(self):
        for boundary in (11000.0, 20000.0):
            lo, hi = isa(boundary - 1e-6), isa(boundary + 1e-6)
            self.assertAlmostEqual(lo.pressure / hi.pressure, 1.0, delta=1e-9)
            self.assertAlmostEqual(lo.temperature, hi.temperature, places=6)

    def test_density_and_pressure_fall_with_height(self):
        prev = isa(0)
        for h in range(500, 32001, 500):
            cur = isa(h)
            self.assertLess(cur.pressure, prev.pressure)
            self.assertLess(cur.density, prev.density)
            prev = cur

    def test_rejects_out_of_range(self):
        for bad in (-1.0, 32000.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                isa(bad)


class IntegratorTests(unittest.TestCase):
    @staticmethod
    def _error(step, h):
        _, ys = integrate(lambda t, y: [-y[0]], [1.0], 0.0, 1.0, h, step=step)
        return abs(ys[-1][0] - math.exp(-1.0))

    def test_rk4_is_fourth_order(self):
        ratio = self._error(rk4_step, 0.1) / self._error(rk4_step, 0.05)
        self.assertGreater(ratio, 14.0)
        self.assertLess(ratio, 18.0)

    def test_euler_is_first_order(self):
        ratio = self._error(euler_step, 0.01) / self._error(euler_step, 0.005)
        self.assertGreater(ratio, 1.8)
        self.assertLess(ratio, 2.2)

    def test_oscillator_energy_is_conserved(self):
        f = lambda t, y: [y[1], -y[0]]
        _, ys = integrate(f, [1.0, 0.0], 0.0, 20 * math.pi, 0.01)
        energy = [0.5 * (y[0] ** 2 + y[1] ** 2) for y in ys]
        self.assertLess(max(abs(e - 0.5) for e in energy), 1e-8)

    def test_last_step_lands_exactly_on_t1(self):
        ts, _ = integrate(lambda t, y: [1.0], [0.0], 0.0, 1.0, 0.3)
        self.assertEqual(ts[-1], 1.0)
        self.assertEqual(len(ts), 5)

    def test_stop_condition_and_validation(self):
        ts, ys = integrate(lambda t, y: [1.0], [0.0], 0.0, 10.0, 0.1, stop=lambda t, y: y[0] >= 1.0)
        self.assertLess(ts[-1], 1.2)
        with self.assertRaises(ValueError):
            integrate(lambda t, y: [0.0], [0.0], 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            integrate(lambda t, y: [0.0], [0.0], 1.0, 0.0, 0.1)


class RocketTests(unittest.TestCase):
    def setUp(self):
        self.rocket = Rocket(dry_mass=10.0, propellant_mass=5.0, thrust=600.0,
                             isp=200.0, cd=0.5, area=0.01)

    def test_burn_time_and_mass_flow(self):
        r = self.rocket
        self.assertAlmostEqual(r.mass_flow * r.burn_time, r.propellant_mass, places=9)

    def test_matches_tsiolkovsky_without_gravity_or_drag(self):
        r = self.rocket
        f = simulate_ascent(r, drag=False, gravity_on=False, t_max=r.burn_time + 1.0)
        ideal = r.isp * G0 * math.log((r.dry_mass + r.propellant_mass) / r.dry_mass)
        self.assertAlmostEqual(f.burnout_velocity_ms / ideal, 1.0, delta=1e-4)

    def test_vacuum_apogee_matches_energy_conservation(self):
        f = simulate_ascent(self.rocket, drag=False)
        rb = R_EARTH + f.burnout_altitude_m
        gm = G0 * R_EARTH ** 2
        ra = 1.0 / (1.0 / rb - f.burnout_velocity_ms ** 2 / (2.0 * gm))
        self.assertAlmostEqual(f.apogee_m / (ra - R_EARTH), 1.0, delta=1e-4)

    def test_drag_lowers_apogee(self):
        vac = simulate_ascent(self.rocket, drag=False)
        air = simulate_ascent(self.rocket, drag=True)
        self.assertLess(air.apogee_m, vac.apogee_m * 0.98)
        self.assertGreater(air.apogee_m, 1000.0)

    def test_flight_shape_is_sane(self):
        f = simulate_ascent(self.rocket)
        self.assertEqual(f.altitudes[0], 0.0)
        self.assertGreaterEqual(f.apogee_m, max(f.altitudes) - 1.0)
        self.assertGreater(f.apogee_time_s, self.rocket.burn_time)
        self.assertLess(f.burnout_altitude_m, f.apogee_m)

    def test_cannot_lift_off_if_thrust_too_low(self):
        weak = Rocket(10.0, 5.0, 100.0, 200.0, 0.5, 0.01)
        with self.assertRaises(ValueError):
            simulate_ascent(weak)

    def test_rejects_bad_parameters(self):
        for kwargs in ({"dry_mass": 0}, {"thrust": -1}, {"cd": float("nan")}, {"isp": float("inf")}):
            base = dict(dry_mass=10.0, propellant_mass=5.0, thrust=600.0, isp=200.0, cd=0.5, area=0.01)
            base.update(kwargs)
            with self.assertRaises(ValueError):
                Rocket(**base)


class FallTests(unittest.TestCase):
    def test_reaches_terminal_velocity(self):
        res = simulate_fall(mass=1.0, cd=1.0, area=1.0, h0=100.0)
        vt = terminal_velocity(1.0, 1.0, 1.0, isa(0).density)
        self.assertAlmostEqual(res["impact_speed"] / vt, 1.0, delta=0.01)

    def test_light_draggy_body_falls_slower_than_vacuum(self):
        res = simulate_fall(mass=1.0, cd=1.0, area=1.0, h0=100.0)
        vacuum_speed = math.sqrt(2 * G0 * 100.0)
        self.assertLess(res["impact_speed"], vacuum_speed / 3)

    def test_dense_compact_body_is_close_to_vacuum_fall(self):
        res = simulate_fall(mass=100.0, cd=0.3, area=0.001, h0=20.0)
        self.assertAlmostEqual(res["impact_speed"] / math.sqrt(2 * G0 * 20.0), 1.0, delta=0.01)

    def test_validation(self):
        with self.assertRaises(ValueError):
            simulate_fall(1.0, 1.0, 1.0, 0.0)


class PIDTests(unittest.TestCase):
    def test_proportional_only(self):
        self.assertAlmostEqual(PID(2.0, 0.0, 0.0).update(5.0, 3.0, 0.1), 4.0)

    def test_derivative_acts_on_measurement_not_setpoint(self):
        pid = PID(0.0, 0.0, 1.0)
        pid.update(0.0, 0.0, 0.1)
        self.assertEqual(pid.update(100.0, 0.0, 0.1), 0.0)   # setpoint jump, no kick
        self.assertAlmostEqual(pid.update(100.0, 1.0, 0.1), -10.0)  # measurement moved

    def test_output_is_clamped(self):
        pid = PID(100.0, 0.0, 0.0, out_min=-1.0, out_max=2.0)
        self.assertEqual(pid.update(10.0, 0.0, 0.1), 2.0)
        self.assertEqual(pid.update(-10.0, 0.0, 0.1), -1.0)

    def test_anti_windup_prevents_integral_buildup(self):
        def run(anti_windup):
            pid = PID(1.0, 1.0, 0.0, out_max=1.0, anti_windup=anti_windup)
            for _ in range(100):
                pid.update(10.0, 0.0, 0.1)      # saturated for 10 s
            return pid.update(0.0, 1.0, 0.1)    # error flips to -1
        self.assertLess(run(True), 0.0)    # reacts immediately
        self.assertGreater(run(False), 0.0)  # still driving the wrong way

    def test_reset_and_validation(self):
        pid = PID(1.0, 1.0, 0.0)
        pid.update(1.0, 0.0, 0.1)
        pid.reset()
        self.assertAlmostEqual(pid.update(0.0, 0.0, 0.1), 0.0)
        with self.assertRaises(ValueError):
            pid.update(1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            PID(1, 1, 1, out_min=1.0, out_max=1.0)


class AltitudeHoldTests(unittest.TestCase):
    def setUp(self):
        self.v = Multirotor(mass=1.5, max_thrust=30.0, drag=0.1)
        self.hover = self.v.mass * G0

    def pid(self, ki=1.0, anti_windup=True):
        return PID(6.0, ki, 5.9, out_min=-self.hover,
                   out_max=self.v.max_thrust - self.hover, anti_windup=anti_windup)

    def test_step_response_settles(self):
        tr = hold_altitude(self.v, self.pid(), 10.0, 40.0)
        m = step_metrics(tr, 10.0)
        self.assertLess(abs(m["steady_error_m"]), 0.01)
        self.assertLess(m["overshoot_pct"], 12.0)
        self.assertIsNotNone(m["settling_time_s"])

    def test_anti_windup_reduces_overshoot(self):
        good = step_metrics(hold_altitude(self.v, self.pid(anti_windup=True), 10.0, 40.0), 10.0)
        bad = step_metrics(hold_altitude(self.v, self.pid(anti_windup=False), 10.0, 40.0), 10.0)
        self.assertLess(good["overshoot_pct"], bad["overshoot_pct"] - 3.0)

    def test_payload_causes_predicted_droop_without_integral(self):
        # P-only droop should equal delta_m * g / Kp
        tr = hold_altitude(self.v, self.pid(ki=0.0), 10.0, 80.0, payload_at=30.0, payload_mass=0.3)
        tail = tr.altitudes[int(len(tr.altitudes) * 0.95):]
        droop = 10.0 - sum(tail) / len(tail)
        self.assertAlmostEqual(droop / (0.3 * G0 / 6.0), 1.0, delta=0.03)

    def test_integral_term_removes_the_droop(self):
        tr = hold_altitude(self.v, self.pid(ki=1.0), 10.0, 80.0, payload_at=30.0, payload_mass=0.3)
        tail = tr.altitudes[int(len(tr.altitudes) * 0.95):]
        self.assertAlmostEqual(sum(tail) / len(tail), 10.0, delta=0.02)

    def test_physical_limits_are_respected(self):
        tr = hold_altitude(self.v, self.pid(), 10.0, 40.0)
        self.assertGreaterEqual(min(tr.altitudes), 0.0)
        self.assertTrue(all(0.0 <= u <= self.v.max_thrust for u in tr.thrusts))
        self.assertEqual(max(tr.thrusts), self.v.max_thrust)  # it did saturate on the way up

    def test_vehicle_limits_thrust_even_if_controller_does_not(self):
        unlimited = PID(6.0, 1.0, 5.9)   # no output limits: asks for far more than 30 N
        tr = hold_altitude(self.v, unlimited, 10.0, 10.0)
        self.assertLessEqual(max(tr.thrusts), self.v.max_thrust)
        self.assertGreaterEqual(min(tr.thrusts), 0.0)
        self.assertEqual(max(tr.thrusts), self.v.max_thrust)  # it did ask for too much

    def test_ground_stops_a_falling_vehicle(self):
        # Starts 2 m up, told to go to the ground: thrust cuts to zero and it free-falls in.
        pid = PID(30.0, 0.0, 0.0, out_min=-self.hover, out_max=self.v.max_thrust - self.hover)
        tr = hold_altitude(self.v, pid, 0.0, 6.0, h0=2.0)
        self.assertGreaterEqual(min(tr.altitudes), 0.0)
        self.assertTrue(all(v >= -1e-9 or h > 0.0 for h, v in zip(tr.altitudes, tr.velocities)))
        self.assertLess(tr.altitudes[-1], 0.5)

    def test_stays_on_ground_when_commanded_zero(self):
        tr = hold_altitude(self.v, self.pid(), 0.0, 5.0)
        self.assertLess(max(tr.altitudes), 1e-6)

    def test_vehicle_validation(self):
        with self.assertRaises(ValueError):
            Multirotor(mass=1.5, max_thrust=10.0)  # cannot hover
        with self.assertRaises(ValueError):
            hold_altitude(self.v, self.pid(), 10.0, 0.0)


if __name__ == "__main__":
    unittest.main()
