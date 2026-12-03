"""Checks for the load and deflection code.

Run from the repo root:  uv run python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import deflection as dfl
import main
import stiffness
import geometry as geo
import vn_diagram as vn
import wingbox_common as wbx


def load_cases():
    """Yield (case id, (V, weight, thrust, n, altitude)) for every loading case."""
    cases = main.pd.read_csv(main.CASE_FILE, sep="\t", dtype={"Speed": str})
    for c in cases.itertuples(index=False):
        h = float(c.Altitude_m)
        yield c.Case_ID, (main.loading_speed(c.Speed, c.Weight, h), c.Weight,
                          float(c.Thrust_kN) * 1000, float(c.Load_Factor_n), h)


class LoadCases(unittest.TestCase):
    def test_loads_vanish_at_tip(self):
        tip = np.array([wbx.y_data[-1]])
        for case_id, args in load_cases():
            with self.subTest(case=case_id):
                for diagram in (wbx.shear_diagram, wbx.moment_diagram, wbx.torque_diagram):
                    self.assertAlmostEqual(float(diagram(*args, tip)[0]), 0.0, places=6)

    def test_moment_is_integral_of_shear(self):
        # includes the engine step: M(root) = -integral of V over the half span
        y = np.linspace(0, wbx.y_data[-1], 100001)
        for case_id, args in load_cases():
            with self.subTest(case=case_id):
                shear, moment = wbx.shear_moment(*args, y)
                expected = -np.trapezoid(shear, y)
                self.assertAlmostEqual(moment[0], expected, delta=1e-4 * abs(expected) + 5)

    def test_lift_matches_required(self):
        # integrate the half wing from the centreline on a separate grid, not with the solver's integral
        y = np.linspace(0, wbx.y_data[-1], 100001)
        for case_id, (V, weight, _, n, h) in load_cases():
            if V == 0:
                continue
            with self.subTest(case=case_id):
                ang = wbx.find_ang(V, weight, n, h)
                lift = 2 * np.trapezoid(np.interp(y, wbx.y_data, wbx.aero_dist(ang, h, V)), y)
                required = n * vn.weights[weight] * geo.g
                self.assertAlmostEqual(lift, required, delta=1e-6 * abs(required))


class HandCalculations(unittest.TestCase):
    def test_uniform_load_and_engine(self):
        w, n = 1000.0, 2.0
        args = (100.0, "ZFW", 0.0, n, 0.0)
        y = np.array([0.0, 2.0, geo.en_y + 0.01, 8.0])
        L = wbx.y_data[-1]
        with mock.patch.object(wbx, "find_ang", return_value=0), \
             mock.patch.object(wbx, "aero_dist", return_value=np.full_like(wbx.y_data, w)), \
             mock.patch.object(wbx, "inert_dist", return_value=np.zeros_like(wbx.y_data)):
            shear, moment = wbx.shear_moment(*args, y)

        P = geo.en_mass * geo.g * n
        inboard = y <= geo.en_y
        np.testing.assert_allclose(shear, w * (L - y) - P * inboard, rtol=1e-9)
        # the distributed moment is linear between data stations, so allow its interpolation error
        expected = -w * (L - y) ** 2 / 2 + P * (geo.en_y - y) * inboard
        np.testing.assert_allclose(moment, expected, rtol=5e-3, atol=100)

    def test_cantilever_uniform_load(self):
        # constant EI and GJ: tip deflection w L^4 / (8 E I), tip twist T L / (G J)
        L, w, T, I, J = 10.0, 5000.0, 2000.0, 1e-4, 2e-4
        y = np.linspace(0, L, 5001)
        moment = -w * (L - y) ** 2 / 2  # negative for upward load
        v, theta = dfl.deflection(y, moment, np.full_like(y, T), I, J)
        self.assertAlmostEqual(v[-1] / (w * L ** 4 / (8 * geo.al_E * I)), 1, places=6)
        self.assertAlmostEqual(theta[-1] / (T * L / (geo.al_G * J)), 1, places=9)

    def test_upward_load_bends_wing_up(self):
        y = np.linspace(0, geo.b / 2, 200)
        args = (150.0, "ZFW", 0.0, 1.0, 0.0)
        with mock.patch.object(wbx, "find_ang", return_value=5), \
             mock.patch.object(wbx, "inert_dist", return_value=np.zeros_like(wbx.y_data)), \
             mock.patch.object(geo, "en_mass", 0.0):
            moment = wbx.moment_diagram(*args, y)
        v, _ = dfl.deflection(y, moment, np.zeros_like(y), 1e-4, 1e-4)
        self.assertGreater(v[-1], 0)

    def test_altitude_changes_loads_only_through_mach_at_same_eas(self):
        # same EAS means same dynamic pressure, so only the Prandtl-Glauert factor differs
        V, high = 120.0, 10668.0
        factors = []
        for h in (0.0, high):
            _, _, rho, a = vn.isa(h)
            M = V * np.sqrt(vn.rho0 / rho) / a
            factors.append(1 / np.sqrt(1 - M**2))
        ratio = factors[1] / factors[0]
        self.assertGreater(ratio, 1.05)

        np.testing.assert_allclose(wbx.moment_dist(5, high, V), ratio * wbx.moment_dist(5, 0.0, V))
        # at zero angle the normal force is lift only (drag, which scales differently, drops out)
        np.testing.assert_allclose(wbx.aero_dist(0, high, V), ratio * wbx.aero_dist(0, 0.0, V))


class Coefficients(unittest.TestCase):
    def test_xflr_angles_are_reproduced(self):
        for ang in (-4.0, 0.0, 0.5, 10.0, 15.0):
            column = wbx.cl_data[:, wbx.ang_ind(ang)]
            np.testing.assert_allclose(wbx.coeff_dist(wbx.cl_data, ang), column)

    def test_no_jump_at_ends_of_xflr_range(self):
        for end, outward in ((-4.0, -1e-6), (15.0, 1e-6)):
            for dist in (lambda a: wbx.coeff_dist(wbx.cl_data, a),
                         lambda a: wbx.coeff_dist(wbx.cm_data, a)):
                np.testing.assert_allclose(dist(end + outward), dist(end), atol=1e-4)
            # drag changes method here, so allow its (small) mismatch
            np.testing.assert_allclose(wbx.drag_coeff_dist(end + outward),
                                       wbx.drag_coeff_dist(end), atol=1e-3)

    def test_extrapolated_drag_is_not_negative(self):
        for ang in (-30.0, -15.0, -5.0, 20.0):
            self.assertGreaterEqual(wbx.drag_coeff_dist(ang).min(), 0)


class Airfoil(unittest.TestCase):
    def test_thickness_matches_geometry(self):
        x = np.linspace(0, 1, 2001)
        thickness = (np.interp(x, stiffness.x_up, stiffness.z_up)
                     - np.interp(x, stiffness.x_lo, stiffness.z_lo))
        self.assertAlmostEqual(thickness.max(), geo.tc_af, delta=5e-4)
        self.assertGreaterEqual(thickness.min(), 0)


class TorqueSigns(unittest.TestCase):
    """Positive torque is nose-up."""

    def root_and_outboard(self, thrust=0.0, n=0.0, cm_moment=0.0, normal_force=0.0):
        y = np.array([0.0, geo.en_y + 0.01])
        with mock.patch.object(wbx, "find_ang", return_value=0), \
             mock.patch.object(wbx, "aero_dist", return_value=np.full_like(wbx.y_data, normal_force)), \
             mock.patch.object(wbx, "moment_dist", return_value=np.full_like(wbx.y_data, cm_moment)):
            return wbx.torque_diagram(100.0, "ZFW", thrust, n, 0.0, y), y

    def test_engine_is_below_and_ahead(self):
        self.assertLess(geo.en_z_T, 0)
        self.assertLess(geo.en_x_cg, 0)
        arm_x, arm_z = wbx.engine_arms()
        self.assertLess(arm_x, 0)
        self.assertLess(arm_z, 0)

    def test_thrust_below_wing_is_nose_up(self):
        torque, _ = self.root_and_outboard(thrust=1000.0)
        np.testing.assert_allclose(torque, [-wbx.engine_arms()[1] * 1000.0, 0], atol=1e-9)
        self.assertGreater(torque[0], 0)

    def test_engine_weight_ahead_of_wing_is_nose_down(self):
        torque, _ = self.root_and_outboard(n=1.0)
        np.testing.assert_allclose(torque, [geo.en_mass * geo.g * wbx.engine_arms()[0], 0], atol=1e-9)
        self.assertLess(torque[0], 0)

    def test_positive_pitching_moment_is_nose_up(self):
        torque, y = self.root_and_outboard(cm_moment=100.0)
        np.testing.assert_allclose(torque, 100.0 * (wbx.y_data[-1] - y), rtol=1e-9)

    def test_upward_lift_ahead_of_the_shear_centre_is_nose_up(self):
        torque, y = self.root_and_outboard(normal_force=100.0)
        fine = np.linspace(y[0], wbx.y_data[-1], 5001)
        self.assertAlmostEqual(torque[0], 100.0 * np.trapezoid(wbx.lift_arm(fine), fine), delta=0.01)
        self.assertGreater(torque[1], 0)

    def test_engine_weight_torque_does_not_depend_on_angle(self):
        # n * m * g normal to the chord at any angle of attack
        y = np.array([0.0])
        with mock.patch.object(wbx, "find_ang", return_value=15.0), \
             mock.patch.object(wbx, "aero_dist", return_value=np.zeros_like(wbx.y_data)), \
             mock.patch.object(wbx, "moment_dist", return_value=np.zeros_like(wbx.y_data)):
            torque = wbx.torque_diagram(100.0, "ZFW", 0.0, 2.5, 0.0, y)
        self.assertAlmostEqual(torque[0], 2.5 * geo.en_mass * geo.g * wbx.engine_arms()[0], places=6)


class ForceBalance(unittest.TestCase):
    def test_root_shear_balances_lift_and_wing_mass(self):
        # root shear of one wing = its normal force - n g (wing structure + engine), at the solved angle.
        # ZFW cases only: they carry no fuel, so the coarse fuel sampling does not enter.
        y = np.linspace(0, wbx.y_data[-1], 200001)
        wing_mass = np.trapezoid(geo.wing_mass_dist(y), y)
        for case_id, (V, weight, T, n, h) in load_cases():
            if weight != "ZFW" or V == 0:
                continue
            with self.subTest(case=case_id):
                ang = wbx.find_ang(V, weight, n, h)
                self.assertGreater(abs(ang), 4)  # the cos(ang) factor would be visible here
                normal = np.trapezoid(np.interp(y, wbx.y_data, wbx.aero_dist(ang, h, V)), y)
                expected = normal - n * geo.g * (wing_mass + geo.en_mass)
                shear = wbx.shear_moment(V, weight, T, n, h, np.array([0.0]))[0][0]
                self.assertAlmostEqual(shear, expected, delta=1.0)


if __name__ == "__main__":
    unittest.main()
