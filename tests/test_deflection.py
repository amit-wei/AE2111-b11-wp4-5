"""Checks for the deflection and twist calculation (reader WP4.2, appendix D.2)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import deflection as dfl
import geometry as geo
import stiffness


class Deflection(unittest.TestCase):
    def test_ultimate_is_safety_factor_times_limit(self):
        # linear model: the ultimate deflection and twist are 1.5 times those at limit load
        y = np.linspace(0, 10, 101)
        moment, torque, i, j = -1000 * (10 - y), 500 + 0 * y, np.full_like(y, 2e-4), np.full_like(y, 1e-4)
        v, theta = dfl.deflection(y, moment, torque, i, j)
        v_u, theta_u = dfl.ultimate_deflection(y, moment, torque, i, j)
        np.testing.assert_allclose(v_u, 1.5 * v)
        np.testing.assert_allclose(theta_u, 1.5 * theta)

    def test_tip_load_on_cantilever(self):
        # point load P at the tip: v(L) = P L^3 / (3 E I), slope at the tip P L^2 / (2 E I)
        L, P, I = 10.0, 1000.0, 2e-4
        y = np.linspace(0, L, 20001)
        moment = -P * (L - y)  # upward tip load gives a negative moment
        v, _ = dfl.deflection(y, moment, np.zeros_like(y), np.full_like(y, I), np.ones_like(y))
        self.assertAlmostEqual(v[-1] / (P * L**3 / (3 * geo.al_E * I)), 1, places=6)
        self.assertEqual(v[0], 0)

    def test_varying_stiffness(self):
        # I halves at mid span under a uniform torque: twist adds T a / (G J) + T a / (G J / 2)
        a, T, J = 5.0, 3000.0, 1e-4
        y = np.linspace(0, 2 * a, 2001)
        j = np.where(y <= a, J, J / 2)
        _, theta = dfl.deflection(y, np.zeros_like(y), np.full_like(y, T), np.ones_like(y), j)
        self.assertAlmostEqual(theta[-1] / (3 * T * a / (geo.al_G * J)), 1, places=3)

    def test_nose_up_torque_twists_nose_up(self):
        y = np.linspace(0, 5, 101)
        _, theta = dfl.deflection(y, np.zeros_like(y), np.full_like(y, 100.0), np.ones_like(y), np.ones_like(y))
        self.assertGreater(theta[-1], 0)


class Limits(unittest.TestCase):
    def test_limit_values(self):
        self.assertAlmostEqual(dfl.max_deflection, 0.15 * geo.b)
        self.assertEqual(dfl.max_twist, 10.0)

    def test_check_uses_largest_value_in_either_direction(self):
        v = np.array([0.0, -0.5, 0.2])
        theta = np.radians([0.0, 3.0, -4.0])
        v_max, twist_max, ok = dfl.check_limits(v, theta)
        self.assertAlmostEqual(v_max, 0.5)
        self.assertAlmostEqual(twist_max, 4.0)
        self.assertTrue(ok)

    def test_exceeding_either_limit_fails(self):
        small = np.zeros(3)
        self.assertFalse(dfl.check_limits(np.array([0, 0, dfl.max_deflection * 1.01]), small)[2])
        self.assertFalse(dfl.check_limits(small, np.radians([0, 0, -dfl.max_twist * 1.01]))[2])


class SectionProfiles(unittest.TestCase):
    def test_matches_stiffness_section(self):
        y = np.array([0.0, 3.0, 6.0, 11.0])
        ixx, j = dfl.section_profiles(y)
        for i, yi in enumerate(y):
            self.assertEqual((ixx[i], j[i]), stiffness.section(yi))
        self.assertTrue((ixx > 0).all() and (j > 0).all())


if __name__ == "__main__":
    unittest.main()
