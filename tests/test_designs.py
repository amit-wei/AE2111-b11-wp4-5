"""Checks for the WP4.3 design options and the design-dependent section helpers."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import deflection as dfl
import designs
import geometry as geo
import stiffness


class DesignInput(unittest.TestCase):
    def test_default_is_used_without_a_design(self):
        for yi in (0.0, 5.0, 11.0):
            self.assertEqual(stiffness.section(yi), stiffness.section(yi, stiffness.DEFAULT))

    def test_wrong_number_of_step_values_is_refused(self):
        with self.assertRaises(ValueError):
            replace(stiffness.DEFAULT, t_top=(0.003, 0.002))

    def test_middle_spar_only_where_set(self):
        c = designs.MULTI_SPAR
        two_spar = replace(c, t_mid=(0, 0, 0, 0))
        self.assertGreater(stiffness.section(1.0, c)[1], stiffness.section(1.0, two_spar)[1])  # root step: J up
        self.assertEqual(stiffness.section(8.0, c), stiffness.section(8.0, two_spar))          # outboard: same

    def test_steps_change_at_the_given_positions(self):
        d = designs.STRINGER
        self.assertEqual(stiffness.which_step(d.step_start[1] - 1e-6, d), 0)
        self.assertEqual(stiffness.which_step(d.step_start[1], d), 1)


class Helpers(unittest.TestCase):
    def test_box_mass_of_a_constant_section(self):
        d = replace(stiffness.DEFAULT, step_start=(0,), t_front=(0.004,), t_mid=(0,), t_rear=(0.004,),
                    t_top=(0.003,), t_bot=(0.003,), n_stringers=(10,), a_stringer=(2e-4,))
        y = np.linspace(0, geo.b / 2, 2001)
        area = [stiffness.section_properties(yi, d)["area"] for yi in y]
        self.assertAlmostEqual(dfl.box_mass(d, 2001), geo.al_rho * np.trapezoid(area, y))
        self.assertGreater(dfl.box_mass(d), 0)

    def test_upward_lift_compresses_the_top_skin(self):
        y = np.array([0.0, 2.0])
        moment = np.array([-1e6, -5e5])  # upward lift gives a negative moment
        tension, compression = dfl.bending_stress(y, moment)
        p = stiffness.section_properties(0.0)
        self.assertAlmostEqual(compression[0], -1e6 * (p["z_top"] - p["z_c"]) / p["ixx"])
        self.assertAlmostEqual(tension[0], -1e6 * (p["z_bot"] - p["z_c"]) / p["ixx"])
        self.assertTrue((tension > 0).all() and (compression < 0).all())


class Options(unittest.TestCase):
    def test_three_different_options(self):
        self.assertEqual(len(designs.OPTIONS), 3)
        self.assertEqual(len({d.name for d in designs.OPTIONS}), 3)

    def test_realistic_gauges(self):
        for d in designs.OPTIONS:
            for t in d.t_front + d.t_rear + d.t_top + d.t_bot:
                self.assertTrue(1.5e-3 <= t <= 12e-3, d.name)
            self.assertTrue(all(n > 0 for n in d.n_stringers), d.name)


if __name__ == "__main__":
    unittest.main()
