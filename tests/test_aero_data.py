"""Checks for the XFLR5 tables and the Prandtl-Glauert correction (reader appendix E.2)."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import aero_data
import geometry as geo
import vn_diagram as vn
import wingbox_common as wbx

# column layout: (y, coefficient, blank) for each XFLR5 angle, then one more blank column
Y_COLS = slice(0, 117, 3)
COEFF_COLS = slice(1, 117, 3)

RAW = (aero_data.cl_raw, aero_data.cd_raw, aero_data.cm_raw)

# flight condition with a large correction (M = 0.77 at cruise altitude)
V, H = geo.V_C_EAS, geo.h_cr


class Tables(unittest.TestCase):
    def test_layout(self):
        for table in RAW:
            self.assertEqual(table.shape, (20, 118))
            self.assertTrue(np.isfinite(table[:, Y_COLS]).all())
            self.assertTrue(np.isfinite(table[:, COEFF_COLS]).all())
            self.assertTrue(np.isnan(table[:, 2::3]).all())
            self.assertTrue(np.isnan(table[:, -1]).all())

    def test_half_wing_starts_at_centreline(self):
        for table in RAW:
            y = table[:, 0]
            self.assertEqual(y[0], 0)
            self.assertTrue((np.diff(y) > 0).all())  # so no station has negative y

    def test_centreline_row_is_interpolated(self):
        for name, table in zip(("CL", "CD", "CM"), RAW):
            with self.subTest(table=name):
                full = aero_data.read_table(name)
                expected = [np.interp(0.0, full[:, 0], full[:, j]) for j in range(1, 117, 3)]
                np.testing.assert_allclose(table[0, COEFF_COLS], expected)

    def test_input_without_centreline_coverage_is_rejected(self):
        full = aero_data.read_table("CL")
        with self.assertRaises(ValueError):
            aero_data.half_wing(full[full[:, 0] > 0])

    def test_all_columns_share_the_same_stations(self):
        for table in RAW:
            stations = table[:, Y_COLS]
            expected = np.broadcast_to(wbx.y_data[:, None], stations.shape)
            np.testing.assert_array_equal(stations, expected)


class PrandtlGlauert(unittest.TestCase):
    def test_known_factors(self):
        for M, k in ((0.0, 1.0), (0.6, 1.25), (0.8, 5 / 3)):
            self.assertAlmostEqual(aero_data.pg_factor(M), k)

    def test_invalid_mach_is_rejected(self):
        for M in (-0.1, 1.0, 1.2):
            with self.subTest(M=M), self.assertRaises(ValueError):
                aero_data.pg_factor(M)
        with self.assertRaises(ValueError):
            aero_data.corrected_data(250.0, H)  # supersonic at cruise altitude

    def test_mach_number(self):
        for h in vn.altitudes:
            with self.subTest(h=h):
                _, _, rho, a = vn.isa(h)
                V_tas = 150.0 * np.sqrt(vn.rho0 / rho)
                self.assertAlmostEqual(aero_data.mach_number(150.0, h), V_tas / a)

    def test_only_coefficients_are_scaled(self):
        k = aero_data.pg_factor(aero_data.mach_number(V, H))
        tables = aero_data.corrected_data(V, H)
        for name, table, raw, scale in zip(("CL", "CD", "CM"), tables, RAW, (k, k**2, k)):
            with self.subTest(table=name):
                np.testing.assert_allclose(table[:, COEFF_COLS], scale * raw[:, COEFF_COLS])
                other = np.ones(raw.shape[1], dtype=bool)
                other[COEFF_COLS] = False
                np.testing.assert_array_equal(table[:, other], raw[:, other])

    def test_raw_tables_are_not_changed(self):
        before = [raw.copy() for raw in RAW]
        tables = aero_data.corrected_data(V, H)
        for table, raw, old in zip(tables, RAW, before):
            self.assertFalse(np.shares_memory(table, raw))
            np.testing.assert_array_equal(raw, old)

    def test_no_correction_at_zero_speed(self):
        for table, raw in zip(aero_data.corrected_data(0.0, H), RAW):
            np.testing.assert_array_equal(table, raw)

    def test_zero_lift_angle_is_unchanged(self):
        def zero_lift_angle(cl_table):
            lift = lambda ang: np.trapezoid(wbx.coeff_dist(cl_table, ang) * geo.chord(wbx.y_data),
                                            wbx.y_data)
            return brentq(lift, -10, 10, xtol=1e-12)

        cl_table = aero_data.corrected_data(V, H)[0]
        self.assertAlmostEqual(zero_lift_angle(cl_table), zero_lift_angle(aero_data.cl_raw), places=9)

    def test_load_distributions_are_corrected(self):
        _, _, rho, a = vn.isa(H)
        k = 1 / np.sqrt(1 - (V * np.sqrt(vn.rho0 / rho) / a)**2)
        q = vn.rho0 * V**2 / 2
        c = geo.chord(wbx.y_data)
        # inside the XFLR5 range, and outside it where drag is extrapolated differently
        for ang in (5.0, 20.0):
            with self.subTest(ang=ang):
                cl = k * wbx.coeff_dist(aero_data.cl_raw, ang)
                cd = k**2 * wbx.drag_coeff_dist(ang)
                cm = k * wbx.coeff_dist(aero_data.cm_raw, ang)
                normal = q * c * (cl * np.cos(np.radians(ang)) + cd * np.sin(np.radians(ang)))
                np.testing.assert_allclose(wbx.aero_dist(ang, H, V), normal)
                np.testing.assert_allclose(wbx.moment_dist(ang, H, V), q * c**2 * cm)


if __name__ == "__main__":
    unittest.main()
