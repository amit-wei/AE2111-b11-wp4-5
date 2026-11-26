"""Checks for the XFLR5 tables."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import aero_data
import wingbox_common as wbx

# column layout: (y, coefficient, blank) for each XFLR5 angle, then one more blank column
Y_COLS = slice(0, 117, 3)
COEFF_COLS = slice(1, 117, 3)

RAW = (aero_data.cl_raw, aero_data.cd_raw, aero_data.cm_raw)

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



if __name__ == "__main__":
    unittest.main()
