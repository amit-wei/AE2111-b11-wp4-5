"""Checks for the V-n manoeuvre envelope (reader appendix E)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from optional_stiffness import main  # also puts scripts/ on the path
import geometry as geo
import vn_diagram as vn


def envelope(weight, h):
    V_F = vn.flap_speed(vn.stall_speed(vn.MTOW, vn.CLmax_to),
                        vn.stall_speed(vn.MLW, vn.CLmax_to),
                        vn.stall_speed(vn.MLW, vn.CLmax_land))
    return vn.vn_envelope(vn.weights[weight], h, vn.V_C, vn.M_C, V_F,
                          vn.CLmax_clean, vn.CLmax_land)


def combinations():
    for weight in vn.weights:
        for h in vn.altitudes:
            yield weight, h


class Envelope(unittest.TestCase):
    def test_positive_limit_load_factor(self):
        mtow_lb = geo.w_mtow / 0.45359237
        expected = min(max(2.1 + 24000 / (mtow_lb + 10000), 2.5), 3.8)
        self.assertAlmostEqual(vn.n_max(), expected)

    def test_stall_and_manoeuvre_speed(self):
        for weight, h in combinations():
            with self.subTest(weight=weight, h=h):
                _, corners = envelope(weight, h)
                # at the stall speed, maximum lift carries exactly n = 1
                V_S1 = -corners["H"][1] * corners["H"][0]
                lift = 0.5 * 1.225 * V_S1**2 * geo.S * geo.CLmax_clean
                self.assertAlmostEqual(lift / (vn.weights[weight] * geo.g), 1)
                self.assertAlmostEqual(corners["A"][0], V_S1 * np.sqrt(vn.n_max()))

    def test_dive_speed(self):
        sea_level, cruise = vn.altitudes
        self.assertAlmostEqual(vn.dive_speed(vn.V_C, vn.M_C, sea_level), vn.V_C / 0.8)
        # at cruise altitude the Mach margin of 0.05 is the lower limit
        _, _, rho, a = vn.isa(cruise)
        expected = (vn.M_C + 0.05) * a * np.sqrt(rho / vn.rho0)
        self.assertAlmostEqual(vn.dive_speed(vn.V_C, vn.M_C, cruise), expected)

    def test_cruise_speed_matches_cruise_mach(self):
        self.assertAlmostEqual(vn.mach_to_eas(geo.M_cr, geo.h_cr), geo.V_C_EAS, delta=0.1)

    def test_speed_order_and_limits(self):
        for weight, h in combinations():
            with self.subTest(weight=weight, h=h):
                curves, corners = envelope(weight, h)
                self.assertLess(corners["A"][0], vn.V_C)
                self.assertLess(vn.V_C, corners["D"][0])
                self.assertAlmostEqual(curves["clean"][1].max(), vn.n_max())
                self.assertAlmostEqual(curves["negative"][1].min(), -1.0)
                self.assertAlmostEqual(curves["flaps"][1].max(), 2.0)


class LoadingCases(unittest.TestCase):
    def test_flight_cases_lie_on_their_envelope(self):
        cases = main.pd.read_csv(main.CASE_FILE, sep="\t", dtype={"Speed": str})
        for c in cases.itertuples(index=False):
            if c.Speed == "0":  # ground case, not part of the manoeuvre envelope
                continue
            with self.subTest(case=c.Case_ID):
                h, n = float(c.Altitude_m), float(c.Load_Factor_n)
                V = main.loading_speed(c.Speed, c.Weight, h)
                _, corners = envelope(c.Weight, h)
                on_corner = [name for name, (V_c, n_c) in corners.items()
                             if np.isclose(V, V_c) and np.isclose(n, n_c)]
                self.assertTrue(on_corner, f"V={V:.2f}, n={n} is not a corner point")


if __name__ == "__main__":
    unittest.main()
