"""Numbers of the compliance matrix (WP5, Final design chapter) that come from the WP4 models.

Run from the scripts folder: uv run python compliance_numbers.py

REQ-WING-STR-01  tip displacement at ultimate load, against 15% of the span
REQ-WING-STR-02  tip rotation at ultimate load, against 10 deg
REQ-WING-STR-03  bending stress at limit load (mid-step), against the yield stress
REQ-WING-STR-06  fuel that fits in the integral tank, against geo.w_mf

The first three are the rows of the table of design_options.py, which is run here without plots.

Fuel: the tank is the wing box between the spars from geo.fuel_y_start to geo.fuel_y_end, both wings. Its volume is
the enclosed box area minus the area of the material (skins, webs, stringers) integrated over the span. Ribs, sealant,
the fuel pump / vent / sump volumes and any volume outside the box (leading edge, trailing edge, centre section) are
not included. The fuel density is an assumption: the project has no value, so 800 kg/m^3 (Jet A-1, 775 to 840 kg/m^3).
"""

import numpy as np

import deflection as dfl
import design_options
import designs
import geometry as geo
import stiffness

FUEL_DENSITY = 800.0  # kg/m^3, assumed (Jet A-1 is 775 to 840)


def tank_volume(design, n=2001):
    """Fuel volume [m^3] in both wings: enclosed box area minus the material area, integrated over the tank span."""
    y = np.linspace(geo.fuel_y_start, geo.fuel_y_end, n)
    props = [stiffness.section_properties(v, design) for v in y]
    free = np.array([p["box_area"] - p["area"] for p in props])
    return 2 * np.trapezoid(free, y)


if __name__ == "__main__":
    table = design_options.run(plots=False).set_index("Option")
    print(f"Limits: deflection {dfl.max_deflection:.3f} m, twist {dfl.max_twist:.0f} deg, yield {geo.al_sig_y / 1e6:.0f} MPa\n")
    for design in designs.OPTIONS:
        row = table.loc[design.name]
        volume = tank_volume(design)
        fuel = volume * FUEL_DENSITY
        print(design.name)
        print(f"  STR-01 max deflection {row['Max deflection [m]']:.2f} m (case {row['Deflection case']})")
        print(f"  STR-02 max twist      {row['Max twist [deg]']:.2f} deg (case {row['Twist case']})")
        print(f"  STR-03 max tension    {row['Max tension (limit, mid-step) [MPa]']:.0f} MPa, "
              f"max compression {row['Max compression (limit, mid-step) [MPa]']:.0f} MPa")
        print(f"  STR-06 tank volume    {volume:.3f} m^3 -> {fuel:.0f} kg at {FUEL_DENSITY:.0f} kg/m^3 "
              f"= {100 * fuel / geo.w_mf:.0f}% of the required {geo.w_mf:.0f} kg")
