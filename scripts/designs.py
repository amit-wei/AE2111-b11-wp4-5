"""The three preliminary wing box design options of WP4.3.

All three use AL2024-T81, the front spar at 15% and the rear spar at 60% of the chord, and four spanwise steps:
root to just outboard of the engine (y = 4.046 m), then two steps over the fuel tank, then the outer wing.
Thicknesses are in metres and stringer areas in m^2. Run design_options.py to analyse them.

The numbers are the output of sizing.py with the earlier torque model, which had no lift moment arm about the box
centroid: per step the least material that keeps the bending stress at or below
sigma_y / 1.5 and the spar web shear at or below tau_y / 1.5 in every loading case, with minimum gauges of 1.6 mm
and 60 mm^2 stringers, rounded up to 0.1 mm and 10 mm^2. Every spar web has ONE thickness over its whole length
(one sheet gauge, no thickness steps or splices in the fuel tank wall). The stiffness limits are met with a large
margin (deflection and twist below about 40% of their limits): strength, not stiffness, sizes this wing box.
With the current torque these dimensions still meet every check of sizing.py, but they are no longer its output: the
shear is lower, so running sizing.py now gives thinner spar webs (and for option B slightly more skin and stringer).
These numbers have not been updated.
Each option keeps its own skin/stringer split and stringer count, so the three philosophies stay different.
"""

from stiffness import WingBoxDesign

STEPS = (0.0, 4.25, 7.0, 9.5)  # [m] step starts; 4.25 m keeps the engine attachment inside the root step

mm = 1e-3
mm2 = 1e-6

# Option A: thin skin carried by many stringers (conventional transport-aircraft wing).
STRINGER = WingBoxDesign(
    name="A: Stringer-stiffened skin",
    philosophy=(
        "Bending is taken mostly by many closely spaced stringers on a thin skin. The short stringer pitch "
        "keeps the skin panels small, which is what WP5 needs against skin buckling, and the stringer count "
        "can be dropped step by step outboard as the moment falls."
    ),
    step_start=STEPS,
    t_front=(3.4 * mm, 3.4 * mm, 3.4 * mm, 3.4 * mm),
    t_mid=(0, 0, 0, 0),
    t_rear=(3.0 * mm, 3.0 * mm, 3.0 * mm, 3.0 * mm),
    t_top=(3.2 * mm, 2.4 * mm, 1.6 * mm, 1.6 * mm),
    t_bot=(2.7 * mm, 2.1 * mm, 1.6 * mm, 1.6 * mm),
    n_stringers=(22, 18, 14, 9),
    a_stringer=(370 * mm2, 240 * mm2, 90 * mm2, 60 * mm2),
)

# Option B: thick skin with only a few stringers (machined-panel style).
THICK_SKIN = WingBoxDesign(
    name="B: Thick skin, few stringers",
    philosophy=(
        "The skin itself carries most of the bending, so only a few stringers are needed. Fewer parts and "
        "fasteners, a smooth fuel-tank wall, and the thick closed box gives the highest torsional stiffness "
        "per kilogram; the cost is weight, since thick skin near the neutral axis is less efficient than "
        "stringers at the corners, and wide skin panels between the stringers."
    ),
    step_start=STEPS,
    t_front=(3.4 * mm, 3.4 * mm, 3.4 * mm, 3.4 * mm),
    t_mid=(0, 0, 0, 0),
    t_rear=(3.0 * mm, 3.0 * mm, 3.0 * mm, 3.0 * mm),
    t_top=(7.4 * mm, 5.4 * mm, 2.7 * mm, 1.6 * mm),
    t_bot=(6.5 * mm, 4.5 * mm, 2.4 * mm, 1.6 * mm),
    n_stringers=(6, 6, 4, 4),
    a_stringer=(210 * mm2, 170 * mm2, 100 * mm2, 60 * mm2),
)

# Option C: three spars inboard (two-cell box), strong spar webs, moderate skin and stringers.
MULTI_SPAR = WingBoxDesign(
    name="C: Three-spar inboard (two-cell)",
    philosophy=(
        "A middle spar at 37.5% chord runs from the root to just outboard of the engine, where the shear, "
        "torque and engine loads are highest. It halves the spar-web and skin panel widths inboard (helping "
        "against shear and skin buckling in WP5), gives a second load path (fail-safe) and makes the box "
        "two-cell for torsion. Outboard it is a normal two-spar box with moderate skin and stringers."
    ),
    step_start=STEPS,
    t_front=(2.9 * mm, 2.9 * mm, 2.9 * mm, 2.9 * mm),
    t_mid=(2.3 * mm, 0, 0, 0),
    t_rear=(2.6 * mm, 2.6 * mm, 2.6 * mm, 2.6 * mm),
    t_top=(4.9 * mm, 3.6 * mm, 1.8 * mm, 1.6 * mm),
    t_bot=(4.4 * mm, 3.1 * mm, 1.6 * mm, 1.6 * mm),
    n_stringers=(14, 12, 10, 6),
    a_stringer=(360 * mm2, 260 * mm2, 130 * mm2, 60 * mm2),
    x_mid=0.375,
)

OPTIONS = (STRINGER, THICK_SKIN, MULTI_SPAR)
