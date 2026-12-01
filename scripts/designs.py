"""The three preliminary wing box design options of WP4.3.

All three use AL2024-T81, the front spar at 15% and the rear spar at 60% of the chord, and four spanwise steps:
root to just outboard of the engine (y = 4.046 m), then two steps over the fuel tank, then the outer wing.
Thicknesses are in metres and stringer areas in m^2. Run design_options.py to analyse them.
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
    t_front=(4.0 * mm, 3.5 * mm, 3.0 * mm, 2.5 * mm),
    t_mid=(0, 0, 0, 0),
    t_rear=(3.5 * mm, 3.0 * mm, 2.5 * mm, 2.0 * mm),
    t_top=(3.8 * mm, 3.0 * mm, 2.5 * mm, 2.0 * mm),
    t_bot=(3.2 * mm, 2.5 * mm, 2.0 * mm, 1.6 * mm),
    n_stringers=(22, 18, 14, 9),
    a_stringer=(450 * mm2, 300 * mm2, 220 * mm2, 140 * mm2),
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
    t_front=(3.5 * mm, 3.0 * mm, 2.5 * mm, 2.0 * mm),
    t_mid=(0, 0, 0, 0),
    t_rear=(3.0 * mm, 2.5 * mm, 2.0 * mm, 2.0 * mm),
    t_top=(9.0 * mm, 6.5 * mm, 4.5 * mm, 3.0 * mm),
    t_bot=(8.0 * mm, 5.5 * mm, 4.0 * mm, 2.5 * mm),
    n_stringers=(6, 6, 4, 4),
    a_stringer=(250 * mm2, 200 * mm2, 150 * mm2, 100 * mm2),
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
    t_front=(5.0 * mm, 4.0 * mm, 3.0 * mm, 2.5 * mm),
    t_mid=(4.0 * mm, 0, 0, 0),
    t_rear=(4.5 * mm, 3.5 * mm, 2.5 * mm, 2.0 * mm),
    t_top=(5.8 * mm, 4.2 * mm, 2.8 * mm, 2.0 * mm),
    t_bot=(5.2 * mm, 3.6 * mm, 2.4 * mm, 1.8 * mm),
    n_stringers=(14, 12, 10, 6),
    a_stringer=(430 * mm2, 310 * mm2, 190 * mm2, 130 * mm2),
    x_mid=0.375,
)

OPTIONS = (STRINGER, THICK_SKIN, MULTI_SPAR)
