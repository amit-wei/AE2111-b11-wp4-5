"""The three preliminary wing box design options of WP4.3.

All three use AL2024-T81, the front spar at 15% and the rear spar at 60% of the chord, and four spanwise steps:
root to just outboard of the engine (y = 4.046 m), then two steps over the fuel tank, then the outer wing.
Thicknesses are in metres and stringer areas in m^2. Run design_options.py to analyse them.

The real wing box is continuous (tapering skins); the four steps only model it, so each step holds the mid value of
what is needed. The numbers are the output of sizing.py: per step the least material that keeps the bending stress
at the middle of the step at or below sigma_y / 1.5, and the spar web shear at or below tau_y / 1.5 everywhere,
in every loading case, with minimum gauges of 1.6 mm
and 60 mm^2 stringers, rounded up to 0.1 mm and 10 mm^2. Every spar web has ONE thickness over its whole length
(one sheet gauge, no thickness steps or splices in the fuel tank wall). The stiffness limits are met with a large
margin (at ultimate load, 1.5 x limit, deflection and twist stay below about 70% of their limits): strength, not
stiffness, sizes this wing box. The OEW load cases (10 to 17) are never critical.
Each option keeps its own skin/stringer split and stringer count, so the three philosophies stay different.
"""

from stiffness import WingBoxDesign

STEPS = (0.0, 4.25, 7.0, 9.5)  # [m] step starts; 4.25 m keeps the engine attachment inside the root step

mm = 1e-3
mm2 = 1e-6

#NEW DESIGN AFTER BUCKLING ANALYSIS
STRINGER = WingBoxDesign(
    name="A: Stringer-stiffened skin",
    philosophy='Bending is taken mostly by many closely spaced stringers on a thin skin. The short stringer pitch keeps the skin panels small, which is what WP5 needs against skin buckling, and the stringer count can be dropped step by step outboard as the moment falls.',
    step_start=STEPS,
    t_front=(7.01 * mm, 5.79 * mm, 4.35 * mm, 2.97 * mm),
    t_mid=(0, 0, 0, 0),
    t_rear=(6.23 * mm, 5.15 * mm, 3.87 * mm, 2.64 * mm),
    t_top=(3.67 * mm, 3.32 * mm, 2.84 * mm, 1.94 * mm),
    t_bot=(3.23 * mm, 3.12 * mm, 2.84 * mm, 1.94 * mm),
    n_stringers=(22, 18, 14, 9),
    a_stringer=(290.0 * mm2, 226.3 * mm2, 155.7 * mm2, 72.6 * mm2),
)

THICK_SKIN = WingBoxDesign(
    name="B: Thick skin, few stringers",
    philosophy='The skin itself carries most of the bending, so only a few stringers are needed. Fewer parts and fasteners, a smooth fuel-tank wall, and the thick closed box gives the highest torsional stiffness per kilogram; the cost is the wide skin panels between the stringers.',
    step_start=STEPS,
    t_front=(7.01 * mm, 5.79 * mm, 4.35 * mm, 2.97 * mm),
    t_mid=(0, 0, 0, 0),
    t_rear=(6.23 * mm, 5.15 * mm, 3.87 * mm, 2.64 * mm),
    t_top=(10.15 * mm, 7.99 * mm, 7.36 * mm, 3.78 * mm),
    t_bot=(8.86 * mm, 6.63 * mm, 7.36 * mm, 3.78 * mm),
    n_stringers=(6, 6, 4, 4),
    a_stringer=(190.0 * mm2, 169.4 * mm2, 96.7 * mm2, 60.0 * mm2),
)

MULTI_SPAR = WingBoxDesign(
    name="C: Three-spar inboard (two-cell)",
    philosophy='A middle spar runs from the root to just outboard of the engine, where the shear, torque and engine loads are highest. It halves the spar-web and skin panel widths inboard (helping against shear and skin buckling in WP5), gives a second load path (fail-safe) and makes the box two-cell for torsion. Outboard it is a normal two-spar box with moderate skin and stringers.',
    step_start=STEPS,
    t_front=(6.91 * mm, 5.71 * mm, 4.29 * mm, 2.93 * mm),
    t_mid=(5.65 * mm, 0, 0, 0),
    t_rear=(6.28 * mm, 5.19 * mm, 3.90 * mm, 2.67 * mm),
    t_top=(5.33 * mm, 4.61 * mm, 3.78 * mm, 2.84 * mm),
    t_bot=(4.80 * mm, 4.08 * mm, 3.78 * mm, 2.84 * mm),
    n_stringers=(14, 12, 10, 6),
    a_stringer=(300.0 * mm2, 209.0 * mm2, 141.5 * mm2, 66.0 * mm2),
    x_mid=0.375,
)

OPTIONS = (STRINGER, THICK_SKIN, MULTI_SPAR)

'''
WP4 design

# Option A: thin skin carried by many stringers (conventional transport-aircraft wing).
STRINGER = WingBoxDesign(
    name="A: Stringer-stiffened skin",
    philosophy=(
        "Bending is taken mostly by many closely spaced stringers on a thin skin. The short stringer pitch "
        "keeps the skin panels small, which is what WP5 needs against skin buckling, and the stringer count "
        "can be dropped step by step outboard as the moment falls."
    ),
    step_start=STEPS,
    t_front=(2.7 * mm, 2.7 * mm, 2.7 * mm, 2.7 * mm),
    t_mid=(0, 0, 0, 0),
    t_rear=(2.4 * mm, 2.4 * mm, 2.4 * mm, 2.4 * mm),
    t_top=(2.5 * mm, 1.7 * mm, 1.6 * mm, 1.6 * mm),
    t_bot=(2.2 * mm, 1.6 * mm, 1.6 * mm, 1.6 * mm),
    n_stringers=(22, 18, 14, 9),
    a_stringer=(290 * mm2, 170 * mm2, 60 * mm2, 60 * mm2),
)

# Option B: thick skin with only a few stringers (machined-panel style).
THICK_SKIN = WingBoxDesign(
    name="B: Thick skin, few stringers",
    philosophy=(
        "The skin itself carries most of the bending, so only a few stringers are needed. Fewer parts and "
        "fasteners, a smooth fuel-tank wall, and the thick closed box gives the highest torsional stiffness "
        "per kilogram; the cost is the wide skin panels between the stringers."
    ),
    step_start=STEPS,
    t_front=(2.7 * mm, 2.7 * mm, 2.7 * mm, 2.7 * mm),
    t_mid=(0, 0, 0, 0),
    t_rear=(2.4 * mm, 2.4 * mm, 2.4 * mm, 2.4 * mm),
    t_top=(6.3 * mm, 4.1 * mm, 1.6 * mm, 1.6 * mm),
    t_bot=(5.5 * mm, 3.4 * mm, 1.6 * mm, 1.6 * mm),
    n_stringers=(6, 6, 4, 4),
    a_stringer=(190 * mm2, 140 * mm2, 60 * mm2, 60 * mm2),
)

# Option C: three spars inboard (two-cell box), strong spar webs, moderate skin and stringers.
MULTI_SPAR = WingBoxDesign(
    name="C: Three-spar inboard (two-cell)",
    philosophy=(
        "A middle spar runs from the root to just outboard of the engine, where the shear, "
        "torque and engine loads are highest. It halves the spar-web and skin panel widths inboard (helping "
        "against shear and skin buckling in WP5), gives a second load path (fail-safe) and makes the box "
        "two-cell for torsion. Outboard it is a normal two-spar box with moderate skin and stringers."
    ),
    step_start=STEPS,
    t_front=(2.2 * mm, 2.2 * mm, 2.2 * mm, 2.2 * mm),
    t_mid=(1.8 * mm, 0, 0, 0),
    t_rear=(2.0 * mm, 2.0 * mm, 2.0 * mm, 2.0 * mm),
    t_top=(4.0 * mm, 2.6 * mm, 1.6 * mm, 1.6 * mm),
    t_bot=(3.6 * mm, 2.3 * mm, 1.6 * mm, 1.6 * mm),
    n_stringers=(14, 12, 10, 6),
    a_stringer=(300 * mm2, 190 * mm2, 60 * mm2, 60 * mm2),
    x_mid=0.375,
)

OPTIONS = (STRINGER, THICK_SKIN, MULTI_SPAR)
'''