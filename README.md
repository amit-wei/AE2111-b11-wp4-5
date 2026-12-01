# AE2111-I Group B11: wing box analysis (WP4)

Wing loads and V-n diagrams for the preliminary wing box design.

## Setup

Needs [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
```

If you manage your own virtual environment, install `numpy`, `scipy`, `pandas` and `matplotlib`.

## Running

| Command | What it does |
|---|---|
| `uv run python scripts/main.py` | Runs every loading case: prints the largest deflection and twist with a pass/fail against the limits, saves shear, moment and torque plots in `scripts/loading_cases/`, and I, J, deflection and twist plots in `scripts/stiffness_plots/` |
| `uv run python scripts/design_options.py` | WP4.3: analyses the three design options in `designs.py` for every loading case; prints box mass, largest deflection and twist against the limits and the largest bending stress, saves I, J, deflection and twist plots per option in `scripts/stiffness_plots/<option>/`, comparison plots in `scripts/stiffness_plots/comparison/` and `scripts/design_options_summary.csv` |
| `uv run python scripts/sizing.py` | Re-sizes the three design options to the least material that meets the requirements (about 4 minutes) and prints the resulting thicknesses; `designs.py` is not changed and still holds the sizing from the earlier torque model |
| `uv run python scripts/vn_diagram.py` | Shows the six V-n diagrams one by one and saves them in `scripts/vn_diagrams/` |
| `uv run python -m unittest discover tests -v` | Runs the tests |

`run_loading_cases()` in `main.py` also returns the shear, moment and torque arrays of every case, on 1001 spanwise
positions from 0 to `b/2`. The loads can be computed directly with `shear_moment(V, W, T, n, h, y)` and
`torque_diagram(V, W, T, n, h, y, design)` in `wingbox_common.py`: `V` in m/s EAS, `W` one of `"MTOW"`, `"ZFW"` or `"OEW"`,
thrust `T` in N, load factor `n`, altitude `h` in m and spanwise positions `y` in m.

## Files

| File | Contents |
|---|---|
| `scripts/geometry.py` | Shared inputs: planform, weights, engine, spar positions, material, speeds |
| `scripts/aero_data.py` | Reads the XFLR5 tables for one half wing; Mach number and compressibility correction |
| `scripts/wingbox_common.py` | Aerodynamic and inertial loads; shear, moment and torque |
| `scripts/stiffness.py` | Wing box cross-section: `WingBoxDesign` (all internal dimensions per spanwise step); I and J at a spanwise position (`section(y, design)`, the preliminary layout `DEFAULT` when no design is given); optional middle spar (two-cell torsion, reader appendix D.1), off when `t_mid` is 0 |
| `scripts/designs.py` | The three WP4.3 design options (A stringer-stiffened skin, B thick skin with few stringers, C three spars inboard), each a `WingBoxDesign` with its design philosophy |
| `scripts/sizing.py` | Sizing of the design options: allowables, minimum gauges, spar web shear stress, `size()` and `check()` |
| `scripts/design_options.py` | Runs every loading case on each design option and compares them |
| `scripts/deflection.py` | I and J along the span, deflection and twist from the moment and torque, limit checks and plots |
| `scripts/vn_diagram.py` | ISA atmosphere and CS-25 manoeuvre envelope |
| `scripts/main.py` | Runs the loading cases, deflection and twist, and plots the diagrams |
| `scripts/loading_cases/loading_cases.txt` | Tab-separated list of loading cases (the plots in the same folder are `main.py` output) |
| `data/*vsSPAN_wing.csv` | XFLR5 spanwise CL, CD and CM, -4 to 15 deg in 0.5 deg steps. CM is the section moment about its own quarter chord (`CmAirf@chord/4`), taken from the stored operating points of the XFLR5 project; the earlier export was about a fixed point near the root leading edge |
| `data/airfoil.dat` | SC(2)-0712 coordinates (Selig format) |

Change shared values in `geometry.py`, not inside the other scripts.

## Conventions

- SI units. `y` is the spanwise position, from 0 at the centreline to `b/2` at the tip.
- Speeds are equivalent airspeeds, so dynamic pressure uses sea-level density. Altitude changes the aerodynamic loads
  only through the Mach number.
- Shear is the net **upward** load outboard of `y`, with `dM/dy = V`. Upward lift gives a **negative** moment, so
  `M = -E I v''` with deflection `v` positive upward.
- Torque and twist are positive **nose-up**. Deflection and twist are integrated from a clamped root
  (`v = v' = theta = 0` at `y = 0`). The limits are checked on the largest value anywhere along the span:
  deflection 15% of the total span, twist ±10°.
- Torque is taken about the shear centre, assumed at the centroid of the wing box cross-section (reader WP4.1). The
  centroid `x_c`, `z_c` comes from `stiffness.section_properties` and depends on the design. The distributed torque is
  the XFLR5 quarter-chord moment plus the normal force times the distance from the quarter chord back to `x_c`. The
  engine arms (`wingbox_common.engine_arms`) run from the same centroid at the engine station to the engine CG
  (`en_x_cg`, positive aft of the local leading edge) and to the thrust line (`en_z_T`, positive up from the lowest
  point of the airfoil). Both are negative (engine ahead of and below the centroid). `torque_diagram` uses
  `stiffness.DEFAULT` when no design is given.
- The 1.5 safety factor (`geo.sf`) is applied **only to the final stresses**: margin = failure stress / (1.5 × applied
  stress). Loads, shear, moment, torque, deflection and twist are limit values, so do not apply the factor to loads or
  to `n`. Stresses are linear in the loads, so this gives the same stresses as factoring the loads.
- The load factor `n` is the aerodynamic force normal to the chord divided by the aircraft weight (thrust taken
  parallel to the chord), so every mass (wing, fuel, engine) is loaded with `n m g` normal to the chord, with no
  `cos(alpha)`. Reader appendix B.3 and the V-n diagram base `n` on lift instead; the two differ by a few percent at
  large angles.
- The angle of attack is solved so that the force normal to the chord (from lift and drag) on both wings equals
  `n W`. At zero airspeed it is set to zero. Outside the XFLR5 range, lift and moment coefficients are extrapolated
  linearly (reader appendix B.3) and drag is scaled with CL² from its 15 deg values.
- The XFLR5 stations straddle the centreline. `aero_data.py` keeps `y >= 0` and interpolates a row at `y = 0`, so that
  doubling the half wing counts the centre strip once.

## Compressibility correction

XFLR5 was run at 10 m/s without a compressibility correction. `aero_data.corrected_data(V_eas, h)` returns copies of
the tables with a Prandtl-Glauert correction at the **freestream** Mach number `M`, with `k = 1 / sqrt(1 - M²)`:
CL and CM are multiplied by `k` and CD by `k²`. The load functions in `wingbox_common.py` use these copies. The
tables `cl_data`, `cd_data` and `cm_data`, and `wing_cl`, stay incompressible.

Assumptions:

- Reader appendix E.2 gives the correction for the lift slope. Applying `k` to all the CL and CM data is our own
  modelling assumption.
- The rule gives no drag correction. `CD k²` is an approximation that keeps induced drag about unchanged at a given
  CL. The XFLR5 CD behaves like induced drag only (no viscous or wave drag is included); any other drag added to
  the table would be scaled by `k²` too.
- It is a 2D rule applied to the whole 3D wing.
- It is unreliable above about `M = 0.7`, which loading cases 4, 6 and 8 exceed. The code gives no warning and
  does not cap the factor; it only raises an error outside `0 <= M < 1`.

The V-n diagrams do not use the correction.

## Current limitations

Results are **not final**:

- Torque has no arm for wing or fuel weight (as if both act at the shear centre, as their chordwise position is not
  defined), and there is no sweep correction for thrust, so twist is not final.
- The wing box design in `stiffness.py` is a placeholder (two spars only), with its own planform values; it does
  not read `geometry.py` yet.
- The only strength checks are bending stress against yield and spar web shear (`sizing.py`), both with the safety
  factor. There is no buckling analysis yet.
- The weight inputs are inconsistent: OEW plus maximum payload exceeds MTOW.
