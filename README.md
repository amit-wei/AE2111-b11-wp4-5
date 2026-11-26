# AE2111-I Group B11: wing box analysis (WP4)

Loads, stiffness and V-n diagrams for the preliminary wing box design.

## Setup

Needs [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
```

If you manage your own virtual environment, install `numpy`, `scipy`, `pandas` and `matplotlib`.

## Running

| Command | What it does |
|---|---|
| `uv run python scripts/main.py` | Runs every loading case, prints tip deflection and twist, and saves shear, moment and torque plots as `scripts/loading_case_<id>_diagrams.png` |
| `uv run python scripts/vn_diagram.py` | Shows the six V-n diagrams one by one and saves them in `scripts/` |
| `uv run python scripts/stiffness2.py` | Stiffness check on its own, with simplified placeholder loads |
| `uv run python -m unittest discover tests -v` | Runs the tests |

## Files

| File | Contents |
|---|---|
| `scripts/geometry.py` | Shared inputs: planform, weights, engine, spar positions, material, speeds |
| `scripts/wingbox_design.py` | Internal wing box layout, one `WingBoxDesign` object per design |
| `scripts/wingbox_common.py` | Aerodynamic and inertial loads; shear, moment and torque |
| `scripts/stiffness2.py` | I and J along the span; deflection and twist |
| `scripts/vn_diagram.py` | ISA atmosphere and CS-25 manoeuvre envelope |
| `scripts/main.py` | Connects the modules and runs the loading cases |
| `scripts/loading cases` | Tab-separated list of loading cases |
| `data/*vsSPAN_wing.csv` | XFLR5 spanwise CL, CD and CM, -4 to 15 deg in 0.5 deg steps |
| `data/airfoil.dat` | SC(2)-0712 coordinates (Selig format) |

Change shared values in `geometry.py`, not inside the other scripts.

## Conventions

- SI units. `y` is the spanwise position, from 0 at the centreline to `b/2` at the tip.
- Speeds are equivalent airspeeds, so aerodynamic loads use sea-level density.
- Shear is the net **upward** load outboard of `y`, with `dM/dy = V`. Upward lift gives a **negative** moment, and `M = -E I v''`.
- Deflection is positive upward. Torque and twist are positive **nose-up**.
- The torque code treats `en_x_cg` as positive **aft** and `en_z_T` as positive **upward**, so both are negative
  (engine ahead of and below the wing). The comments next to them in `geometry.py` currently say the opposite.
- The angle of attack is solved so that lift equals `n W`. Outside the XFLR5 range, lift and moment are
  extrapolated linearly (reader appendix B.3) and drag scales with CL².

## Current limitations

Results are **not final**:

- Torque has no shear-centre arms for lift, weight or engine loads, and no sweep correction for thrust.
- The XFLR5 CM data needs checking, so twist is unreliable.
- The wing box sizes in `wingbox_design.py` are placeholders, with two spars only.
- `main.py` runs only the baseline design.
- The 1.5 safety factor is not applied.
- The weight inputs are inconsistent: OEW plus maximum payload exceeds MTOW.
