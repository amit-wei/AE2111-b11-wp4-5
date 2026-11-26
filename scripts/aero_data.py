import numpy as np
import pandas as pd
import geometry as geo

# XFLR5 spanwise tables
# one row per spanwise station and, for every angle of attack, three columns: y, coefficient, blank

def read_table(name):
    return pd.read_csv(
        geo.ROOT_DIR.parent / "data" / f"{name}vsSPAN_wing.csv",
        skiprows=1,
        header=None,
        skipinitialspace=True,  # blank spacer columns become NaN, not strings
    ).to_numpy(dtype=float)

def half_wing(table):
    """Keep the y >= 0 half, with the first row interpolated at the centreline.

    The XFLR5 stations straddle y = 0. Keeping a station at negative y would count
    the strip around the centreline twice when the half-wing lift is doubled.
    """
    y = table[:, 0]
    first = np.searchsorted(y, 0.0)  # first station with y >= 0
    if first == 0 and y[0] > 0:
        raise ValueError("need a station at y <= 0 to interpolate the centreline row")
    inner, outer = table[first - 1], table[first]
    frac = (0.0 - y[first - 1]) / (y[first] - y[first - 1])
    root = inner + frac * (outer - inner)
    outboard = table[first:] if y[first] > 0 else table[first + 1:]
    return np.vstack([root, outboard])

def load_raw():
    """Return the CL, CD and CM tables of one half wing, as run in XFLR5 (incompressible)."""
    return tuple(half_wing(read_table(name)) for name in ("CL", "CD", "CM"))

cl_raw, cd_raw, cm_raw = load_raw()
