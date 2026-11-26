import numpy as np
import pandas as pd
import geometry as geo
import vn_diagram as vn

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

# Prandtl-Glauert compressibility correction (reader appendix E.2)

def mach_number(V_eas, h):
    """Freestream Mach number at equivalent airspeed V_eas (m/s) and altitude h (m)."""
    return V_eas / vn.mach_to_eas(1.0, h)  # mach_to_eas(1, h) is the EAS of Mach 1

def pg_factor(M):
    if not 0 <= M < 1:
        raise ValueError(f"Prandtl-Glauert needs 0 <= M < 1, got M = {M:.3f}")
    return 1 / np.sqrt(1 - M**2)

def corrected_data(V_eas, h):
    """CL, CD and CM tables corrected to the Mach number of this flight condition.

    Same layout as the raw tables; only the coefficient columns are scaled.
    CL and CM scale with the factor. CD at the same angle scales with its square,
    which keeps induced drag (about CL^2) unchanged at a given CL.
    """
    k = pg_factor(mach_number(V_eas, h))
    tables = []
    for raw, scale in ((cl_raw, k), (cd_raw, k**2), (cm_raw, k)):
        table = raw.copy()
        table[:, 1::3] *= scale  # the other columns hold y and blanks
        tables.append(table)
    return tuple(tables)
