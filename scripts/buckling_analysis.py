import numpy as np
import stiffness
import designs
import geometry as geo
from vn_diagram import rho0
from wingbox_common import shear_moment, torque_diagram

# The 3 WP4.3 design options: (STRINGER, THICK_SKIN, MULTI_SPAR)
design_options = designs.OPTIONS

# Mandatory structural rib stations [m] common to all designs
y_fixed_base = np.array([
    0.0,               # wing root
    geo.fuel_y_start,  # 1.5 m - inboard fuel tank baffle
    geo.en_y,          # 4.046 m - engine pylon attachment
    geo.fuel_y_end,    # 10.0 m - outboard fuel tank boundary
    geo.b / 2,         # 11.56 m - wingtip
])


def get_fixed_ribs(design):
    """Sorted permanent rib positions [m] for a design (mandatory stations + thickness/stringer steps)."""
    return np.unique(np.concatenate([y_fixed_base, design.step_start]))


def get_diagrams(design):
    """Return (9, 3, 500) array of [V, M, T] along geo.y_grid for one design option."""
    diagrams = []

    with open(geo.ROOT_DIR / "loading_cases" / "loading_cases.txt") as f:
        for line in f.read().strip().splitlines()[1:]:
            _, speed, weight, _, thrust, n, h = line.split("\t")
            W_kg = geo.w_mtow if weight == "MTOW" else geo.w_zfw
            T, n, h = float(thrust) * 1000, float(n), float(h)

            V_s1 = np.sqrt(2 * W_kg * geo.g / (rho0 * geo.S * geo.CLmax_clean))
            V = {
                "0": 0.0,
                "V_c": geo.V_C_EAS,
                "V_{a, n=-1}": V_s1,
                "V_{a, n=2.5}": V_s1 * np.sqrt(2.5),
                "V_D": geo.V_C_EAS / 0.8 if h == 0 else geo.V_C_EAS * (geo.M_C + 0.05) / geo.M_C,
            }[speed]

            V_dist, M_dist = shear_moment(V, weight, T, n, h, geo.y_grid)
            T_dist = torque_diagram(V, weight, T, n, h, geo.y_grid, design=design)
            diagrams.append([V_dist, M_dist, T_dist])

    return np.array(diagrams)  # shape: (9, 3, 500) -> [case, (V, M, T), y_index]


# Stores per-design data in order (0: STRINGER, 1: THICK_SKIN, 2: MULTI_SPAR).
fixed_ribs = []      # 1D array of mandatory rib y-positions [m]; use fixed_ribs[i].
all_diagrams = []    # (9, 3, 500) load arrays; use all_diagrams[i][case, 0:V/1:M/2:T, y_index].

for d in design_options:
    ribs = get_fixed_ribs(d)
    fixed_ribs.append(ribs)

    diag = get_diagrams(d)
    all_diagrams.append(diag)

#Functions needed for spar web buckling analysis
def get_ks(a, b):
    """Shear buckling coefficient k_s for a hinged rectangular plate (Timoshenko approx. to Bruhn Fig. 16)."""
    ratio = max(a, b) / min(a, b)
    return 5.34 + 4.0 / (ratio ** 2)

def tau_cr_web(a, b, t):
    """Critical shear buckling stress [Pa] for a hinged spar web of rib spacing a, height b, and thickness t."""
    k_s = get_ks(a, b)
    b_eff = min(a, b)
    return (np.pi ** 2 * k_s * geo.al_E) / (12 * (1 - geo.al_v ** 2)) * (t / b_eff) ** 2

#Functions needed for skin buckling analysis
def get_kc(a, b):
    """Exact compressive buckling coefficient k_c for a 4-edge simply supported plate (Bruhn Fig. 17, Curve C solid)."""
    r = a / b
    # The minimizing integer m is always either floor(r) or ceil(r) (with m >= 1)
    m_low = max(1, int(np.floor(r)))
    m_high = m_low + 1
    return min((m_low / r + r / m_low) ** 2, (m_high / r + r / m_high) ** 2)

def sigma_cr_skin(a, b, t):
    """Critical compressive skin buckling stress [Pa] for rib spacing a, stringer pitch b, and skin thickness t."""
    k_c = get_kc(a, b)
    return (np.pi ** 2 * k_c * geo.al_E) / (12 * (1 - geo.al_v ** 2)) * (t / b) ** 2


def max_L_web_buckling(y_start):
    # Find the next fixed rib after y_start
    next_rib = ribs[-1]
    for r in ribs:
        if r > y_start:
            next_rib = r
            break

    # Section properties at y_start
    props = stiffness.section_properties(y_start, design)
    spar_h = props["spar_h"]
    spar_t = props["spar_t"]
    A_box = props["box_area"]
    web_area = sum(h * t for h, t in zip(spar_h, spar_t))

    # Active load diagrams for the current design and case
    V_dist = case_diagrams[0]
    T_dist = case_diagrams[2]
    V_max = abs(np.interp(y_start, geo.y_grid, V_dist))
    T_max = abs(np.interp(y_start, geo.y_grid, T_dist))

    # Walk along y_grid until hitting the next fixed rib or buckling
    for i in range(len(geo.y_grid)):
        y = geo.y_grid[i]
        if y <= y_start:
            continue
        if y >= next_rib:
            return next_rib - y_start

        L = y - y_start

        if abs(V_dist[i]) > V_max:
            V_max = abs(V_dist[i])
        if abs(T_dist[i]) > T_max:
            T_max = abs(T_dist[i])

        for h, t in zip(spar_h, spar_t):
            tau_applied = geo.sf * (k_v * V_max / web_area + T_max / (2 * A_box * t))
            if tau_applied > 0 and tau_cr_web(L, h, t) / tau_applied <= target_mos:
                return L

    return next_rib - y_start

#Variables used by buckling functions
k_v = 1.25         # peak-to-average web shear factor (tau_max = k_v * tau_ave)
target_mos = 1.05  # target Margin of Safety (1.0 or 1.05)

for i in range(len(design_options)):
    design = design_options[i]
    ribs = fixed_ribs[i]

    for case_idx in range(9):
        case_diagrams = all_diagrams[i][case_idx]  # [V_dist, M_dist, T_dist]

        # March from root to tip:
        y = 0.0
        while y < ribs[-1]:
            L_web = max_L_web_buckling(y)
            # L_skin = max_L_skin_buckling(y)
            # L_col  = max_L_column_buckling(y)
            # y += min(L_web, L_skin, L_col)








def max_L_column_buckling(y_start: int) -> float:
    diagrams_arr = np.array(diagrams)  # shape: (9, 3, 500) -> [case, (V, M, T), y_index]
    M_y = float(diagrams_arr[case_idx, 1, y_start])

    sigma_applied = safety_factor * abs(M_y) * abs(z) / I_wingbox
    if sigma_applied <= 0:
        return np.inf

    L = np.sqrt((1.0 * (np.pi ** 2) * E * I_stringer) / (sigma_applied * A_stringer))
    return float(L)
