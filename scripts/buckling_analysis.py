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
    V_dist = case_diagrams[0]
    T_dist = case_diagrams[2]
    V_max = abs(np.interp(y_start, geo.y_grid, V_dist))
    T_max = abs(np.interp(y_start, geo.y_grid, T_dist))

    for j in range(len(geo.y_grid)):
        y = geo.y_grid[j]
        if y <= y_start:
            continue

        # Stop if we reached or crossed a fixed rib
        for r in ribs:
            if y_start + 1e-9 < r <= y:
                return r - y_start

        L = y - y_start

        if abs(V_dist[j]) > V_max:
            V_max = abs(V_dist[j])
        if abs(T_dist[j]) > T_max:
            T_max = abs(T_dist[j])

        for h, t in zip(spar_h, spar_t):
            tau_applied = geo.sf * (k_v * V_max / web_area + T_max / (2 * A_box * t))
            if tau_applied > 0 and tau_cr_web(L, h, t) / tau_applied <= target_mos:
                return L

    return ribs[-1] - y_start


def max_L_skin_buckling(y_start):
    M_dist = case_diagrams[1]

    # Negative M puts the top skin in compression; positive M puts the bottom skin in compression
    M_top_max = max(0.0, -float(np.interp(y_start, geo.y_grid, M_dist)))
    M_bot_max = max(0.0,  float(np.interp(y_start, geo.y_grid, M_dist)))

    for j in range(len(geo.y_grid)):
        y = geo.y_grid[j]
        if y <= y_start:
            continue

        # Stop if we reached or crossed a fixed rib
        for r in ribs:
            if y_start + 1e-9 < r <= y:
                return r - y_start

        L = y - y_start

        if -M_dist[j] > M_top_max:
            M_top_max = -M_dist[j]
        if M_dist[j] > M_bot_max:
            M_bot_max = M_dist[j]

        # Check top skin compression
        sigma_top = geo.sf * M_top_max * z_top / I_xx
        if sigma_top > 0 and sigma_cr_skin(L, b_skin, t_top) / sigma_top <= target_mos:
            return L

        # Check bottom skin compression
        sigma_bot = geo.sf * M_bot_max * z_bot / I_xx
        if sigma_bot > 0 and sigma_cr_skin(L, b_skin, t_bot) / sigma_bot <= target_mos:
            return L

    return ribs[-1] - y_start

def max_L_column_buckling(y_start):
    M_y = float(np.interp(y_start, geo.y_grid, case_diagrams[1]))
    if M_y == 0:
        return np.inf

    # Use distance to whichever skin is in compression
    z = z_top if M_y < 0 else z_bot
    sigma_applied = geo.sf * abs(M_y) * z / I_xx

    L = np.sqrt((K_col * (np.pi ** 2) * geo.al_E * I_stringer) / (target_mos * sigma_applied * A_stringer))
    return float(L)

#Variables used by buckling functions
k_v = 1.25         # peak-to-average web shear factor (tau_max = k_v * tau_ave)
target_mos = 1.00  # target Margin of Safety (1.0 or 1.05)
K_col = 1.0        # Euler column end-fixity (1.0 = pinned at ribs)

# Stores final rib positions for each design and each load case:
# all_rib_layouts[design_index][case_index] -> 1D array of rib y-positions [m]
all_rib_layouts = []

for i in range(len(design_options)):
    design = design_options[i]
    ribs = fixed_ribs[i]
    design_layouts = []

    for case_idx in range(9):
        case_diagrams = all_diagrams[i][case_idx]  # [V_dist, M_dist, T_dist]

        y_start = 0.0
        placed_ribs = [0.0]

        while y_start < ribs[-1] - 1e-9:
            # 1. Section properties at y_start (visible to all 3 buckling functions)
            step = stiffness.which_step(y_start, design)
            props = stiffness.section_properties(y_start, design)

            # Web buckling properties
            spar_h = props["spar_h"]
            spar_t = props["spar_t"]
            A_box = props["box_area"]
            web_area = sum(h * t for h, t in zip(spar_h, spar_t))

            # Skin buckling properties
            t_top = design.t_top[step]
            t_bot = design.t_bot[step]
            n_str = design.n_stringers[step]
            b_skin = (design.x_rear - design.x_front) * geo.chord(y_start) / n_str

            # Bending / column buckling properties
            I_xx = props["ixx"]
            z_top = props["z_top"] - props["z_c"]   # neutral axis to top skin [m]
            z_bot = props["z_c"] - props["z_bot"]   # neutral axis to bottom skin [m]
            A_stringer = design.a_stringer[step]
            t_str = np.sqrt(A_stringer / (2 * 10))
            b_str = 10 * t_str  #assume thickness of stringer is 1/10 of its width, so width = 10 * thickness
            I_stringer = (5 / 24) * (b_str ** 3) * t_str

            # 2. Call the 3 buckling functions and pick the governing (smallest) L
            L_web = max_L_web_buckling(y_start)
            L_skin = max_L_skin_buckling(y_start)
            L_col = max_L_column_buckling(y_start)

            y_start = y_start + min(L_web, L_skin, L_col)

            # Snap cleanly if floating-point math lands within 1e-9 of a fixed rib
            for r in ribs:
                if abs(y_start - r) < 1e-9:
                    y_start = r
                    break

            placed_ribs.append(y_start)

        design_layouts.append(np.array(placed_ribs))

    all_rib_layouts.append(design_layouts)


for i in range(len(design_options)):
    print(f"\n=== {design_options[i].name} ===")
    for case_idx in range(len(all_rib_layouts[i])):
        layout = all_rib_layouts[i][case_idx]
        print(f"  Case {case_idx + 1}: {len(layout)} ribs | y = {np.round(layout, 2)}")



'''
def max_L_column_buckling(y: int) -> float:
    M_y = float(case_diagrams[1][y])
    sigma_applied = safety_factor * abs(M_y) * abs(z) / I_wingbox
    if sigma_applied <= 0:
        return np.inf

    L = np.sqrt((1.0 * (np.pi ** 2) * E * I_stringer) / (sigma_applied * A_stringer))
    return float(L)'''