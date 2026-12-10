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


def bay_max(f, y0, L):
    """Max of f over [y0, y0 + L], including interpolated end points."""
    inside = f[(geo.y_grid > y0) & (geo.y_grid < y0 + L)]
    ends = np.interp([y0, y0 + L], geo.y_grid, f)
    return max(ends.max(), inside.max(initial=-np.inf))

def last_passing_L(y_start, passes, dL=0.005):
    d = min(r for r in ribs if r > y_start + 1e-9) - y_start  # to next fixed rib
    best = None
    for L in np.append(np.arange(dL, d, dL), d):
        if not passes(L):
            break
        best = L
    if best is None:
        raise ValueError(f"No feasible bay at y = {y_start:.2f} m")
    return best

def max_L_web_buckling(y_start):
    def passes(L):
        V = bay_max(np.abs(case_diagrams[0]), y_start, L)
        T = bay_max(np.abs(case_diagrams[2]), y_start, L)
        return all(
            tau_cr_web(L, h, t) >= target_mos * geo.sf * (k_v*V/web_area + T/(2*A_box*t))
            for h, t in zip(spar_h, spar_t))
    return last_passing_L(y_start, passes)

def max_L_skin_buckling(y_start):
    def passes(L):
        return all(
            sigma_cr_skin(L, b_skin, t) >= target_mos * geo.sf * z / I_xx
                * max(0.0, bay_max(sign * case_diagrams[1], y_start, L))
            for sign, z, t in ((-1, z_top, t_top), (1, z_bot, t_bot)))
    return last_passing_L(y_start, passes)

def max_L_column_buckling(y_start):
    M_y = float(np.interp(y_start, geo.y_grid, case_diagrams[1]))
    if M_y == 0:
        return np.inf

    # Use distance to whichever skin is in compression
    z = z_top if M_y < 0 else z_bot
    sigma_applied = geo.sf * abs(M_y) * z / I_xx

    L = np.sqrt((K_col * (np.pi ** 2) * geo.al_E * I_stringer) / (target_mos * sigma_applied * A_stringer))
    return float(L)

def merge_sliver_ribs(placed_ribs, fixed_ribs, min_pitch=0.03):
    """Remove non-fixed ribs closer than min_pitch [m] to any fixed rib."""
    cleaned = []
    for y in placed_ribs:
        is_fixed = np.any(np.abs(fixed_ribs - y) < 1e-9)
        if is_fixed:
            cleaned.append(y)
        elif np.min(np.abs(fixed_ribs - y)) >= min_pitch:
            cleaned.append(y)
    return np.array(cleaned)

def continuous_design(y, design):
    """One-step copy of the design with the values of the continuous wing box at y.

    The designs model a continuous (tapering) box with steps: each step holds the value needed at the middle of the
    step (see sizing.py). So skin thickness and stringer area are interpolated linearly between the step midpoints
    (constant inboard of the first and outboard of the last midpoint). That gives the step value exactly at each
    midpoint and a thicker box at the inboard end of a step. Spar webs, stringer count and middle spar stay as they
    are in the step: they are not tapered.
    """
    ends = list(design.step_start) + [geo.b / 2]
    mids = [0.5 * (ends[k] + ends[k + 1]) for k in range(len(design.step_start))]
    s = stiffness.which_step(y, design)
    return stiffness.WingBoxDesign(
        name=design.name, step_start=(0,),
        t_front=(design.t_front[s],), t_mid=(design.t_mid[s],), t_rear=(design.t_rear[s],),
        t_top=(float(np.interp(y, mids, design.t_top)),),
        t_bot=(float(np.interp(y, mids, design.t_bot)),),
        n_stringers=(design.n_stringers[s],),
        a_stringer=(float(np.interp(y, mids, design.a_stringer)),),
        x_front=design.x_front, x_mid=design.x_mid, x_rear=design.x_rear)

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
            # continuous wing box at y_start (the steps only model it, see continuous_design)
            cont = continuous_design(y_start, design)
            props = stiffness.section_properties(y_start, cont)

            # Web buckling properties
            spar_h = props["spar_h"]
            spar_t = props["spar_t"]
            A_box = props["box_area"]
            web_area = sum(h * t for h, t in zip(spar_h, spar_t))

            # Skin buckling properties
            t_top = cont.t_top[0]
            t_bot = cont.t_bot[0]
            n_str = cont.n_stringers[0]
            b_skin = (design.x_rear - design.x_front) * geo.chord(y_start) / n_str

            # Bending / column buckling properties
            I_xx = props["ixx"]
            z_top = props["z_top"] - props["z_c"]   # neutral axis to top skin [m]
            z_bot = props["z_c"] - props["z_bot"]   # neutral axis to bottom skin [m]
            A_stringer = cont.a_stringer[0]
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
        placed_ribs = merge_sliver_ribs(placed_ribs, ribs, min_pitch=0.03)
        design_layouts.append(np.array(placed_ribs))

    all_rib_layouts.append(design_layouts)


for i in range(len(design_options)):
    print(f"\n=== {design_options[i].name} ===")
    for case_idx in range(len(all_rib_layouts[i])):
        layout = all_rib_layouts[i][case_idx]
        print(f"  Case {case_idx + 1}: {len(layout)} ribs | y = {np.round(layout, 2)}")



import matplotlib.pyplot as plt

print(plt.get_backend())

sigma_comp_allow = 4.0e8  # Pa - set to your AL2024-T81 compressive allowable

def bay_index_for_y(y_val, rib_positions):
    """Return bay index k such that rib_positions[k] <= y_val < rib_positions[k+1]."""
    idx = np.searchsorted(rib_positions, y_val, side="right") - 1
    return int(np.clip(idx, 0, len(rib_positions) - 2))

for i, design in enumerate(design_options):
    # Pick the governing case (e.g. highest peak |M| across span) and its rib layout
    peak_M_per_case = [np.max(np.abs(all_diagrams[i][c, 1, :])) for c in range(9)]
    crit_case = int(np.argmax(peak_M_per_case))
    case_diagrams = all_diagrams[i][crit_case]
    ribs_layout = all_rib_layouts[i][crit_case]

    mos_web = np.zeros_like(geo.y_grid, dtype=float)
    mos_skin = np.zeros_like(geo.y_grid, dtype=float)
    mos_col = np.zeros_like(geo.y_grid, dtype=float)
    mos_comp = np.zeros_like(geo.y_grid, dtype=float)

    for idx_y, y_val in enumerate(geo.y_grid):
        b_idx = bay_index_for_y(y_val, ribs_layout)
        y0, y1 = ribs_layout[b_idx], ribs_layout[b_idx + 1]
        L_bay = max(y1 - y0, 1e-6)

        step = stiffness.which_step(y_val, design)
        props = stiffness.section_properties(y_val, design)

        spar_h = props["spar_h"]
        spar_t = props["spar_t"]
        A_box = props["box_area"]
        web_area = sum(h * t for h, t in zip(spar_h, spar_t))

        t_top = design.t_top[step]
        t_bot = design.t_bot[step]
        n_str = design.n_stringers[step]
        b_skin = (design.x_rear - design.x_front) * geo.chord(y_val) / n_str

        I_xx = props["ixx"]
        z_top = props["z_top"] - props["z_c"]
        z_bot = props["z_c"] - props["z_bot"]
        A_str = design.a_stringer[step]
        t_str = np.sqrt(A_str / (2 * 10))
        b_str = 10 * t_str
        I_str = (5 / 24) * (b_str ** 3) * t_str

        V_y = abs(float(case_diagrams[0, idx_y]))
        M_y = float(case_diagrams[1, idx_y])
        T_y = abs(float(case_diagrams[2, idx_y]))

        # 1. Web shear buckling MoS (minimum across spars)
        web_mos_list = []
        for h, t in zip(spar_h, spar_t):
            tau_cr = tau_cr_web(L_bay, h, t)
            tau_app = geo.sf * (k_v * V_y / web_area + T_y / (2 * A_box * t))
            web_mos_list.append(tau_cr / tau_app if tau_app > 0 else np.inf)
        mos_web[idx_y] = min(web_mos_list)

        # 2. Skin buckling MoS (whichever skin is in compression)
        if M_y < 0:
            sig_cr = sigma_cr_skin(L_bay, b_skin, t_top)
            sig_app = geo.sf * abs(M_y) * z_top / I_xx
        elif M_y > 0:
            sig_cr = sigma_cr_skin(L_bay, b_skin, t_bot)
            sig_app = geo.sf * abs(M_y) * z_bot / I_xx
        else:
            sig_cr, sig_app = np.inf, 0.0
        mos_skin[idx_y] = sig_cr / sig_app if sig_app > 0 else np.inf

        # 3. Stringer column buckling MoS
        if M_y != 0:
            z_comp = z_top if M_y < 0 else z_bot
            sig_col_app = geo.sf * abs(M_y) * z_comp / I_xx
            sig_col_cr = (K_col * (np.pi ** 2) * geo.al_E * I_str) / ((L_bay ** 2) * A_str)
            mos_col[idx_y] = sig_col_cr / sig_col_app if sig_col_app > 0 else np.inf
        else:
            mos_col[idx_y] = np.inf

        # 4. Compressive strength failure MoS
        max_z = max(z_top, z_bot)
        sig_max_app = geo.sf * abs(M_y) * max_z / I_xx
        mos_comp[idx_y] = sigma_comp_allow / sig_max_app if sig_max_app > 0 else np.inf

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(geo.y_grid, np.clip(mos_web, 0, 10), label="Spar web shear buckling")
    ax.plot(geo.y_grid, np.clip(mos_skin, 0, 10), label="Skin buckling")
    ax.plot(geo.y_grid, np.clip(mos_col, 0, 10), label="Stringer column buckling")
    ax.plot(geo.y_grid, np.clip(mos_comp, 0, 10), label="Compressive strength")
    ax.axhline(1.0, linestyle="--", color="k", linewidth=1.0, label="MoS = 1.0")

    ax.set_title(f"WP5.1(c) Spanwise MoS — {design.name} (Case {crit_case + 1})")
    ax.set_xlabel("Spanwise coordinate y [m]")
    ax.set_ylabel("Margin of Safety [-]")
    ax.set_ylim(0, 10)
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0)
    plt.tight_layout(rect=[0, 0, 0.82, 1])
    plt.savefig(f"mos_design_{i+1}.png", dpi=200, bbox_inches="tight")
    plt.show()