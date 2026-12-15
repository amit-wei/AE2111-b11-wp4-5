from dataclasses import replace
import numpy as np
import stiffness
import designs
import geometry as geo
from vn_diagram import rho0
from wingbox_common import shear_moment, torque_diagram
import matplotlib.pyplot as plt

mm = 1e-3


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
    return 0.0 if best is None else best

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

def merge_sliver_ribs(placed_ribs, fixed_ribs, min_pitch=0.20):
    """If a non-fixed rib is closer than min_pitch [m] to the next fixed rib,
    recenter it halfway between the previous rib and that fixed rib."""
    ribs_out = list(placed_ribs)
    for k in range(1, len(ribs_out) - 1):
        y_curr, reason = ribs_out[k]
        y_next, _ = ribs_out[k + 1]
        is_fixed = np.any(np.abs(fixed_ribs - y_curr) < 1e-9)
        next_is_fixed = np.any(np.abs(fixed_ribs - y_next) < 1e-9)
        if (not is_fixed) and next_is_fixed and (y_next - y_curr < min_pitch):
            y_prev, _ = ribs_out[k - 1]
            ribs_out[k] = (0.5 * (y_prev + y_next), reason)
    return ribs_out

def bump_step(tup, step, factor=1.10):
    """Return a copy of a 4-step tuple with entry `step` multiplied by `factor`."""
    vals = list(tup)
    vals[step] *= factor
    return tuple(vals)

def upgrade_design(design, step, reason, factor=1.10):
    """Increase the failing component's dimension in `step` by `factor` (+10% by default)."""
    if "skin" in reason:
        design = replace(
            design,
            t_top=bump_step(design.t_top, step, factor),
            t_bot=bump_step(design.t_bot, step, factor),
        )
    if "web" in reason:
        design = replace(
            design,
            t_front=bump_step(design.t_front, step, factor),
            t_mid=bump_step(design.t_mid, step, factor),
            t_rear=bump_step(design.t_rear, step, factor),
        )
    if "stringer" in reason:
        design = replace(
            design,
            a_stringer=bump_step(design.a_stringer, step, factor),
        )
    return design

#Variables used by buckling functions
k_v = 1.25         # peak-to-average web shear factor (tau_max = k_v * tau_ave)
target_mos = 1.05  # target Margin of Safety (1.0 or 1.05)
K_col = 1.0        # Euler column end-fixity (1.0 = pinned at ribs)

# Stores final rib positions for each design and each load case:
# all_rib_layouts[design_index][case_index] -> 1D array of rib y-positions [m]

min_rib_spacing = 0.45  # [m] minimum allowed rib spacing before thickening (+10%)
all_rib_layouts = []
final_designs = []

for i in range(len(design_options)):
    design = design_options[i]
    ribs = fixed_ribs[i]

    for iteration in range(10):  # safety cap
        prev_design = design
        diagrams = get_diagrams(design)  # recompute torque for updated thicknesses
        design_layouts = []

        for case_idx in range(9):
            case_diagrams = diagrams[case_idx]  # [V_dist, M_dist, T_dist]

            y_start = 0.0
            placed_ribs = [(0.0, "fixed")]

            while y_start < ribs[-1] - 1e-9:
                # 1. Section properties at y_start (recalculated each time `design` is upgraded)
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
                b_str = 10 * t_str
                I_stringer = (5 / 24) * (b_str ** 3) * t_str

                # 2. Call the 3 buckling functions and pick the governing (smallest) L
                candidates = {
                    "web": max_L_web_buckling(y_start),
                    "skin": max_L_skin_buckling(y_start),
                    "stringer": max_L_column_buckling(y_start),
                }
                L_min = min(candidates.values())
                reason = "/".join(k for k, v in candidates.items() if abs(v - L_min) < 1e-9)

                y_next = y_start + L_min

                # Check if we landed on a mandatory fixed rib
                hit_fixed = False
                for r in ribs:
                    if abs(y_next - r) < 1e-9:
                        y_next = r
                        reason = "fixed"
                        hit_fixed = True
                        break

                # 3. If a buckling mode (not a fixed rib) forced L < min_rib_spacing,
                #    thicken that component by 10% in the current step and retry from y_start
                if (not hit_fixed) and (L_min < min_rib_spacing):
                    design = upgrade_design(design, step, reason, factor=1.10)
                    continue

                y_start = y_next
                placed_ribs.append((y_start, reason))

            placed_ribs = merge_sliver_ribs(placed_ribs, ribs)
            design_layouts.append(placed_ribs)

        if design == prev_design:
            print(f"{design.name}: converged in {iteration + 1} pass(es)")
            break

    all_diagrams[i] = diagrams
    all_rib_layouts.append(design_layouts)
    final_designs.append(design)

for i in range(len(design_options)):
    d = final_designs[i]
    print(f"\n=== {d.name} ===")
    print(f"  t_front [mm] : {[round(x * 1e3, 2) for x in d.t_front]}")
    print(f"  t_mid   [mm] : {[round(x * 1e3, 2) for x in d.t_mid]}")
    print(f"  t_rear  [mm] : {[round(x * 1e3, 2) for x in d.t_rear]}")
    print(f"  t_top   [mm] : {[round(x * 1e3, 2) for x in d.t_top]}")
    print(f"  t_bot   [mm] : {[round(x * 1e3, 2) for x in d.t_bot]}")
    print(f"  a_str  [mm^2]: {[round(x * 1e6, 1) for x in d.a_stringer]}")
    for case_idx in range(len(all_rib_layouts[i])):
        layout = all_rib_layouts[i][case_idx]
        ribs_str = ", ".join(f"{y:.2f} ({reason})" for y, reason in layout)
        print(f"  Case {case_idx + 1}: {len(layout)} ribs | {ribs_str}")

def bay_index_for_y(y_val, rib_positions):
    """Return bay index k such that rib_positions[k] <= y_val < rib_positions[k+1]."""
    idx = np.searchsorted(rib_positions, y_val, side="right") - 1
    return int(np.clip(idx, 0, len(rib_positions) - 2))


def plot_buckling_mos(final_designs, all_diagrams, all_rib_layouts, file_output_string="buckling_mos.eps"):
    y_arr = geo.y_grid
    N = len(y_arr)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 8))

    for i, design in enumerate(final_designs):
        mos_web = np.full((N, 9), np.inf)
        mos_skin = np.full((N, 9), np.inf)
        mos_col = np.full((N, 9), np.inf)

        for c in range(9):
            case_diagrams = all_diagrams[i][c]
            ribs_layout = np.array([y for y, _ in all_rib_layouts[i][c]])

            for idx_y, y_val in enumerate(y_arr):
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

                # 1. Spar web shear buckling MoS (minimum across spars)
                web_mos_list = []
                for h, t in zip(spar_h, spar_t):
                    tau_cr = tau_cr_web(L_bay, h, t)
                    tau_app = geo.sf * (k_v * V_y / web_area + T_y / (2 * A_box * t))
                    web_mos_list.append(tau_cr / tau_app if tau_app > 0 else np.inf)
                mos_web[idx_y, c] = min(web_mos_list)

                # 2. Skin buckling MoS (whichever skin is in compression)
                if M_y < 0:
                    sig_cr = sigma_cr_skin(L_bay, b_skin, t_top)
                    sig_app = geo.sf * abs(M_y) * z_top / I_xx
                elif M_y > 0:
                    sig_cr = sigma_cr_skin(L_bay, b_skin, t_bot)
                    sig_app = geo.sf * abs(M_y) * z_bot / I_xx
                else:
                    sig_cr, sig_app = np.inf, 0.0
                mos_skin[idx_y, c] = sig_cr / sig_app if sig_app > 0 else np.inf

                # 3. Stringer column buckling MoS
                if M_y != 0:
                    z_comp = z_top if M_y < 0 else z_bot
                    sig_col_app = geo.sf * abs(M_y) * z_comp / I_xx
                    sig_col_cr = (K_col * (np.pi ** 2) * geo.al_E * I_str) / ((L_bay ** 2) * A_str)
                    mos_col[idx_y, c] = sig_col_cr / sig_col_app if sig_col_app > 0 else np.inf

        # Envelope (minimum MoS across all 9 load cases), ignoring the last tip point
        min_web = np.min(mos_web, axis=1)[:-1]
        min_skin = np.min(mos_skin, axis=1)[:-1]
        min_col = np.min(mos_col, axis=1)[:-1]

        axes[i].plot(y_arr[:-1], min_web, label="Spar web shear buckling")
        axes[i].plot(y_arr[:-1], min_skin, label="Skin buckling")
        axes[i].plot(y_arr[:-1], min_col, label="Stringer column buckling")
        axes[i].set_title(f"{design.name}")
        axes[i].set_xlabel("y-coordinate [m]")
        axes[i].set_ylabel("Margin of Safety [-]")
        axes[i].grid(True, linestyle="--", alpha=0.5)
        axes[i].set_ylim(0, 4)
        axes[i].axhline(1, color="red", label="MoS = 1")

        # Print lowest MoS and location for each buckling mode
        for mode_name, arr in (("web", min_web), ("skin", min_skin), ("column", min_col)):
            min_id = int(np.argmin(arr))
            print(f"For {design.name} ({mode_name}), the lowest MoS is {arr[min_id]:.3f} at y = {y_arr[min_id]:.2f} m")

    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(file_output_string, format="eps", dpi=1000)
    plt.show()


plot_buckling_mos(final_designs, all_diagrams, all_rib_layouts, "buckling_mos.eps")


''' function to print the final designs in a format that can be copy-pasted into designs.py 
var_names = ("STRINGER", "THICK_SKIN", "MULTI_SPAR")

for var_name, d in zip(var_names, final_designs):
    print(f"{var_name} = WingBoxDesign(")
    print(f'    name="{d.name}",')
    print(f"    philosophy={d.philosophy!r},")
    print("    step_start=STEPS,")
    for field in ("t_front", "t_mid", "t_rear", "t_top", "t_bot"):
        vals = ", ".join(
            f"{np.ceil(round(x * 1e3, 6) * 100) / 100:.2f} * mm" if x > 0 else "0"
            for x in getattr(d, field)
        )
        print(f"    {field}=({vals}),")
    print(f"    n_stringers={tuple(d.n_stringers)},")
    a_vals = ", ".join(
        f"{np.ceil(round(x * 1e6, 6) * 10) / 10:.1f} * mm2"
        for x in d.a_stringer
    )
    print(f"    a_stringer=({a_vals}),")
    if any(x > 0 for x in d.t_mid):
        print(f"    x_mid={d.x_mid},")
    print(")\n")
    '''