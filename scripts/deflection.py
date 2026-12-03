import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
import geometry as geo
import stiffness

# Bending deflection and twist of the wing box (reader WP4.2 and appendix D.2)
# Deflection and twist are checked at ultimate load (1.5 x limit load), see ultimate_deflection.
# Sign convention: deflection v positive upward, twist positive nose-up, root clamped.

PLOT_DIR = geo.ROOT_DIR / "stiffness_plots"

max_deflection = 0.15 * geo.b  # wing tip displacement limit (m): 15% of the total span
max_twist = 10.0               # wing tip rotation limit (deg), either direction

def section_profiles(y, design=stiffness.DEFAULT):
    """I_xx and J (m^4) of the wing box at the spanwise positions y (m), from stiffness.section."""
    ixx = np.zeros(len(y))
    j = np.zeros(len(y))
    for i in range(len(y)):
        ixx[i], j[i] = stiffness.section(y[i], design)
    return ixx, j

def box_mass(design=stiffness.DEFAULT, n=1001):
    """Mass (kg) of the wing box of ONE half wing: skins, spar webs and stringers, without ribs or fasteners."""
    y = np.linspace(0, geo.b / 2, n)
    area = [stiffness.section_properties(yi, design)["area"] for yi in y]
    return geo.al_rho * np.trapezoid(area, y)

def bending_stress(y, moment, design=stiffness.DEFAULT):
    """Largest tensile and compressive bending stress (Pa, limit load, no safety factor) along y: sigma = M z / I.

    With M = -E I v'' the strain is -z v'', so sigma = M z / I: a negative moment (upward lift) puts the top skin in compression.
    Returns two arrays (most tensile, most compressive), the compressive one negative.
    """
    tension = np.zeros(len(y))
    compression = np.zeros(len(y))
    for i in range(len(y)):
        p = stiffness.section_properties(y[i], design)
        sig = [moment[i] * (z - p["z_c"]) / p["ixx"] for z in (p["z_top"], p["z_bot"])]
        tension[i], compression[i] = max(sig), min(sig)
    return tension, compression

def deflection(y, moment, torque, ixx, j):
    """Deflection v (m) and twist theta (rad) along y, from M = -E I v'' and theta' = T / (G J).

    moment, torque, ixx and j are given at the same positions y, starting at the root (y = 0).
    """
    slope = -cumulative_trapezoid(moment / (geo.al_E * ixx), y, initial=0)  # dv/dy, zero at the root
    v = cumulative_trapezoid(slope, y, initial=0)
    theta = cumulative_trapezoid(torque / (geo.al_G * j), y, initial=0)
    return v, theta

def ultimate_deflection(y, moment, torque, ixx, j):
    """Deflection v (m) and twist theta (rad) under the ultimate load: the limit moment and torque times the safety
    factor of 1.5 (CS 25.303, reader appendix E), which the stiffness limits are checked against."""
    return deflection(y, geo.sf * np.asarray(moment), geo.sf * np.asarray(torque), ixx, j)

def check_limits(v, theta):
    """Largest deflection (m) and twist (deg) anywhere along the span, and whether both are within the limits."""
    v_max = np.max(np.abs(v))
    twist_max = np.degrees(np.max(np.abs(theta)))
    return v_max, twist_max, bool(v_max <= max_deflection and twist_max <= max_twist)

def plot_section(y, ixx, j, out_dir=PLOT_DIR, title="Wing box section properties"):
    """Save the spanwise I_xx and J plot."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(y, ixx)
    axes[0].set_ylabel(r"$I_{xx}$ [m$^4$]")
    axes[1].plot(y, j)
    axes[1].set_ylabel(r"$J$ [m$^4$]")
    axes[1].set_xlabel("Spanwise position [m]")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(out_dir / "section_properties.png", dpi=200)
    plt.close(figure)

def plot_deflection(case_id, details, y, v, theta, out_dir=PLOT_DIR):
    """Save the deflection and twist plot of one loading case, with the limits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(y, v)
    axes[0].axhline(max_deflection, color="r", ls="--", lw=0.8, label="limit")
    axes[0].axhline(-max_deflection, color="r", ls="--", lw=0.8)
    axes[0].set_ylabel("Deflection, ultimate load [m]")
    axes[0].legend()
    axes[1].plot(y, np.degrees(theta))
    axes[1].axhline(max_twist, color="r", ls="--", lw=0.8)
    axes[1].axhline(-max_twist, color="r", ls="--", lw=0.8)
    axes[1].set_ylabel("Twist, ultimate load [deg]")
    axes[1].set_xlabel("Spanwise position [m]")
    figure.suptitle(f"Loading case {case_id}\n{details}", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(out_dir / f"loading_case_{case_id}_deflection.png", dpi=200)
    plt.close(figure)
