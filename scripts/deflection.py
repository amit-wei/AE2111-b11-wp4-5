import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
import geometry as geo
import stiffness

# Bending deflection and twist of the wing box (reader WP4.2 and appendix D.2)
# Sign convention: deflection v positive upward, twist positive nose-up, root clamped.

PLOT_DIR = geo.ROOT_DIR / "stiffness_plots"

max_deflection = 0.15 * geo.b  # wing tip displacement limit (m): 15% of the total span
max_twist = 10.0               # wing tip rotation limit (deg), either direction

def section_profiles(y):
    """I_xx and J (m^4) of the wing box at the spanwise positions y (m), from stiffness.section."""
    ixx = np.zeros(len(y))
    j = np.zeros(len(y))
    for i in range(len(y)):
        ixx[i], j[i] = stiffness.section(y[i])
    return ixx, j

def deflection(y, moment, torque, ixx, j):
    """Deflection v (m) and twist theta (rad) along y, from M = -E I v'' and theta' = T / (G J).

    moment, torque, ixx and j are given at the same positions y, starting at the root (y = 0).
    """
    slope = -cumulative_trapezoid(moment / (geo.al_E * ixx), y, initial=0)  # dv/dy, zero at the root
    v = cumulative_trapezoid(slope, y, initial=0)
    theta = cumulative_trapezoid(torque / (geo.al_G * j), y, initial=0)
    return v, theta

def check_limits(v, theta):
    """Largest deflection (m) and twist (deg) anywhere along the span, and whether both are within the limits."""
    v_max = np.max(np.abs(v))
    twist_max = np.degrees(np.max(np.abs(theta)))
    return v_max, twist_max, bool(v_max <= max_deflection and twist_max <= max_twist)

def plot_section(y, ixx, j):
    """Save the spanwise I_xx and J plot."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(y, ixx)
    axes[0].set_ylabel(r"$I_{xx}$ [m$^4$]")
    axes[1].plot(y, j)
    axes[1].set_ylabel(r"$J$ [m$^4$]")
    axes[1].set_xlabel("Spanwise position [m]")
    figure.suptitle("Wing box section properties")
    figure.tight_layout()
    figure.savefig(PLOT_DIR / "section_properties.png", dpi=200)
    plt.close(figure)

def plot_deflection(case_id, details, y, v, theta):
    """Save the deflection and twist plot of one loading case, with the limits."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(y, v)
    axes[0].axhline(max_deflection, color="r", ls="--", lw=0.8, label="limit")
    axes[0].axhline(-max_deflection, color="r", ls="--", lw=0.8)
    axes[0].set_ylabel("Deflection [m]")
    axes[0].legend()
    axes[1].plot(y, np.degrees(theta))
    axes[1].axhline(max_twist, color="r", ls="--", lw=0.8)
    axes[1].axhline(-max_twist, color="r", ls="--", lw=0.8)
    axes[1].set_ylabel("Twist [deg]")
    axes[1].set_xlabel("Spanwise position [m]")
    figure.suptitle(f"Loading case {case_id}\n{details}", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(PLOT_DIR / f"loading_case_{case_id}_deflection.png", dpi=200)
    plt.close(figure)
