"""Report figures of the WP4.3 design options section.

Run with the output folder as an optional argument, for example the figures/design folder of the report.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import deflection as dfl
import design_options
import designs
import geometry as geo
import stiffness
import wingbox_common as wbx

OUT_DIR = geo.ROOT_DIR / "report_figures"
CASES = (8, 1, 4)  # critical positive case and the two candidate negative cases
LABELS = ("Option 1", "Option 2", "Option 3")  # numbered as in the report
STYLES = ("-", "--", "-.")


def cross_sections(path, options, labels):
    """Root cross-sections of the given options. Line widths scale with wall thickness, marker areas with stringer
    area."""
    d0 = designs.OPTIONS[0]
    c = stiffness.chord(0.0)
    figure, axes = plt.subplots(len(options), 1, figsize=(7, 0.4 + 1.4 * len(options)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for axis, label, d in zip(axes, labels, options):
        xs = [d.x_front, d.x_rear]
        t_web = [d.t_front[0], d.t_rear[0]]
        if d.t_mid[0] > 0:
            xs.insert(1, d.x_mid)
            t_web.insert(1, d.t_mid[0])
        ends = (d0.x_front, d0.x_rear)
        top_ends = np.interp(ends, stiffness.x_up, stiffness.z_up) * c
        bot_ends = np.interp(ends, stiffness.x_lo, stiffness.z_lo) * c
        top = np.interp(xs, ends, top_ends)
        bot = np.interp(xs, ends, bot_ends)
        x = np.array(xs) * c

        for z_air, x_air in ((stiffness.z_up, stiffness.x_up), (stiffness.z_lo, stiffness.x_lo)):
            axis.plot(x_air * c, z_air * c, color="0.75", lw=0.8)
        for i in range(len(x)):
            axis.plot([x[i], x[i]], [bot[i], top[i]], color="k", lw=0.6 * t_web[i] * 1000)
        axis.plot([x[0], x[-1]], [top[0], top[-1]], color="k", lw=0.6 * d.t_top[0] * 1000)
        axis.plot([x[0], x[-1]], [bot[0], bot[-1]], color="k", lw=0.6 * d.t_bot[0] * 1000)

        n = d.n_stringers[0]
        frac = (np.arange(n) + 0.5) / n
        x_st = x[0] + frac * (x[-1] - x[0])
        for z_ends in (top_ends, bot_ends):
            axis.scatter(x_st, z_ends[0] + frac * (z_ends[1] - z_ends[0]), s=d.a_stringer[0] * 1e6 / 12,
                         color="tab:blue", zorder=3)

        axis.set_title(label, fontsize=10)
        axis.set_aspect("equal")
        axis.set_xlim(0, 0.75 * c)
        axis.set_ylabel("z [m]")
    axes[-1].set_xlabel("Distance aft of the leading edge [m]")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def two_panel(path, y, curves, y_labels):
    figure, axes = plt.subplots(2, 1, figsize=(7, 4.8), sharex=True)
    for label, style, values in zip(LABELS, STYLES, curves):
        for axis, value in zip(axes, values):
            axis.plot(y, value, style, label=label)
    for axis, y_label in zip(axes, y_labels):
        axis.set_ylabel(y_label)
        axis.grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Spanwise position y [m]")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def load_diagrams(out_dir, y, case):
    """Shear, bending moment and torque of one load case. The torque depends slightly on the box centroid;
    option A is used."""
    torque = wbx.torque_diagram(*case["flight"], y, designs.OPTIONS[0])
    figure, axes = plt.subplots(3, 1, figsize=(7, 6.3), sharex=True)
    for axis, values, label in zip(axes, (case["shear"], case["moment"], torque),
                                   ("Shear force S [kN]", "Bending moment M [kNm]", "Torque T [kNm]")):
        axis.plot(y, values / 1000)
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel("Spanwise position y [m]")
    figure.tight_layout()
    figure.savefig(out_dir / f"loading_case_{case['id']}_diagrams.png", dpi=200)
    plt.close(figure)


def run(out_dir=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.linspace(0, geo.b / 2, 1001)
    cases = design_options.load_cases(y)
    data = [design_options.analyse(d, y, cases, plots=False) for d in designs.OPTIONS]

    for case in cases:
        if case["id"] in CASES:
            load_diagrams(out_dir, y, case)
    cross_sections(out_dir / "cross_sections_ab.png", designs.OPTIONS[:2], LABELS[:2])
    cross_sections(out_dir / "cross_sections_c.png", designs.OPTIONS[2:], LABELS[2:])
    two_panel(out_dir / "section_properties.png", y, [(ixx, j) for _, ixx, j, _ in data],
              (r"$I_{xx}$ [m$^4$]", r"$J$ [m$^4$]"))
    for case_id in CASES:
        curves = []
        for _, _, _, results in data:
            r = next(r for r in results if r["id"] == case_id)
            curves.append((r["v"], np.degrees(r["theta"])))
        two_panel(out_dir / f"deflection_twist_lc{case_id}.png", y, curves,
                  ("Deflection v, ultimate [m]", r"Twist $\theta$, ultimate [deg]"))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR)
