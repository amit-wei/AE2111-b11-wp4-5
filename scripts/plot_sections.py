"""Cross-section drawings of the wing box design options (thin-walled idealisation, as used in stiffness.py).

For every option in designs.py one figure, with one cross-section per spanwise step (taken at the start of the
step, where the loads in that step are highest):
  - skins and spar webs as thin lines, the line width proportional to the wall thickness,
  - stringers as point areas: circles whose AREA is the stringer area (radius enlarged by STRINGER_SCALE so they
    stay visible; the scale is the same everywhere, so the circles compare correctly),
  - the airfoil outline and the centroid height of the box.
Every panel uses the same scale (the window of the root section), so the outboard sections are drawn smaller.
Figures are saved in stiffness_plots/<option>/cross_sections.png and stiffness_plots/comparison/cross_sections_root.png.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

import designs
import geometry as geo
import stiffness
from design_options import OUT_DIR, slug

STRINGER_SCALE = 3.0   # circle radius = STRINGER_SCALE * sqrt(A / pi)
LW_PER_MM = 1.2        # line width in points per mm of wall thickness

SKIN_COLOUR = "#1f4e79"
SPAR_COLOUR = "#c0504d"
STRINGER_COLOUR = "#f39c12"


def box_geometry(y, design):
    """Corner points of the box and of every spar, and the stringer positions, at spanwise position y (m)."""
    d = design
    c = stiffness.chord(y)
    s = stiffness.which_step(y, d)
    up = lambda x: np.interp(x, stiffness.x_up, stiffness.z_up) * c
    lo = lambda x: np.interp(x, stiffness.x_lo, stiffness.z_lo) * c
    xf, xr = d.x_front * c, d.x_rear * c
    top_f, top_r, bot_f, bot_r = up(d.x_front), up(d.x_rear), lo(d.x_front), lo(d.x_rear)
    top = lambda x: top_f + (x - xf) / (xr - xf) * (top_r - top_f)   # straight skin lines, as in stiffness.py
    bot = lambda x: bot_f + (x - xf) / (xr - xf) * (bot_r - bot_f)

    spars = [(xf, d.t_front[s], "front"), (xr, d.t_rear[s], "rear")]
    if d.t_mid[s] > 0:
        spars.insert(1, (d.x_mid * c, d.t_mid[s], "middle"))

    n = d.n_stringers[s]
    xs = [xf + (k + 0.5) / n * (xr - xf) for k in range(n)]
    stringers = [(x, top(x)) for x in xs] + [(x, bot(x)) for x in xs]

    return {"c": c, "step": s, "xf": xf, "xr": xr, "top": top, "bot": bot, "spars": spars,
            "stringers": stringers, "a_str": d.a_stringer[s], "t_top": d.t_top[s], "t_bot": d.t_bot[s],
            "z_c": stiffness.section_properties(y, d)["z_c"]}


def draw_section(ax, y, design, airfoil=True):
    g = box_geometry(y, design)
    c = g["c"]
    if airfoil:
        ax.plot(stiffness.x_up * c, stiffness.z_up * c, color="0.75", lw=0.8)
        ax.plot(stiffness.x_lo * c, stiffness.z_lo * c, color="0.75", lw=0.8)

    xf, xr = g["xf"], g["xr"]
    for t, f in ((g["t_top"], g["top"]), (g["t_bot"], g["bot"])):
        ax.plot([xf, xr], [f(xf), f(xr)], color=SKIN_COLOUR, lw=t * 1e3 * LW_PER_MM, solid_capstyle="butt")
    for x, t, _ in g["spars"]:
        ax.plot([x, x], [g["bot"](x), g["top"](x)], color=SPAR_COLOUR, lw=t * 1e3 * LW_PER_MM,
                solid_capstyle="butt")

    r = STRINGER_SCALE * np.sqrt(g["a_str"] / np.pi)
    for x, z in g["stringers"]:
        ax.add_patch(Circle((x, z), r, facecolor=STRINGER_COLOUR, edgecolor="k", lw=0.4, zorder=3))

    # centroid height from stiffness.py; drawn at mid box width (only its height matters for I_xx)
    ax.plot((xf + xr) / 2, g["z_c"], marker="P", color="k", markeredgecolor="w", ms=9, ls="", zorder=4)
    # the same window size (that of the root box) in every panel, so sizes compare across panels and figures
    c0 = stiffness.chord(0.0)
    half_w = (design.x_rear - design.x_front) * c0 / 2 + 0.12 * c0
    half_h = 0.075 * c0
    xm, zm = (xf + xr) / 2, (g["top"](xf) + g["bot"](xf)) / 2
    ax.set_aspect("equal")
    ax.set_xlim(xm - half_w, xm + half_w)
    ax.set_ylim(zm - half_h, zm + half_h)
    ax.set_xlabel("x from leading edge [m]")
    ax.set_ylabel("z [m]")

    spar_txt = ", ".join(f"{name} {t * 1e3:.1f}" for _, t, name in g["spars"])
    ax.set_title(
        f"y = {y:.2f} m (step {g['step'] + 1}), chord {c:.2f} m\n"
        f"skin top {g['t_top'] * 1e3:.1f} / bottom {g['t_bot'] * 1e3:.1f} mm, spars {spar_txt} mm\n"
        f"{len(g['stringers']) // 2} + {len(g['stringers']) // 2} stringers of {g['a_str'] * 1e6:.0f} mm$^2$",
        fontsize=8,
    )


def legend(fig):
    handles = [
        plt.Line2D([], [], color=SKIN_COLOUR, lw=3 * LW_PER_MM, label="skin (line width ∝ thickness)"),
        plt.Line2D([], [], color=SPAR_COLOUR, lw=3 * LW_PER_MM, label="spar web (line width ∝ thickness)"),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor=STRINGER_COLOUR, markeredgecolor="k",
                   label=f"stringer, circle area ∝ stringer area (radius ×{STRINGER_SCALE:g})"),
        plt.Line2D([], [], marker="P", ls="", color="k", markeredgecolor="w", ms=9, label="centroid height"),
        plt.Line2D([], [], color="0.75", label="airfoil"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)


def plot_option(design):
    stations = list(design.step_start)
    fig, axes = plt.subplots(len(stations), 1, figsize=(9, 3.2 * len(stations)))
    for ax, y in zip(np.atleast_1d(axes), stations):
        draw_section(ax, y, design)
    fig.suptitle(f"Option {design.name}: cross-section at the start of each step", fontsize=11)
    legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    folder = OUT_DIR / slug(design)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "cross_sections.png", dpi=200)
    plt.close(fig)


def plot_root_comparison(options):
    fig, axes = plt.subplots(len(options), 1, figsize=(9, 3.4 * len(options)))
    for ax, d in zip(np.atleast_1d(axes), options):
        draw_section(ax, 0.0, d)
        ax.set_title(f"{d.name}\n" + ax.get_title(), fontsize=8)
    fig.suptitle("Root cross-sections of the design options", fontsize=11)
    legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    folder = OUT_DIR / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "cross_sections_root.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for d in designs.OPTIONS:
        plot_option(d)
    plot_root_comparison(designs.OPTIONS)
    print(f"saved cross_sections.png for each option in {OUT_DIR} and comparison/cross_sections_root.png")
