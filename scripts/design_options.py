"""WP4.3: analyse the three preliminary wing box design options (designs.py) for every loading case.

For each option this prints the box mass, the largest deflection and twist (with the WP4.2 limits) and the
largest bending stresses, and saves the I/J and deflection/twist plots in stiffness_plots/<option>/.
It also saves comparison plots of all options in stiffness_plots/comparison/ and a summary table
design_options_summary.csv next to this script.

The stresses are only a preview of WP5 (no buckling yet); see sizing.py for how the options were sized.
The bending stress is sigma = M z / I at the skin corners, at limit load, at the step midpoints (the steps
model a continuous wing box, see sizing.py). The stress check of the reader is
margin = failure stress / (1.5 x applied stress), so the applied limit stress may be at most
sigma_yield / 1.5 = 300 MPa before buckling (WP5) is even considered.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import deflection as dfl
import designs
import geometry as geo
import main
import sizing
import wingbox_common as wbx

OUT_DIR = geo.ROOT_DIR / "stiffness_plots"
SUMMARY_FILE = geo.ROOT_DIR / "design_options_summary.csv"
SIGMA_ALLOW = geo.al_sig_y / geo.sf  # largest applied limit stress for a margin of 1 on yield (Pa)


def slug(design):
    return re.sub(r"[^a-z0-9]+", "_", design.name.lower()).strip("_")


def load_cases(y):
    """Shear and moment of every loading case on y, and the flight condition for the torque, which depends on the
    wing box design."""
    cases = pd.read_csv(main.CASE_FILE, sep="\t", dtype={"Speed": str})
    out = []
    for case in cases.itertuples(index=False):
        altitude = float(case.Altitude_m)
        n = float(case.Load_Factor_n)
        thrust = float(case.Thrust_kN) * 1000
        speed = main.loading_speed(case.Speed, case.Weight, altitude)
        shear, moment = wbx.shear_moment(speed, case.Weight, thrust, n, altitude, y)
        details = (f"{case.Speed}: {speed:.2f} m/s EAS | {case.Weight} | n={n:+.1f} | h={altitude:.0f} m\n"
                   f"Thrust={thrust / 1000:.2f} kN | Fuel tanks={case.Fuel_Tanks}")
        out.append({"id": int(case.Case_ID), "details": details, "shear": shear, "moment": moment,
                    "flight": (speed, case.Weight, thrust, n, altitude)})
    return out


def analyse(design, y, cases, plots=True):
    """Run every loading case on one design; return the summary row and the per-case results."""
    ixx, j = dfl.section_profiles(y, design)
    folder = OUT_DIR / slug(design)
    if plots:
        dfl.plot_section(y, ixx, j, folder, f"Section properties, option {design.name}")

    results = []
    for case in cases:
        torque = wbx.torque_diagram(*case["flight"], y, design)
        v, theta = dfl.ultimate_deflection(y, case["moment"], torque, ixx, j)
        v_max, twist_max, ok = dfl.check_limits(v, theta)
        mid = sizing.step_midpoints(design, y)  # the steps model a continuous box: bending checked mid-step
        tension, compression = dfl.bending_stress(y[mid], case["moment"][mid], design)
        tau = sizing.web_shear_stress(y, case["shear"], torque, design)
        results.append({"id": case["id"], "v": v, "theta": theta, "v_max": v_max, "twist_max": twist_max,
                        "ok": ok, "sig_t": tension.max(), "sig_c": compression.min(), "tau": tau.max()})
        if plots:
            dfl.plot_deflection(case["id"], f"Option {design.name}\n" + case["details"].split("\n")[0],
                                y, v, theta, folder)

    worst_v = max(results, key=lambda r: r["v_max"])
    worst_t = max(results, key=lambda r: r["twist_max"])
    sig_t = max(r["sig_t"] for r in results)
    sig_c = min(r["sig_c"] for r in results)
    row = {
        "Option": design.name,
        "Box mass, one half wing [kg]": round(dfl.box_mass(design), 1),
        "Max deflection [m]": round(worst_v["v_max"], 3),
        "Deflection / limit [-]": round(worst_v["v_max"] / dfl.max_deflection, 3),
        "Deflection case": worst_v["id"],
        "Max twist [deg]": round(worst_t["twist_max"], 3),
        "Twist / limit [-]": round(worst_t["twist_max"] / dfl.max_twist, 3),
        "Twist case": worst_t["id"],
        "Max tension (limit, mid-step) [MPa]": round(sig_t / 1e6, 1),
        "Max compression (limit, mid-step) [MPa]": round(sig_c / 1e6, 1),
        "Yield margin 450/(1.5 sigma) [-]": round(geo.al_sig_y / (geo.sf * max(sig_t, -sig_c)), 2),
        "Max spar web shear (limit) [MPa]": round(max(r["tau"] for r in results) / 1e6, 1),
        "Shear margin 260/(1.5 tau) [-]": round(sizing.TAU_ALLOW / max(r["tau"] for r in results), 2),
        "Root I_xx [m^4]": float(f"{ixx[0]:.4g}"),
        "Root J [m^4]": float(f"{j[0]:.4g}"),
        "Meets stiffness limits": all(r["ok"] for r in results),
    }
    return row, ixx, j, results


def plot_comparison(y, data, cases):
    folder = OUT_DIR / "comparison"
    folder.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for name, ixx, j, _ in data:
        axes[0].plot(y, ixx, label=name)
        axes[1].plot(y, j, label=name)
    axes[0].set_ylabel(r"$I_{xx}$ [m$^4$]")
    axes[1].set_ylabel(r"$J$ [m$^4$]")
    axes[1].set_xlabel("Spanwise position [m]")
    axes[0].legend()
    figure.suptitle("Section properties of the three design options")
    figure.tight_layout()
    figure.savefig(folder / "section_properties.png", dpi=200)
    plt.close(figure)

    # the critical positive and negative cases: largest deflection of the first option in each direction
    first = data[0][3]
    pos = max(first, key=lambda r: r["v"][-1])["id"]
    neg = min(first, key=lambda r: r["v"][-1])["id"]
    for cid in (pos, neg):
        figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for name, _, _, results in data:
            r = next(r for r in results if r["id"] == cid)
            axes[0].plot(y, r["v"], label=name)
            axes[1].plot(y, np.degrees(r["theta"]), label=name)
        axes[0].set_ylabel("Deflection, ultimate load [m]")
        axes[1].set_ylabel("Twist, ultimate load [deg]")
        axes[1].set_xlabel("Spanwise position [m]")
        axes[0].legend()
        details = next(c["details"] for c in cases if c["id"] == cid).split("\n")[0]
        figure.suptitle(f"Loading case {cid}: {details}\n(limits: {dfl.max_deflection:.2f} m, "
                        f"{dfl.max_twist:.0f} deg)", fontsize=10)
        figure.tight_layout()
        figure.savefig(folder / f"loading_case_{cid}_deflection.png", dpi=200)
        plt.close(figure)


def run(options=designs.OPTIONS, plots=True):
    y = np.linspace(0, geo.b / 2, 1001)
    cases = load_cases(y)
    rows, data = [], []
    for design in options:
        row, ixx, j, results = analyse(design, y, cases, plots)
        rows.append(row)
        data.append((design.name, ixx, j, results))
    table = pd.DataFrame(rows)
    if plots:
        plot_comparison(y, data, cases)
        table.to_csv(SUMMARY_FILE, index=False)
    return table


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    table = run()
    print(table.set_index("Option").T.to_string())
    print(f"\nLimits: deflection {dfl.max_deflection:.3f} m, twist {dfl.max_twist:.0f} deg, "
          f"applied limit stress {SIGMA_ALLOW / 1e6:.0f} MPa (yield / 1.5)")
