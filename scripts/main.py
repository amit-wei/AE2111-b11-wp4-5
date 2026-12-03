import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import math
import geometry as geo
import deflection as dfl
import vn_diagram as vn
import wingbox_common as wbx


LOADING_CASE_DIR = Path(__file__).parent / "loading_cases"
CASE_FILE = LOADING_CASE_DIR / "loading_cases.txt"


def loading_speed(speed_name, weight, altitude):    # !! Equivalent airspeeds
    """Return the equivalent airspeed specified by a loading-case speed."""
    weight_mass = vn.weights[weight]
    rho = vn.isa(altitude)[2]
    stall_speed = vn.stall_speed(weight_mass, vn.CLmax_clean, rho=vn.rho0)

    if speed_name == "V_{a, n=-1}":
        return vn.manoeuvre_speed(stall_speed, 1)
    if speed_name == "V_c":
        return vn.V_C
    if speed_name == "V_{a, n=2.5}":
        return vn.manoeuvre_speed(stall_speed, 2.5)
    if speed_name == "V_D":
        return vn.dive_speed(vn.V_C, vn.M_C, altitude)
    if speed_name == "0":
        return 0.0
    raise ValueError(f"Unsupported loading-case speed: {speed_name}")


def plot_diagrams(case_id, details, y, shear, moment, torque):
    """Save the shear, bending-moment, and torque diagrams for one case."""
    figure, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(y, shear)
    axes[0].set_ylabel("Shear [N]")
    axes[1].plot(y, moment)
    axes[1].set_ylabel("Moment [N m]")
    axes[2].plot(y, torque)
    axes[2].set_ylabel("Torque [N m]")
    axes[2].set_xlabel("Spanwise position [m]")
    figure.suptitle(f"Loading case {case_id}\n{details}", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(LOADING_CASE_DIR / f"loading_case_{case_id}_diagrams.png", dpi=200)
    plt.close(figure)


def run_loading_cases():
    LOADING_CASE_DIR.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(CASE_FILE, sep="\t", dtype={"Speed": str})
    y = np.linspace(0, geo.b / 2, 1001)
    ixx, j = dfl.section_profiles(y)
    dfl.plot_section(y, ixx, j)

    shear_list=[]
    moment_list=[]
    torque_list=[]

    for case in cases.itertuples(index=False):
        case_id = int(case.Case_ID)
        altitude = float(case.Altitude_m)
        load_factor = float(case.Load_Factor_n)
        thrust = float(case.Thrust_kN) * 1000
        speed = loading_speed(case.Speed, case.Weight, altitude)
        details = (
            f"{case.Speed}: {speed:.2f} m/s EAS | {case.Weight} | "
            f"n={load_factor:+.1f} | h={altitude:.0f} m\n"
            f"Thrust={thrust / 1000:.2f} kN | Fuel tanks={case.Fuel_Tanks}"
        )

        shear, moment = wbx.shear_moment(
            speed, case.Weight, thrust, load_factor, altitude, y
        )
        torque = wbx.torque_diagram(
            speed, case.Weight, thrust, load_factor, altitude, y
        )
        v, theta = dfl.ultimate_deflection(y, moment, torque, ixx, j)
        v_max, twist_max, ok = dfl.check_limits(v, theta)

        shear_list.append(shear)
        moment_list.append(moment)
        torque_list.append(torque)

        plot_diagrams(case_id, details, y, shear, moment, torque)
        dfl.plot_deflection(case_id, details, y, v, theta)
        print(
            f"Case {case_id}: V={speed:.2f} m/s, "
            f"max deflection={v_max:.4f} m (limit {dfl.max_deflection:.3f}), "
            f"max twist={twist_max:.3f} deg (limit {dfl.max_twist:.0f}), "
            f"{'OK' if ok else 'EXCEEDS LIMIT'}"
        )
    return shear_list, moment_list, torque_list

if __name__ == "__main__":
    run_loading_cases()
