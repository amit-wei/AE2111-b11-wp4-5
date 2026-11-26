
# wing stiffness: ixx(y), j(y), tip deflection and tip twist
# simple version: only numpy (for the airfoil file) and matplotlib (for the plot)


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# data
b_span = 23.1214        # wingspan [m]
c_root = 3.9039         # root chord [m]
taper_ratio = 0.3161
e_mod = 72.4e9          # Young's modulus [Pa]
g_mod = 28.0e9          # shear modulus [Pa]

# design 
x_front = 0.15          # front spar position [x/c]
x_rear = 0.60           # rear spar position [x/c]

# the wing is split in 3 steps:
step_start = [0, 4, 8]                      # where each step starts 
t_front = [0.006, 0.005, 0.004]             # front spar thickness 
t_rear = [0.005, 0.004, 0.003]              # rear spar thickness 
t_top = [0.00627, 0.00454, 0.003]           # top skin thickness 
t_bot = [0.005, 0.0038, 0.0025]             # bottom skin thickness 
n_stringers = [16, 12, 8]                   # stringers on top and bottom skin
a_stringer = [400e-6, 250e-6, 150e-6]       # area of one stringer 

# airfoil from the file 
x, z = np.loadtxt(Path(__file__).parent.parent / "data" / "airfoil.dat", skiprows=1, unpack=True)
le = np.argmin(x)                                  # leading edge = the point with the smallest x
x_up, z_up = x[:le + 1][::-1], z[:le + 1][::-1]    # upper surface, turned around so x increases
x_lo, z_lo = x[le:], z[le:]                        # lower surface

def chord(y):
    return c_root * (1 - (1 - taper_ratio) * 2 * y / b_span)


def which_step(y):
    # returns 0, 1 or 2: the step that y is in
    step = 0
    for i in range(len(step_start)):
        if y >= step_start[i]:
            step = i
    return step


# ixx and j from position
def section(y):
    c = chord(y)
    s = which_step(y)

    # height (z) of the top and bottom skin at the front and rear spar
    top_f = np.interp(x_front, x_up, z_up) * c
    bot_f = np.interp(x_front, x_lo, z_lo) * c
    top_r = np.interp(x_rear, x_up, z_up) * c
    bot_r = np.interp(x_rear, x_lo, z_lo) * c
    width = (x_rear - x_front) * c

    # the 4 walls
    length = [top_f - bot_f, top_r - bot_r,
              np.hypot(width, top_r - top_f), np.hypot(width, bot_r - bot_f)]
    thick = [t_front[s], t_rear[s], t_top[s], t_bot[s]]
    z_mid = [(top_f + bot_f) / 2, (top_r + bot_r) / 2, (top_f + top_r) / 2, (bot_f + bot_r) / 2]
    sin_a = [1, 1, (top_r - top_f) / length[2], (bot_r - bot_f) / length[3]]

    # stringers: n on top, n on bottom, spread evenly between the spars
    n = n_stringers[s]
    z_str = []
    for k in range(n):
        frac = (k + 0.5) / n
        z_str.append(top_f + frac * (top_r - top_f))
        z_str.append(bot_f + frac * (bot_r - bot_f))
    a_str = a_stringer[s]

    # centroid height
    area_total = a_str * len(z_str)
    moment_area = a_str * sum(z_str)
    for i in range(4):
        area_total += thick[i] * length[i]
        moment_area += thick[i] * length[i] * z_mid[i]
    z_c = moment_area / area_total

    # ixx = own inertia of each wall + (area x distance^2), plus the stringers
    ixx = 0
    for i in range(4):
        ixx += thick[i] * length[i] ** 3 * sin_a[i] ** 2 / 12
        ixx += thick[i] * length[i] * (z_mid[i] - z_c) ** 2
    for z in z_str:
        ixx += a_str * (z - z_c) ** 2

    # j of a single closed box: 4 A^2 / sum(L/t)
    area_box = 0.5 * (length[0] + length[1]) * width
    sum_lt = 0
    for i in range(4):
        sum_lt += length[i] / thick[i]
    j = 4 * area_box ** 2 / sum_lt
    return ixx, j


# deflection and twist
def integrate(f, y):
    # running integral of f along y (trapezoid rule), starts at 0 at the root
    out = [0.0]
    for i in range(1, len(y)):
        out.append(out[-1] + 0.5 * (f[i] + f[i - 1]) * (y[i] - y[i - 1]))
    return np.array(out)


if __name__ == "__main__":
    y = np.linspace(0, b_span / 2, 1001)
    ixx = np.zeros(len(y))
    j = np.zeros(len(y))
    for i in range(len(y)):
        ixx[i], j[i] = section(y[i])

    # PLACEHOLDER I NEED TO CHANGE THIS INTO THE ACTUAL EQUATIONS 
    lift_per_m = 2.5 * 31590 * 9.81 / b_span
    moment = -lift_per_m * (b_span / 2 - y) ** 2 / 2
    torque = lift_per_m * 0.15 * chord(y) * (b_span / 2 - y)

    slope = -integrate(moment / (e_mod * ixx), y)   # dv/dy
    v = integrate(slope, y)                         # deflection
    theta = integrate(torque / (g_mod * j), y)      # twist

    print(f"tip deflection: {v[-1]:.3f} m  (limit {0.15 * b_span:.3f} m)")
    print(f"tip twist     : {np.degrees(theta[-1]):.3f} deg  (limit 10 deg)")

    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    ax[0, 0].plot(y, ixx);  ax[0, 0].set_ylabel("I_xx [m^4]")
    ax[0, 1].plot(y, j);    ax[0, 1].set_ylabel("J [m^4]")
    ax[1, 0].plot(y, v);    ax[1, 0].set_ylabel("v [m]")
    ax[1, 1].plot(y, np.degrees(theta)); ax[1, 1].set_ylabel("theta [deg]")
    for a in ax.flat:
        a.set_xlabel("y [m]")
    plt.tight_layout()
    plt.show()