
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
x_mid = 0.40            # middle spar position [x/c] (only used where t_mid is not 0)
x_rear = 0.60           # rear spar position [x/c]

# the wing is split in 3 steps:
step_start = [0, 4, 8]                      # where each step starts 
t_front = [0.006, 0.005, 0.004]             # front spar thickness 
t_mid = [0, 0, 0]                   # middle spar thickness, 0 = no middle spar (one box)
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

    # spars in this step: front and rear, plus the middle one if t_mid is not 0
    xs = [x_front, x_rear]
    ts = [t_front[s], t_rear[s]]
    if t_mid[s] > 0:
        xs.insert(1, x_mid)
        ts.insert(1, t_mid[s])

    # height (z) of the top and bottom skin at the front and rear spar
    top_f = np.interp(x_front, x_up, z_up) * c
    bot_f = np.interp(x_front, x_lo, z_lo) * c
    top_r = np.interp(x_rear, x_up, z_up) * c
    bot_r = np.interp(x_rear, x_lo, z_lo) * c

    # the same for every spar: on the straight skin lines between front and rear
    top = [top_f + (x_ - x_front) / (x_rear - x_front) * (top_r - top_f) for x_ in xs]
    bot = [bot_f + (x_ - x_front) / (x_rear - x_front) * (bot_r - bot_f) for x_ in xs]

    # the walls: first the spars, then the top and bottom skin between neighbouring spars
    length, thick, z_mid, sin_a = [], [], [], []
    for i in range(len(xs)):
        length.append(top[i] - bot[i])
        thick.append(ts[i])
        z_mid.append((top[i] + bot[i]) / 2)
        sin_a.append(1)
    for i in range(len(xs) - 1):
        dx = (xs[i + 1] - xs[i]) * c
        for z_skin, t_skin in ((top, t_top[s]), (bot, t_bot[s])):
            L = np.hypot(dx, z_skin[i + 1] - z_skin[i])
            length.append(L)
            thick.append(t_skin)
            z_mid.append((z_skin[i] + z_skin[i + 1]) / 2)
            sin_a.append((z_skin[i + 1] - z_skin[i]) / L)

    # stringers: n on top, n on bottom, spread evenly between front and rear spar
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
    for i in range(len(length)):
        area_total += thick[i] * length[i]
        moment_area += thick[i] * length[i] * z_mid[i]
    z_c = moment_area / area_total

    # ixx = own inertia of each wall + (area x distance^2), plus the stringers
    ixx = 0
    for i in range(len(length)):
        ixx += thick[i] * length[i] ** 3 * sin_a[i] ** 2 / 12
        ixx += thick[i] * length[i] * (z_mid[i] - z_c) ** 2
    for z in z_str:
        ixx += a_str * (z - z_c) ** 2

    # j
    lt = [length[i] / thick[i] for i in range(len(length))]    # length / thickness of every wall
    if len(xs) == 2:
        # one box: j = 4 A^2 / sum(L/t)
        area = 0.5 * (length[0] + length[1]) * (x_rear - x_front) * c
        j = 4 * area ** 2 / sum(lt)
    else:
        # two boxes. unknowns: shear flow q1, q2 and twist rate th, for a unit torque.
        # walls: 0 front spar, 1 middle spar, 2 rear spar, 3-4 top/bottom of box 1, 5-6 top/bottom of box 2
        a1 = 0.5 * (length[0] + length[1]) * (x_mid - x_front) * c
        a2 = 0.5 * (length[1] + length[2]) * (x_rear - x_mid) * c
        s1 = lt[0] + lt[1] + lt[3] + lt[4]         # all walls of box 1
        s2 = lt[1] + lt[2] + lt[5] + lt[6]         # all walls of box 2
        sm = lt[1]                                 # the wall they share (middle spar)
        matrix = [[s1, -sm, -2 * a1],
                  [-sm, s2, -2 * a2],
                  [2 * a1, 2 * a2, 0]]
        th = np.linalg.solve(matrix, [0, 0, 1])[2]
        j = 1 / th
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