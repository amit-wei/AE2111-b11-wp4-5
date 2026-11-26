# computing stiffness section: 
# the wing tip displacement shall not exceed 15 percent of the total span of the wing 
# the wing tip rotation shall not exceed plus minus ten degrees

import numpy as np
from scipy.integrate import cumulative_trapezoid

# planform and material values come from geometry.py,
# the internal wing box layout comes from wingbox_design.py

import geometry as geo
from wingbox_design import BASELINE

# airfoil shape (x/c, z/c), measured from the chord line

def load_airfoil(path):
    """Read a Selig-format file: a name line, then points from the trailing edge
    along the upper surface to the leading edge and back along the lower surface."""
    x, z = np.loadtxt(path, skiprows=1, unpack=True)
    le = np.argmin(x)
    x_af = x[le:]  # lower surface, leading to trailing edge
    z_upper = np.interp(x_af, x[le::-1], z[le::-1])
    return x_af, z_upper, z[le:]


x_af, z_upper, z_lower = load_airfoil(geo.af_path)


# section properties at given y 
def section(y, design=BASELINE):
    c = geo.chord(y)
    x_front, x_rear = design.x_front, design.x_rear

    # spar heights from the airfoil
    h_front = (np.interp(x_front, x_af, z_upper) - np.interp(x_front, x_af, z_lower)) * c
    h_rear = (np.interp(x_rear, x_af, z_upper) - np.interp(x_rear, x_af, z_lower)) * c
    width = (x_rear - x_front) * c

    # corner heights: z of top and bottom skin at the front and rear spar
    zt_f = np.interp(x_front, x_af, z_upper) * c
    zb_f = np.interp(x_front, x_af, z_lower) * c
    zt_r = np.interp(x_rear, x_af, z_upper) * c
    zb_r = np.interp(x_rear, x_af, z_lower) * c

    # four walls
    length = np.array([h_front, h_rear,
                       np.hypot(width, zt_r - zt_f),
                       np.hypot(width, zb_r - zb_f)])
    thick = np.array([design.along_span(t, y) for t in
                      (design.t_front, design.t_rear, design.t_top, design.t_bot)])
    z_mid = np.array([(zt_f + zb_f) / 2, (zt_r + zb_r) / 2,
                      (zt_f + zt_r) / 2, (zb_f + zb_r) / 2])
    sin_a = np.array([1.0, 1.0, (zt_r - zt_f) / length[2], (zb_r - zb_f) / length[3]])
    area_wall = thick * length

    # stringers
    nt, nb = design.stringer_counts(y)
    s_top = (np.arange(nt) + 0.5) / nt if nt > 0 else np.array([])
    s_bot = (np.arange(nb) + 0.5) / nb if nb > 0 else np.array([])
    z_str = np.concatenate([zt_f + s_top * (zt_r - zt_f), zb_f + s_bot * (zb_r - zb_f)])
    a_str = np.full(len(z_str), design.along_span(design.a_stringer, y))

    # centroid and moment of inertia about the horizontal centroidal axis
    z_c = (np.sum(area_wall * z_mid) + np.sum(a_str * z_str)) / (area_wall.sum() + a_str.sum())
    ixx = (np.sum(thick * length**3 * sin_a**2 / 12 + area_wall * (z_mid - z_c)**2)
           + np.sum(a_str * (z_str - z_c)**2))

    # torsional constant of a single cell: J = 4 A^2 / sum(L/t)
    enclosed = 0.5 * (h_front + h_rear) * width
    j = 4 * enclosed**2 / np.sum(length / thick)
    return ixx, j


# along the span
def profiles(design=BASELINE, n=1001):
    y = np.linspace(0, geo.b / 2, n)
    ixx = np.zeros(n)
    j = np.zeros(n)
    for i in range(n):
        ixx[i], j[i] = section(y[i], design)
    return y, ixx, j


def deflection(y, moment, torque, ixx, j):
    # v'' = -M/(E I),  theta' = T/(G J),  clamped at the root
    dvdy = -cumulative_trapezoid(moment / (geo.al_E * ixx), y, initial=0)
    v = cumulative_trapezoid(dvdy, y, initial=0)
    theta = cumulative_trapezoid(torque / (geo.al_G * j), y, initial=0)
    return v, theta



if __name__ == "__main__":
    y, ixx, j = profiles()

    # PLACEHOLDER loads: uniform lift, replace with moment and torque from 4.1
    lift_per_m = 2.5 * geo.w_mtow * geo.g / geo.b
    moment = -lift_per_m * (geo.b / 2 - y) ** 2 / 2
    torque = lift_per_m * 0.15 * geo.chord(y) * (geo.b / 2 - y)

    v, theta = deflection(y, moment, torque, ixx, j)

    print(f"tip deflection: {v[-1]:.3f} m  (limit {0.15 * geo.b:.3f} m)")
    print(f"tip twist     : {np.degrees(theta[-1]):.3f} deg  (limit 10 deg)")
