# computing stiffness section: 
# the wing tip displacement shall not exceed 15 percent of the total span of the wing 
# the wing tip rotation shall not exceed plus minus ten degrees

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

# from previous reports: 

b_span = 23.1214      # wingspan 
c_root = 3.9039       # root chord 
taper_ratio = 0.3161  # taper ratio 
t_over_c = 0.12       # SC(2)-0712      

# material from the reader

e_mod = 72.4e9          # modulo de young
g_mod = 28.0e9          # shear modulus 

#desing PLACEHOLDERS U NEED TO CHANGE THIS 

x_front = 0.20          # front spar position in percentage
x_rear = 0.60           # rear spar position also in percentage 

y_pts = [0, b_span / 2]                              # root and tip 
t_front = interp1d(y_pts, [0.006, 0.004])            # front spar thickness 
t_rear = interp1d(y_pts, [0.005, 0.003])             # rear spar thickness 
t_top = interp1d(y_pts, [0.008, 0.003])              # top skin thickness 
t_bot = interp1d(y_pts, [0.006, 0.0025])             # bottom skin thickness 
a_stringer = interp1d(y_pts, [400e-6, 150e-6])       # area of one stringer 

n_pts = [0, 4, 8]                                    # stringer count changes at these y 
n_top = interp1d(n_pts, [16, 12, 8], kind="previous", fill_value="extrapolate")
n_bot = interp1d(n_pts, [16, 12, 8], kind="previous", fill_value="extrapolate")

# airfoil placeholder: symmetric NACA 00xx. Replace by the real SC(2)-0712 file:
#   data = np.genfromtxt("sc20712.dat", skip_header=1) u need to uncomment this 

x_af = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 200)))
z_upper = 5 * t_over_c * (0.2969 * np.sqrt(x_af) - 0.1260 * x_af - 0.3516 * x_af**2
                          + 0.2843 * x_af**3 - 0.1036 * x_af**4)
z_lower = -z_upper


def chord(y):
    return c_root * (1 - (1 - taper_ratio) * 2 * y / b_span)


# section properties at given y 
def section(y):
    c = chord(y)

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
    thick = np.array([float(t_front(y)), float(t_rear(y)), float(t_top(y)), float(t_bot(y))])
    z_mid = np.array([(zt_f + zb_f) / 2, (zt_r + zb_r) / 2,
                      (zt_f + zt_r) / 2, (zb_f + zb_r) / 2])
    sin_a = np.array([1.0, 1.0, (zt_r - zt_f) / length[2], (zb_r - zb_f) / length[3]])
    area_wall = thick * length

    # stringers
    nt, nb = int(n_top(y)), int(n_bot(y))
    s_top = (np.arange(nt) + 0.5) / nt if nt > 0 else np.array([])
    s_bot = (np.arange(nb) + 0.5) / nb if nb > 0 else np.array([])
    z_str = np.concatenate([zt_f + s_top * (zt_r - zt_f), zb_f + s_bot * (zb_r - zb_f)])
    a_str = np.full(len(z_str), float(a_stringer(y)))

    # centroid and moment of inertia about the horizontal centroidal axis
    z_c = (np.sum(area_wall * z_mid) + np.sum(a_str * z_str)) / (area_wall.sum() + a_str.sum())
    ixx = (np.sum(thick * length**3 * sin_a**2 / 12 + area_wall * (z_mid - z_c)**2)
           + np.sum(a_str * (z_str - z_c)**2))

    # torsional constant of a single cell: J = 4 A^2 / sum(L/t)
    enclosed = 0.5 * (h_front + h_rear) * width
    j = 4 * enclosed**2 / np.sum(length / thick)
    return ixx, j


# along the span
def profiles(n=1001):
    y = np.linspace(0, b_span / 2, n)
    ixx = np.zeros(n)
    j = np.zeros(n)
    for i in range(n):
        ixx[i], j[i] = section(y[i])
    return y, ixx, j


def deflection(y, moment, torque, ixx, j):
    # v'' = -M/(E I),  theta' = T/(G J),  clamped at the root
    dvdy = -cumulative_trapezoid(moment / (e_mod * ixx), y, initial=0)
    v = cumulative_trapezoid(dvdy, y, initial=0)
    theta = cumulative_trapezoid(torque / (g_mod * j), y, initial=0)
    return v, theta



if __name__ == "__main__":
    y, ixx, j = profiles()

    # PLACEHOLDER loads: uniform lift, replace with moment and torque from 4.1
    lift_per_m = 2.5 * 31590 * 9.81 / b_span
    moment = -lift_per_m * (b_span / 2 - y) ** 2 / 2
    torque = lift_per_m * 0.15 * chord(y) * (b_span / 2 - y)

    v, theta = deflection(y, moment, torque, ixx, j)

    print(f"tip deflection: {v[-1]:.3f} m  (limit {0.15 * b_span:.3f} m)")
    print(f"tip twist     : {np.degrees(theta[-1]):.3f} deg  (limit 10 deg)")
