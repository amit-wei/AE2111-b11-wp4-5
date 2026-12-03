
import numpy as np
from pathlib import Path

# airfoil: upper and lower surface, both from leading edge to trailing edge
x, z = np.loadtxt(Path(__file__).parent.parent / "data" / "airfoil.dat", skiprows=1, unpack=True)
le = np.argmin(x)
x_up, z_up = x[:le + 1][::-1], z[:le + 1][::-1]
x_lo, z_lo = x[le:], z[le:]
upper = lambda q: np.interp(q, x_up, z_up)
lower = lambda q: np.interp(q, x_lo, z_lo)

# data
b_span, c_root, taper = 23.1214, 3.9039, 0.3161
e_mod, g_mod = 72.4e9, 28e9
x_front, x_rear = 0.15, 0.60

# design (placeholder): y at start of step [m], t_front, t_rear, t_top, t_bot [mm], stringers per skin, stringer area [mm2]
steps = [(0, 6, 5, 6.27, 5.0, 16, 400),
         (4, 5, 4, 4.54, 3.8, 12, 250),
         (8, 4, 3, 3.00, 2.5, 8, 150)]


def chord(y):
    return c_root * (1 - (1 - taper) * 2 * y / b_span)


def walls_and_stringers(c, t_f, t_r, t_t, t_b, n, curved):
    # skin points between the spars: 2 points = straight skin (trapezoid), 40 points = skin along the airfoil
    xs = np.linspace(x_front, x_rear, 40 if curved else 2)
    top = upper(xs) if curved else upper(np.array([x_front, x_rear]))
    bot = lower(xs) if curved else lower(np.array([x_front, x_rear]))
    # walls as rows [x1, z1, x2, z2, thickness]: the two spars, then the skin pieces
    walls = [[x_front, lower(x_front), x_front, upper(x_front), t_f],
             [x_rear, lower(x_rear), x_rear, upper(x_rear), t_r]]
    for z_skin, t in ((top, t_t), (bot, t_b)):
        for i in range(len(xs) - 1):
            walls.append([xs[i], z_skin[i], xs[i + 1], z_skin[i + 1], t])
    walls = np.array(walls)
    walls[:, :4] *= c
    # stringers: n on top and n on bottom, evenly spread between the spars
    stringers = []
    for k in range(n):
        q = x_front + (k + 0.5) / n * (x_rear - x_front)
        stringers.append([q * c, np.interp(q, xs, top) * c])
        stringers.append([q * c, np.interp(q, xs, bot) * c])
    return walls, np.array(stringers)


def properties(walls, stringers, a):
    x1, z1, x2, z2, t = walls.T
    L = np.hypot(x2 - x1, z2 - z1)
    area = t * L
    xm, zm = (x1 + x2) / 2, (z1 + z2) / 2
    alpha = np.arctan2(z2 - z1, x2 - x1)
    xs, zs = stringers.T
    # centroid
    total = area.sum() + a * len(xs)
    xc = (np.sum(area * xm) + a * xs.sum()) / total
    zc = (np.sum(area * zm) + a * zs.sum()) / total
    # second moments of area and product of inertia (own inertia of each wall + Steiner terms)
    ixx = np.sum(t * L**3 * np.sin(alpha)**2 / 12 + area * (zm - zc)**2) + a * np.sum((zs - zc)**2)
    izz = np.sum(t * L**3 * np.cos(alpha)**2 / 12 + area * (xm - xc)**2) + a * np.sum((xs - xc)**2)
    ixz = np.sum(t * L**3 * np.sin(alpha) * np.cos(alpha) / 12 + area * (xm - xc) * (zm - zc)) \
          + a * np.sum((xs - xc) * (zs - zc))
    return ixx, izz, ixz, L, t


def torsion_constant(L, t, enclosed_area):
    return 4 * enclosed_area**2 / np.sum(L / t)


# airfoil checks
q = np.linspace(0, 1, 2001)
thickness = upper(q) - lower(q)
print(f"max t/c {thickness.max():.4f} at x/c {q[thickness.argmax()]:.3f}")

q = np.linspace(x_front, x_rear, 2001)
area_real = np.trapezoid(upper(q) - lower(q), q)               # in units of c^2
h_f = upper(x_front) - lower(x_front)
h_r = upper(x_rear) - lower(x_rear)
area_trap = 0.5 * (h_f + h_r) * (x_rear - x_front)
print(f"area trapezoid / real airfoil {area_trap / area_real:.4f}   h_f {h_f:.4f} c   h_r {h_r:.4f} c")

# 
for y0, t_f, t_r, t_t, t_b, n, a in steps:
    c = chord(y0)
    t_f, t_r, t_t, t_b, a = t_f / 1e3, t_r / 1e3, t_t / 1e3, t_b / 1e3, a / 1e6    # mm -> m

    # trapezoid (what the program uses) and skins along the real airfoil
    walls, stringers = walls_and_stringers(c, t_f, t_r, t_t, t_b, n, curved=False)
    ixx, izz, ixz, L, t = properties(walls, stringers, a)
    j = torsion_constant(L, t, 0.5 * (L[0] + L[1]) * (x_rear - x_front) * c)

    walls_c, stringers_c = walls_and_stringers(c, t_f, t_r, t_t, t_b, n, curved=True)
    ixx_c, _, _, L_c, t_c = properties(walls_c, stringers_c, a)
    j_c = torsion_constant(L_c, t_c, area_real * c**2)

    # shear deflection / bending deflection of a tip-loaded cantilever: 3 E I / (G A_web L^2)
    a_web = t_f * L[0] + t_r * L[1]
    shear_ratio = 3 * e_mod * ixx / (g_mod * a_web * (b_span / 2)**2)

    # own inertia of a compact stringer compared with its Steiner term
    stringer_ratio = (a**2 / 12) / (a * (L[0] / 2)**2)

    print(f"\nstep from y = {y0} m  (chord {c:.3f} m)")
    print(f"  I_xx {ixx:.4e}   I_zz {izz:.4e}   I_xz {ixz:.3e}   J {j:.4e}")
    print(f"  I_xz / I_xx                     {abs(ixz) / ixx:.3f}")
    print(f"  error of I_xz = 0               {ixz**2 / (ixx * izz) * 100:.2f} %")
    print(f"  real airfoil / trapezoid        I_xx {ixx_c / ixx:.3f}   J {j_c / j:.3f}")
    print(f"  max t/L                         spars {max(t[0] / L[0], t[1] / L[1]):.4f}   skins {max(t[2] / L[2], t[3] / L[3]):.4f}")
    print(f"  shear / bending deflection      {shear_ratio * 100:.2f} %")
    print(f"  stringer own inertia / Steiner  {stringer_ratio:.1e}")
