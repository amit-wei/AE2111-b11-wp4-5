import numpy as np
import scipy as sp
import scipy.integrate
import scipy.optimize
from scipy.interpolate import interp1d
import geometry as geo
import aero_data
import stiffness
from vn_diagram import rho0
import matplotlib.pyplot as plt

# incompressible XFLR5 tables; the load functions apply Prandtl-Glauert through aero_data.corrected_data
cl_data, cd_data, cm_data = aero_data.cl_raw, aero_data.cd_raw, aero_data.cm_raw
y_data = cl_data[:,0]

# XFLR5 was run from -4 to 15 deg in 0.5 deg steps, with one value column per angle
xflr_angles = np.arange(-4.0, 15.5, 0.5)

def ang_ind(ang):
    ind = 25 + ang * 6
    return int(round(ind))

def coeff_dist(data, ang):
    """Spanwise coefficients from an XFLR5 table at any angle of attack (deg).

    Between XFLR5 angles: linear interpolation.
    Outside them: linear extrapolation through the first and last angle (reader appendix B.3).
    """
    if xflr_angles[0] <= ang <= xflr_angles[-1]:
        i = min(np.searchsorted(xflr_angles, ang, side="right"), len(xflr_angles) - 1)
        low, high = xflr_angles[i - 1], xflr_angles[i]
    else:
        low, high = xflr_angles[0], xflr_angles[-1]

    frac = (ang - low) / (high - low)
    return data[:, ang_ind(low)] + frac * (data[:, ang_ind(high)] - data[:, ang_ind(low)])

def wing_cl(ang):
    """Incompressible wing lift coefficient at an angle of attack (deg)."""
    c_arr = geo.chord(y_data)
    return np.trapezoid(coeff_dist(cl_data, ang) * c_arr, y_data) / np.trapezoid(c_arr, y_data)

def drag_coeff_dist(ang, data=cd_data):
    """Spanwise CD at an angle (deg). Incompressible unless a corrected CD table is passed."""
    if xflr_angles[0] <= ang <= xflr_angles[-1]:
        return coeff_dist(data, ang)

    # induced drag grows with CL^2; extrapolating it linearly would make it negative
    last = xflr_angles[-1]
    # (the CL ratio is the same with or without the compressibility correction)
    return coeff_dist(data, last) * (wing_cl(ang) / wing_cl(last))**2

def lift_total(ang, h, V):
    """Normal force on both wings (N)."""
    return 2 * np.trapezoid(aero_dist(ang, h, V), y_data)

def find_ang(V, W, n, h):
    # without airspeed there is no aerodynamic load at any angle
    if V == 0:
        return 0.0

    # find weight based on type of loading
    if W == 'MTOW':
        w = geo.w_mtow
    elif W == 'ZFW':
        w = geo.w_zfw
    elif W == 'OEW':
        w = geo.w_oew

    # angle at which lift = weight * load factor (raises an error if there is none in this bracket)
    return scipy.optimize.brentq(lambda ang: lift_total(ang, h, V) - w * n * geo.g, -35.0, 25.0)

def aero_dist(ang, h, V):
    ang_rad = np.radians(ang)
    cl_table, cd_table, _ = aero_data.corrected_data(V, h)
    
    cl_arr = coeff_dist(cl_table, ang)
    cd_arr = drag_coeff_dist(ang, cd_table)
    c_arr = geo.chord(y_data)

    q = rho0 * V**2 / 2  # V is equivalent airspeed, so sea-level density at any altitude

    L_prime = cl_arr * q * c_arr
    D_prime = cd_arr * q * c_arr

    N_prime = L_prime * np.cos(ang_rad) + D_prime * np.sin(ang_rad)

    return N_prime

def inert_dist(ang, weight):
    ang_rad = np.radians(ang)

    if weight == 'MTOW':
        W = geo.wing_mass_dist(abs(y_data)) + geo.fuel_mass_dist(abs(y_data), geo.w_f_mf)
    else:
        W = geo.wing_mass_dist(abs(y_data))

    # weight plus inertia normal to the chord, per unit load factor (shear_moment multiplies by n).
    # No cos(ang): n is the chord-normal aerodynamic force divided by the aircraft weight, as solved
    # in find_ang, so every mass is loaded with n * m * g normal to the chord.
    return geo.g * W

def moment_dist(ang, h, V):
    _, _, cm_table = aero_data.corrected_data(V, h)
    cm_arr = coeff_dist(cm_table, ang)
    c_arr = geo.chord(y_data)

    q = rho0 * V**2 / 2  # V is equivalent airspeed

    M_aero_prime = cm_arr * q * (c_arr**2)

    return M_aero_prime

# Sign convention (reader appendices C and D):
#   V(y) = net upward load outboard of y
#   dM/dy = V, so upward lift gives a negative M, and M = -E I v''

def shear_moment(V, W, T, n, h, y):
    """Shear force and bending moment at the spanwise positions y."""

    # find angle of attack for given flight condition
    ang = find_ang(V, W, n, h)

    # distributed forces, positive upward
    force_dist = aero_dist(ang, h, V) - n * inert_dist(ang, W)

    # integrate on a fine grid, as the XFLR5 stations are too coarse for the moment
    y_fine = np.linspace(y_data[0], y_data[-1], 5001)
    force_fine = np.interp(y_fine, y_data, force_dist)

    # integrate from the tip: shear first, then the moment from that same shear
    # (integrating towards decreasing y flips the sign)
    y_flipped = y_fine[::-1]
    shear_flipped = -scipy.integrate.cumulative_trapezoid(force_fine[::-1], y_flipped, initial=0)
    moment_flipped = scipy.integrate.cumulative_trapezoid(shear_flipped, y_flipped, initial=0)

    shear_interp = interp1d(y_fine, shear_flipped[::-1], kind='linear', bounds_error=False, fill_value="extrapolate")
    moment_interp = interp1d(y_fine, moment_flipped[::-1], kind='linear', bounds_error=False, fill_value="extrapolate")

    # engine point load (downward for positive n), added at y so the step stays sharp
    engine_load = geo.en_mass * geo.g * n
    inboard = np.less_equal(y, geo.en_y)

    shear = shear_interp(y) - engine_load * inboard
    moment = moment_interp(y) + engine_load * (geo.en_y - np.asarray(y)) * inboard

    return shear, moment

def shear_diagram(V, W, T, n, h, y):
    return shear_moment(V, W, T, n, h, y)[0]

def moment_diagram(V, W, T, n, h, y):
    return shear_moment(V, W, T, n, h, y)[1]

# Torque sign convention: positive is nose-up. T(y) = applied nose-up moment outboard of y.
# Torque is taken about the shear centre, assumed at the centroid of the wing box cross-section (reader WP4.1),
# so it depends on the wing box design. geo.en_x_cg is positive aft, geo.en_z_T is positive upward.

def lift_arm(y, design=stiffness.DEFAULT):
    """Distance (m) of the box centroid aft of the quarter chord at the positions y."""
    y = np.asarray(y, dtype=float)
    steps = np.array([stiffness.which_step(yi, design) for yi in y])
    x_c = np.zeros(len(y))
    for k in np.unique(steps):
        # within a step the walls scale with the chord c and the stringer area is fixed, so exactly
        # area = R c + S and x_c area = P c^2 + Q c: two sections give the whole step (much faster than every y)
        inside = steps == k
        ends = [y[inside].min(), y[inside].max()]
        if ends[0] == ends[1]:
            x_c[inside] = stiffness.section_properties(ends[0], design)["x_c"]
            continue
        p = [stiffness.section_properties(yi, design) for yi in ends]
        c_ends = stiffness.chord(np.array(ends))
        area = np.array([q["area"] for q in p])
        moment = np.array([q["x_c"] for q in p]) * area
        R, S = np.polyfit(c_ends, area, 1)
        P, Q = np.polyfit(c_ends, moment / c_ends, 1)
        c = stiffness.chord(y[inside])
        x_c[inside] = c * (P * c + Q) / (R * c + S)
    return x_c - 0.25 * geo.chord(y)

def engine_arms(design=stiffness.DEFAULT):
    """x (positive aft) of the engine cg and z (positive up) of the thrust line from the box centroid (m)."""
    centroid = stiffness.section_properties(geo.en_y, design)
    lower_surface = np.min(stiffness.z_lo) * geo.chord(geo.en_y)  # lowest point of the airfoil, from the chord line
    return geo.en_x_cg - centroid["x_c"], lower_surface + geo.en_z_T - centroid["z_c"]

def torque_diagram(V, W, T, n, h, y, design=stiffness.DEFAULT):

    # find angle of attack for given flight condition
    ang = find_ang(V, W, n, h)

    # distributed torque: aerodynamic pitching moment about the quarter chord (positive Cm is nose-up)
    # plus the normal force at the quarter chord, ahead of the shear centre (an upward force is nose-up)
    y_fine = np.linspace(y_data[0], y_data[-1], 5001)  # fine, as the centroid jumps between design steps
    m_dist = (np.interp(y_fine, y_data, moment_dist(ang, h, V))
              + np.interp(y_fine, y_data, aero_dist(ang, h, V)) * lift_arm(y_fine, design))

    # integrate from the tip (integrating towards decreasing y flips the sign)
    aero_flipped = -scipy.integrate.cumulative_trapezoid(m_dist[::-1], y_fine[::-1], initial=0)
    aero_interp = interp1d(y_fine, aero_flipped[::-1], kind='linear', bounds_error=False, fill_value="extrapolate")

    arm_x, arm_z = engine_arms(design)

    # engine weight acts downward: nose-up if its cg is aft, nose-down if forward
    weight_moment = n * geo.en_mass * geo.g * arm_x

    # thrust acts forward: nose-up if its line is below, nose-down if above
    thrust_moment = -T * arm_z

    # engine moment applies inboard of the engine, added at y so the step stays sharp
    inboard = np.less_equal(y, geo.en_y)

    return aero_interp(y) + (weight_moment + thrust_moment) * inboard

# # test load case
# n = 1.5
# V = 100
# weight = 'OEW'
# thrust = geo.en_T
# h = 100

# # test: does it look good?
# y_list = np.linspace(0, geo.b/2, 100)
# plt.plot(y_list, shear_diagram(V, weight, thrust, n, h, y_list))
# plt.show()
# plt.plot(y_list, moment_diagram(V, weight, thrust, n, h, y_list))
# plt.show()
# plt.plot(y_list, torque_diagram(V, weight, thrust, n, h, y_list))
# plt.show()

# # test: is it 0 at the wingtips?
# y = geo.b/2
# print(shear_diagram(V, weight, thrust, n, h, y))
# print(moment_diagram(V, weight, thrust, n, h, y))
# print(torque_diagram(V, weight, thrust, n, h, y))