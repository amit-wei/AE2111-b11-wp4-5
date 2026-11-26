import numpy as np
import pandas as pd
import scipy as sp
import scipy.integrate
from scipy.interpolate import interp1d
import geometry as geo
from vn_diagram import isa
import matplotlib.pyplot as plt

cl_data = pd.read_csv(
    geo.ROOT_DIR.parent / "data" / "CLvsSPAN_wing.csv",
    skiprows=1,
    header=None,
).to_numpy()

cd_data = pd.read_csv(
    geo.ROOT_DIR.parent / "data" / "CDvsSPAN_wing.csv",
    skiprows=1,
    header=None,
).to_numpy()

cm_data = pd.read_csv(
    geo.ROOT_DIR.parent / "data" / "CMvsSPAN_wing.csv",
    skiprows=1,
    header=None,
).to_numpy()

root_ind = np.argmin(np.abs(cl_data[:,0]))

cl_data = cl_data[root_ind:, :]
cd_data = cd_data[root_ind:, :]
cm_data = cm_data[root_ind:, :]
y_data = cl_data[:,0]

def ang_ind(ang):
    ind = 25 + ang * 6
    return int(ind)

def find_ang(V, W, n, h):
    # find weight based on type of loading
    if W == 'MTOW':
        w = geo.w_mtow
    elif W == 'ZFW':
        w = geo.w_zfw
    elif W == 'OEW':
        w = geo.w_oew

    # find minimal integer angle at which lift > weight * load factor
    for ang in range(-4,16,1):
        if 2 * scipy.integrate.cumulative_trapezoid(aero_dist(ang, h, V), y_data)[-1] >= w * n * geo.g:
            break

    return ang

def aero_dist(ang, h, V):
    col_ind = ang_ind(ang)
    ang_rad = np.radians(ang)
    
    cl_arr = cl_data[:,col_ind]
    cd_arr = cd_data[:,col_ind]
    c_arr = geo.chord(y_data)

    T, p, rho, a = isa(h)
    q = rho * V**2 / 2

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

    return geo.g * W * np.cos(ang_rad)

def moment_dist(ang, h, V):
    col_ind = ang_ind(ang)
    cm_arr = cm_data[:, col_ind]
    c_arr = geo.chord(y_data)

    T, p, rho, a = isa(h)
    q = rho * V**2 / 2

    M_aero_prime = cm_arr * q * (c_arr**2)

    return M_aero_prime

def shear_diagram(V, W, T, n, h, y):

    # find angle of attack for given flight condition
    ang = find_ang(V, W, n, h)

    # distributed forces
    force_dist = aero_dist(ang, h, V) - n * inert_dist(ang, W)

    # engine point masses
    engine_step = np.less_equal(y_data, geo.en_y) * geo.en_mass * geo.g * n * np.cos(np.radians(ang))

    # integration
    y_flipped = y_data[::-1]
    force_flipped = force_dist[::-1]
    engine_step_flipped = engine_step[::-1]

    V_flipped = scipy.integrate.cumulative_trapezoid(force_flipped, y_flipped, initial=0)
    V_flipped += engine_step_flipped

    shear = V_flipped[::-1]

    shear_interp = interp1d(y_data, shear, kind='linear', bounds_error=False, fill_value="extrapolate")

    return shear_interp(y)

def moment_diagram(V, W, T, n, h, y): 

    # find angle of attack for given flight condition
    ang = find_ang(V, W, n, h)
    
    # distributed forces
    force_dist = aero_dist(ang, h, V) - n * inert_dist(ang, W)

    # engine point masses
    engine_step = np.less_equal(y_data, geo.en_y) * geo.en_mass * geo.g * n * np.cos(np.radians(ang))

    # integration for shear
    y_flipped = y_data[::-1]
    force_flipped = force_dist[::-1]
    engine_step_flipped = engine_step[::-1]

    V_flipped = scipy.integrate.cumulative_trapezoid(force_flipped, y_flipped, initial=0)
    V_flipped -= engine_step_flipped

    # integration for bending moment
    M_flipped = scipy.integrate.cumulative_trapezoid(V_flipped, y_flipped, initial=0)
    
    moment = M_flipped[::-1]

    moment_interp = interp1d(y_data, moment, kind='linear', bounds_error=False, fill_value="extrapolate")

    return moment_interp(y)

def torque_diagram(V, W, T, n, h, y):

    # find angle of attack for given flight condition
    ang = find_ang(V, W, n, h)
    
    m_dist = - moment_dist(ang, h, V)

    # moment due to engine weight
    W_eng = geo.en_mass * geo.g * n * geo.en_x_cg * np.cos(np.radians(ang))

    # moment due to engine thrust
    T_eng = geo.en_z_T * T

    # moment distribution
    moment_step = np.less_equal(y_data, geo.en_y) * (-T_eng + W_eng)

    # integration
    y_flipped = y_data[::-1]
    m_flipped = m_dist[::-1]
    moment_step_flipped = moment_step[::-1]

    M_flipped = scipy.integrate.cumulative_trapezoid(m_flipped, y_flipped, initial=0)
    M_flipped += moment_step_flipped

    torque = M_flipped[::-1]

    torque_interp = interp1d(y_data, torque, kind='linear', bounds_error=False, fill_value="extrapolate")

    return torque_interp(y)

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