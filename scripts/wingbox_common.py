import numpy as np
import pandas as pd
import scipy as sp
import scipy.integrate
from scipy.interpolate import interp1d
import geometry as geo
from vn_diagram import isa
import matplotlib.pyplot as plt

cl_data = pd.read_csv(
    "data/CLvsSPAN_wing.csv",
    skiprows=1,
    header=None,
).to_numpy()

cd_data = pd.read_csv(
    "data/CDvsSPAN_wing.csv",
    skiprows=1,
    header=None,
).to_numpy()

cm_data = pd.read_csv(
    "data/CMvsSPAN_wing.csv",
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
        W = geo.wing_mass_dist(abs(y_data)) + geo.fuel_mass_dist(abs(y_data), geo.w_f_mtow)
    else:
        W = geo.wing_mass_dist(abs(y_data))

    return geo.g * W * np.cos(ang_rad)

# load case
n = 1.5
V = 100
weight = 'OEW'
h = 100

def shear_diagram(n, V, weight, h, y):

    # find weight based on type of loading
    if weight == 'MTOW':
        w = geo.w_mtow
    elif weight == 'ZFW':
        w = geo.w_zfw
    elif weight == 'OEW':
        w = geo.w_oew

    # find minimal integer angle at which lift > weight * load factor
    for ang in range(-4,16,1):
        if 2 * scipy.integrate.cumulative_trapezoid(aero_dist(ang, h, V), y_data)[-1] >= w * n * geo.g:
            break
    
    # distributed forces
    force_dist = aero_dist(ang, h, V) - n * inert_dist(ang, weight)

    # engine point masses
    engine_step = np.less_equal(y_data, geo.en_y) * geo.en_mass * geo.g * n * np.cos(np.radians(ang))

    # integration
    y_flipped = y_data[::-1]
    force_flipped = force_dist[::-1]
    engine_step_flipped = engine_step[::-1]

    V_flipped = scipy.integrate.cumulative_trapezoid(force_flipped, y_flipped, initial=0)
    V_flipped += engine_step_flipped

    shear = V_flipped[::-1]

    shear_interp = interp1d(y_data, shear, kind='nearest', bounds_error=False, fill_value="extrapolate")

    return shear_interp(y)

print(shear_diagram(n, V, weight, h, [9, 10, 11]))

# def moment_diagram(n, V, weight, h, y):

