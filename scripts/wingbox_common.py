import numpy as np
import pandas as pd
import scipy as sp
import geometry as geo
from vn_diagram import isa
import matplotlib.pyplot as plt

def AoA_col(AoA):
    ind = 25 + AoA * 6
    return int(ind)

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

# load case
AoA = 10
n = 1.5
V = 100
w = None
h = 100
fuel = 10000

def shear_diagram(n, V, w, h, AoA, fuel_mass): # use weight at some point because it seems important
    # aerodynamic loading
    col_ind = AoA_col(AoA)
    AoA_rad = np.radians(AoA)

    y_arr = cl_data[:,0]
    cl_arr = cl_data[:,col_ind]
    cd_arr = cd_data[:,col_ind]
    c_arr = geo.chord(y_arr)

    T, p, rho, a = isa(h)
    q = rho * V**2 / 2

    L_prime = cl_arr * q * c_arr
    D_prime = cd_arr * q * c_arr

    N_prime = L_prime * np.cos(AoA_rad) + D_prime * np.sin(AoA_rad)

    # inertial loading
    if fuel_mass:
        W = geo.wing_mass_dist(abs(y_arr)) + geo.fuel_mass_dist(abs(y_arr), fuel_mass)
    else:
        W = geo.wing_mass_dist(abs(y_arr))

    plt.plot(y_arr, N_prime)
    plt.plot(y_arr, N_prime - W * n)


shear_diagram(n, V, w, h, AoA, fuel)
plt.show()
