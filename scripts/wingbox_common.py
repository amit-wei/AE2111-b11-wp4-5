import numpy as np
import pandas as pd
import scipy as sp
import geometry as geo
from pathlib import Path

def AoA_col(AoA):
    ang = int(AoA)
    ind = 25 + 3 * ang
    return ind 

cl_data = pd.read_csv(
    "data/CLvsSPAN_wing.csv",
    skiprows=1,
    header=None,
).to_numpy()

cd_data = pd.read_csv(
    "data/CDvsSPAN_wing.csv",
    skiprows=1,
    header=None,
)

cm_data = pd.read_csv(
    "data/CMvsSPAN_wing.csv",
    skiprows=1,
    header=None,
)



print(cl_data[:,0])
print(cl_data[:,1])


# load case
AoA = -4
n = None
V = None
w = None
h = None




def shear_diagram(AoA, n, V, w, h):
    col_ind = AoA_col(AoA)

    y_arr = cl_data[:,0]
    cl_arr = cl_data[:,col_ind]
    c_arr = geo.chord(y_arr)

    print(c_arr)


# def bending_diagram(AoA, n, V, w, h):

# def torsion_diagram(AoA, n, V, w, h):

shear_diagram(AoA, n, V, w, h)
