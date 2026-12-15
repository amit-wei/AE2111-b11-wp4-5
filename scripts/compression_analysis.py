from designs import OPTIONS # Wingbox designs
from stiffness import section_properties # Most extreme z-coordinate, I_xx
from wingbox_common import moment_diagram # Moment distribution
from vn_diagram import rho0 # Density calculation
from mos_plot import mos_plot # Plotting MoS diagram
import geometry as geo # General aircraft properties
import numpy as np
import matplotlib.pyplot as plt

# Resolution
N = 100

# Failure stress
failure_stress = geo.sigma_yld / geo.sf

# y-coordinates for margin of safety distribution
y_arr = np.linspace(0, geo.b/2, N)
I_xx_arr = np.empty_like(y_arr)
z_arr = np.empty_like(y_arr)

def moment(case_id):
    case_arr = np.genfromtxt('scripts/loading_cases/loading_cases.txt', dtype=None, delimiter='\t', skip_header=1, encoding='utf-8')

    _, velocity, loading, _, thrust_kn, n, h = case_arr[case_id - 1]
    
    # Translate case into something that the moment distribution function understands
    W = {
        'MTOW': geo.w_mtow,
        'ZFW': geo.w_zfw
    }[loading]

    # Yoinked from buckling_analysis.py
    V_s1 = np.sqrt(2 * W * geo.g / (rho0 * geo.S * geo.CLmax_clean))
    V = {
        "0": 0.0,
        "V_c": geo.V_C_EAS,
        "V_{a, n=-1}": V_s1,
        "V_{a, n=2.5}": V_s1 * np.sqrt(2.5),
        "V_D": geo.V_C_EAS / 0.8 if h == 0 else geo.V_C_EAS * (geo.M_C + 0.05) / geo.M_C,
    }[velocity]

    T = 1000 * thrust_kn

    # Find moment distribution using translated load case
    return moment_diagram(V, loading, T, n, h, y_arr)

def applied_stress(case_id, DESIGN):

    # Find moment distribution
    mom_arr = moment(case_id)

    # Retrieve section properties as an array
    for i in range(N):
        # For each point, find y-coordinate
        y = y_arr[i]

        # Find section properties
        properties = section_properties(y, DESIGN)

        # From section properties, find extreme z values relative to centroid
        z_top = properties['z_top'] - properties['z_c']
        z_bot = properties['z_bot'] - properties['z_c']

        # Check if load case is positive or negative loading
        if mom_arr[0] >= 0:
            # Positive loading, bottom z-coordinate in tension
            z = z_bot
        else:
            # Negative loading, top z-coordinate in tension 
            z = z_top

        # From section properties, find I_xx
        I_xx = properties['ixx']

        # Append to corresponding arrays
        I_xx_arr[i] = I_xx
        z_arr[i] = z
    
    # Calculate shit
    applied_stress = mom_arr * z_arr / I_xx_arr

    return applied_stress

def applied_arr(N):
    # Initialize total array
    applied_arr = np.empty((3,N,9))

    # Look at each design option
    for i in range(3):
        DESIGN = OPTIONS[i]

        # For each design, fill total array w/ each load case
        for case_id in range(1,10): 
            applied_arr[i,:,(case_id - 1)] = -applied_stress(case_id, DESIGN)

    return applied_arr

mos_plot(N, applied_arr(N), failure_stress, "scripts/margin_of_safety_plots/compression/mos_compression.eps")