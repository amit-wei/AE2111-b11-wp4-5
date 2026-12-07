from designs import STRINGER, THICK_SKIN, MULTI_SPAR # Wingbox designs
from stiffness import section_properties # Most extreme z-coordinate, I_xx
from wingbox_common import moment_diagram # Moment distribution
from vn_diagram import rho0 # Density calculation
import geometry as geo # General aircraft properties
import numpy as np

# y-coordinates for margin of safety distribution
y_arr = np.linspace(0, geo.b/2, 50)

def moment(case_id):
    case_arr = np.genfromtxt('scripts/loading_cases/loading_cases.txt', dtype=None, delimiter='\t', skip_header=1, encoding='utf-8')

    _, velocity, loading, _, thrust_kn, n, h = case_arr[case_id]
    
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

# We only evaluate at the root (y = 0), because that is the position of maximum normal stress
def applied_stress(case_id, DESIGN):

    # Retrieve section properties
    properties = section_properties(0, DESIGN)
    print(y_arr)

    # From section properties, find extreme z values relative to centroid
    z_top = properties['z_top']
    z_bot = properties['z_bot']
    
    # Find moment
    print(moment(case_id))