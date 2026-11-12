import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

# General

g = 9.80665 # gravitational acceleration
sf = 1.5 # safety factor
af_path = ROOT_DIR.parent/"data"/"airfoil.dat" # path to airfoil data file

# Planform (manual)

b = 0 # wingspan
cr = 1 # root chord
ct = 0 # tip chord
S = 1 # wing area
Lam_le = 0 # leading edge sweep (degrees)
Gam = 0 # dihedral (degrees)
tc_af = 0 # t/c in the airfoil direction
twr = 0 # twist at root (degrees, nose-up positive)
twt = 0 # twist at tip (degrees, nose-up positive)

# Planform (calculated)

lam = ct / cr # taper ratio
A = b**2 / S # aspect ratio
tc_fe = tc_af * np.cos(np.radians(Lam_le)) # t/c in free stream

def chord(y): # find a chord at specific spanwise point y (y = +-b/2 is at tips)
    return cr - 2 * (cr-ct)/b * np.abs(y)

# Weight (manual)

w_oew = 0 # OEW (kg)
w_mpw = 0 # max payload weight (kg)
w_mf = 0 # max fuel weight (kg)
w_mlw = 0 # max landing weight (kg)
w_mtow = 0 # max takeoff weight (kg)

# Weight (calculated)

w_f_mtow = w_mtow - w_oew - w_mpw # fuel at MTOW (not max fuel)

# Engine (manual)

en_n = 1 # number of engines per wing
en_y = 0 # engine spanwise position from centreline (m)
en_mass = 0 # mass of one engine (kg) 
en_T = 0 # thrust of one engine (N)
en_x_cg = 0 # engine cg chordwise position rel. to local LE (m), positive = behind LE
en_z_T = 0 # thrust line vertical position relative to chord line (m), positive = above

# Wing structure (manual)

sp_front_pos = 1 # front spar position as x/c
sp_rear_pos = 1 # rear spar position as x/c

# AL2024-T81 Material Properties (manual)

al_E = 72400000000 # young's modulus (Pa)
al_G = 28000000000 # shear modulus (Pa)
al_v = 0.33 # poisson's ratio 
al_rho = 2780 # density (kg/m^3) 
al_sig_y = 450000000 # yield stress (Pa) 
al_sig_ult = 500000000 # ultimate stress (Pa, midrange value)

# Wing structure & fuel (manual)

w_wing = None        # total wing structural mass, both wings (kg) [WP3 Class II]
fuel_y_start = None  # fuel tank inboard end, from centreline (m)
fuel_y_end = None    # fuel tank outboard end, from centreline (m)

# Aero & speeds (manual)

CLmax_clean = None   # CL_max, flaps up [WP2]
CLmax_to = None      # CL_max, take-off flaps [WP2 HLD]
CLmax_land = None    # CL_max, landing flaps [WP2 HLD]
h_cr = None          # cruise altitude (m)
M_cr = None          # cruise Mach [WP1]
M_C = None           # design cruise Mach (usually = M_cr)
V_C_EAS = None       # design cruise speed, EAS (m/s)

# Distributions (calculated) load per metre span on ONE wing, in kg/m

y_grid = np.linspace(0, b/2, 500)  # fine grid used only for normalising

def wing_mass_dist(y): #wing structural mass per unit span, proportional to local chord
    norm = np.trapezoid(chord(y_grid), y_grid)               # area of half wing
    return (w_wing / 2) * chord(y) / norm

def fuel_mass_dist(y, w_fuel): #fuel mass per unit span (with w_fuel = total fuel in both wings in the loadcase)
    y = np.asarray(y)
    in_tank = (y >= fuel_y_start) & (y <= fuel_y_end)
    yt = np.linspace(fuel_y_start, fuel_y_end, 500)
    norm = np.trapezoid(chord(yt)**2, yt)
    return np.where(in_tank, (w_fuel / 2) * chord(y)**2 / norm, 0.0)