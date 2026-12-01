import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

# General

g = 9.80665 # gravitational acceleration
sf = 1.5 # safety factor (CS 25.303): applied to the final stresses only, e.g. margin = failure stress / (sf * applied stress)
           # loads, deflection and twist stay at limit values
af_path = ROOT_DIR.parent/"data"/"airfoil.dat" # SC(2)-0712 coordinates, Selig format

# Planform (manual)

b = 23.12 # wingspan
cr = 3.904 # root chord
ct = 1.234 # tip chord
S = 59.4 # wing area
Lam_le = 26.72 # leading edge sweep (degrees)
Gam = 2.597 # dihedral (degrees)
tc_af = 0.12 # t/c of the airfoil in af_path, as used in XFLR5
twr = 0 # twist at root (degrees, nose-up positive)
twt = 0 # twist at tip (degrees, nose-up positive)

# Planform (calculated)

lam = ct / cr # taper ratio
A = b**2 / S # aspect ratio
tc_fe = tc_af # t/c in free stream: XFLR5 applies the airfoil to streamwise sections, so no sweep correction

def chord(y): # find a chord at specific spanwise point y (y = +-b/2 is at tips)
    return cr - 2 * (cr-ct)/b * np.abs(y)

# Weight (manual)

w_oew = 22320 # OEW (kg)
w_mpw = 9302 # max payload weight (kg)
w_mf =  6264.97# max fuel weight (kg)
w_mlw = 28675.02 # max landing weight (kg)
w_mtow = 31590 # max takeoff weight (kg)

# Weight (calculated)

w_f_mtow = w_mtow - w_oew - w_mpw # fuel at MTOW (not max fuel)
w_f_mf = w_mf # fuel used in the MTOW load case: max fuel, with payload reduced to stay at MTOW
w_zfw = w_oew + w_mpw # zero fuel weight (kg)

# Engine (manual)

en_n = 1 # number of engines per wing
en_y = 4.046 # engine spanwise position from centreline (m)
en_mass = 1950.447+884.5 # mass of one engine (kg) +mass of nacelle (kg)
en_T = 133450 # thrust of one engine (N), CFM56-5B1 take-off rating (30000 lbf)
en_x_cg = -2.828 # engine cg chordwise position rel. to local LE (m), positive aft (negative = ahead of LE)
en_z_T = -1.05 # thrust line vertical position rel. to wing lower surface (m), positive up (negative = below it)

# Wing structure (manual)
chord_engine=2.9695 #m, chord at engine location
thickness_engine=0.3563 #m, thickness at engine location

sp_front_pos = 0.15 # front spar position as x/c
sp_rear_pos = 0.6 # rear spar position as x/c

c_x = -((sp_front_pos+(sp_rear_pos-sp_front_pos)/2)*chord_engine) # minus the box centroid x behind LE (so en_x_cg + c_x is engine x rel. to centroid) # 0.15 chord + approx half wingbox at engine location 
c_z = -thickness_engine/2 # minus the box centroid height above lower surface (so en_z_T + c_z is thrust z rel. to centroid) - approx half the thickness of the wing at engine location

# AL2024-T81 Material Properties (manual)

al_E = 72400000000 # young's modulus (Pa)
al_G = 28000000000 # shear modulus (Pa)
al_v = 0.33 # poisson's ratio 
al_rho = 2780 # density (kg/m^3) 
al_sig_y = 450000000 # yield stress (Pa) 
al_sig_ult = 500000000 # ultimate stress (Pa, midrange value)

# Wing structure & fuel (manual)

w_wing = 5020.21     # total wing structural mass, both wings (kg) [WP3 Class II]
fuel_y_start = 1.5  # fuel tank inboard end, from centreline (m)
fuel_y_end = 10    # fuel tank outboard end, from centreline (m)

# Aero & speeds (manual)

CLmax_clean = 1.5   # CL_max, flaps up [WP2]
CLmax_to = 1.9      # CL_max, take-off flaps [WP2 HLD]
CLmax_land = 2.4    # CL_max, landing flaps [WP2 HLD]
h_cr = 10668          # cruise altitude (m)
M_cr = 0.77         # cruise Mach [WP1]
M_C = 0.77           # design cruise Mach (usually = M_cr)
V_C_EAS = 127.1        # design cruise speed, EAS (m/s): M_C = 0.77 at h_cr = 10668 m (228.3 m/s TAS); keep in sync with M_C/h_cr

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
