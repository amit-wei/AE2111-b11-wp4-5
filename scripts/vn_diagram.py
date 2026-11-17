import geometry as geo
import matplotlib.pyplot as plt
import numpy as np

# INPUTS 
g = geo.g
rho0 = 1.225
S = geo.S
MTOW, OEW, MPW = geo.w_mtow, geo.w_oew, geo.w_mpw
CLmax_clean, CLmax_to, CLmax_land = geo.CLmax_clean, geo.CLmax_to, geo.CLmax_land
V_C, M_C = geo.V_C_EAS, geo.M_C
altitudes = [0, 35000 * 0.3048]
weights = {"OEW": OEW, "MTOW": MTOW, "ZFW": OEW + MPW}

# HELPERS

def isa(h):
    T = 288.15 - 0.0065 * h
    P = 101325 * (T / 288.15) ** (g / (0.0065 * 287.05))
    rho = rho0 * (P / 101325 * (T / 288.15)**(-1))
    a = np.sqrt(1.4 * 287.05 * T)
    return [T, P, rho, a]

def mach_to_eas(M, h):
    T, p, rho, a = isa(h)
    return M * a * np.sqrt(rho / rho0)

def stall_speed(m, CLmax):
    return np.sqrt((2 * m * g) / (rho0 * S * CLmax))

# CS25

def n_max():
    W_lb = MTOW / 0.45359237
    n = 2.1 + 24000 / (W_lb + 10000)
    return min(max(n, 2.5), 3.8)

def n_min(V, V_C, V_D):
    return np.where(V <= V_C, -1.0, -1.0 + (V - V_C) / (V_D - V_C))

def manoeuvre_speed(V_S1, n):
    return V_S1 * np.sqrt(n)

def dive_speed(V_C, M_C, h):
    return min(V_C / 0.8, mach_to_eas(M_C + 0.05, h))

def flap_speed(V_S1_to, V_S1_mlw, V_S0_mlw):
    return max(1.6 * V_S1_to, 1.8 * V_S1_mlw, 1.8 * V_S0_mlw)

# ENVELOPE

def vn_envelope(m, h, V_C, M_C, V_F, CLmax_clean, CLmax_land):
    
    V_S1 = stall_speed(m, CLmax_clean)
    V_S0 = stall_speed(m, CLmax_land)
    nmax = n_max()
    V_A = manoeuvre_speed(V_S1, nmax)
    V_D = dive_speed(V_C, M_C, h)

    V1 = np.linspace(0, V_A, 100)