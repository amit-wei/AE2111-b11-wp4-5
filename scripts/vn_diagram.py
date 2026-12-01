import geometry as geo
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = geo.ROOT_DIR / "vn_diagrams"

# INPUTS 
g = geo.g
rho0 = 1.225
S = geo.S
h_cr = geo.h_cr
MTOW, OEW, MPW, MLW = geo.w_mtow, geo.w_oew, geo.w_mpw, geo.w_mlw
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

def stall_speed(m, CLmax, rho=rho0):
    return np.sqrt((2 * m * g) / (rho * S * CLmax))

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
    clean_pos = (np.concatenate([V1, [V_D, V_D]]), np.concatenate([(V1 / V_S1)**2, [nmax, 0]]))

    V2 = np.linspace(V_S1, 0, 100)
    neg = (np.concatenate([[V_D, V_C], V2]), np.concatenate([[0, -1], -(V2 / V_S1)**2]))

    V_kink = min(V_S0 * np.sqrt(2), V_F)
    V3 = np.linspace(0, V_kink, 100)
    V_end = min(V_F, V_S1 * np.sqrt(2))
    flaps = (np.concatenate([V3, [V_end]]), np.concatenate([(V3 / V_S0)**2, [min(2, (V_kink / V_S0)**2)]]))



    curves = {"clean": clean_pos, "negative": neg, "flaps": flaps}
    corners = {"A": (V_A, nmax), "D": (V_D, nmax), "E": (V_D, 0), "F": (V_C, -1), "H": (V_S1, -1), "Flap": (V_F, 2)}
    return curves, corners

def plot_vn(curves, corners, title, filename):
    plt.figure(figsize=(8, 5))
    for name, (V, n) in curves.items():
        plt.plot(V, n, label=name)
    for name, (V, n) in corners.items():
        plt.plot(V, n, "ko", ms=4)
        plt.annotate(name, (V, n), textcoords="offset points", xytext=(5, 5))
    plt.axhline(0, color="k", lw=0.5)
    plt.xlabel(r"$V_{EAS}$ [m/s]")
    plt.ylabel("n [-]")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    V_F = flap_speed(stall_speed(MTOW, CLmax_to),
                     stall_speed(MLW, CLmax_to),     # approach ≈ TO flaps (assumption)
                     stall_speed(MLW, CLmax_land))
    for h in altitudes:
        for name, m in weights.items():
            curves, corners = vn_envelope(m, h, V_C, M_C, V_F, CLmax_clean, CLmax_land)
            plot_vn(curves, corners, f"{name}, h = {h:.0f} m", OUTPUT_DIR / f"vn_{name}_{h:.0f}.png")