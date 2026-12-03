"""Sizing of design options:
Requirements and checks, with the loads of the loading cases in loading_cases.txt:
  - stiffness (WP4.2, at ultimate load = 1.5 x limit): deflection <= 15% of the span, twist <= 10 deg, anywhere
  - bending (limit load, CS-25 safety factor 1.5 on yield): sigma = M z / I <= sigma_y / 1.5 at the skin corners,
    at the step midpoints
  - spar web shear: tau <= tau_y / 1.5 with tau_y = sigma_y / sqrt(3) (von Mises)
  
Shear and moment do not depend on the box design (the wing mass is the WP3 Class II value), but the torque does: it
is taken about the box centroid, so it is recomputed for every trial design. 
Run this file to print the sized options; their values are copied into designs.py.
"""

from dataclasses import replace

import numpy as np

import deflection as dfl
import geometry as geo
import stiffness
import wingbox_common as wbx

SIGMA_ALLOW = geo.al_sig_y / geo.sf                 # 300 MPa
TAU_ALLOW = geo.al_sig_y / np.sqrt(3) / geo.sf      # 173 MPa

T_SKIN_MIN = 1.6e-3      # m, smallest skin gauge
T_WEB_MIN = 1.6e-3       # m, smallest spar web gauge
A_STRINGER_MIN = 60e-6   # m^2, about an L 20 x 20 x 1.6 mm angle


def web_shear_stress(y, shear, torque, design=stiffness.DEFAULT):
    """Largest spar web shear stress (Pa) at each y."""
    tau = np.zeros(len(y))
    for i in range(len(y)):
        p = stiffness.section_properties(y[i], design)
        h, t = np.array(p["spar_h"]), np.array(p["spar_t"])
        tau_v = abs(shear[i]) / np.sum(h * t)
        tau_t = abs(torque[i]) / (2 * p["box_area"]) / t
        tau[i] = np.max(tau_v + tau_t)
    return tau


def case_torque(design, y, case):
    return wbx.torque_diagram(*case["flight"], y, design)


def _step_masks(design, y):
    starts = list(design.step_start) + [np.inf]
    return [(y >= starts[k]) & (y < starts[k + 1]) for k in range(len(design.step_start))]


def _set(design, field, k, value):
    values = list(getattr(design, field))
    values[k] = value
    return replace(design, **{field: tuple(values)})


def _bending_ok(design, k, y, cases, mask):
    for c in cases:
        t, cmp = dfl.bending_stress(y[mask], c["moment"][mask], design)
        if max(t.max(), -cmp.min()) > SIGMA_ALLOW:
            return False
    return True


def _shear_ok(design, y, cases, mask):
    return all(web_shear_stress(y[mask], c["shear"][mask], case_torque(design, y[mask], c), design).max() <= TAU_ALLOW
               for c in cases)


def step_midpoints(design, y):
    ends = list(design.step_start) + [y[-1]]
    return np.array([np.argmin(np.abs(y - 0.5 * (ends[k] + ends[k + 1]))) for k in range(len(design.step_start))])


def _bisect(ok, lo=0.02, hi=4.0, iterations=40):
    if not ok(hi):
        raise RuntimeError("no feasible size within the search range")
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def _ceil(value, step):
    return np.ceil(value / step - 1e-9) * step


def size(design, y, cases, constant_spars=True):
    """Return the design with every step scaled to the least material that passes the strength checks."""
    d = _size_steps(design, y, cases, webs_free=True)
    if constant_spars:
        for f in ("t_front", "t_mid", "t_rear"):
            values = getattr(d, f)
            used = [v for v in values if v > 0]
            if used:
                d = replace(d, **{f: tuple(max(used) if v > 0 else 0 for v in values)})
        d = _size_steps(replace(design, t_front=d.t_front, t_mid=d.t_mid, t_rear=d.t_rear), y, cases,
                        webs_free=False)
    # the re-sized skins move the centroid and so the torque a little: check the webs again on the whole wing
    if not _shear_ok(d, y, cases, np.ones(len(y), dtype=bool)):
        raise RuntimeError(f"{d.name}: spar webs fail in shear after the final skin sizing")
    return d


def _size_steps(design, y, cases, webs_free):
    d = design
    for k, mask in reversed(list(enumerate(_step_masks(design, y)))):
        base = {f: getattr(design, f)[k] for f in ("t_top", "t_bot", "a_stringer", "t_front", "t_mid", "t_rear")}

        def bending(s):
            out = _set(d, "t_top", k, max(base["t_top"] * s, T_SKIN_MIN))
            out = _set(out, "t_bot", k, max(base["t_bot"] * s, T_SKIN_MIN))
            return _set(out, "a_stringer", k, max(base["a_stringer"] * s, A_STRINGER_MIN))

        def webs(s, start):
            out = _set(start, "t_front", k, max(base["t_front"] * s, T_WEB_MIN))
            out = _set(out, "t_rear", k, max(base["t_rear"] * s, T_WEB_MIN))
            if base["t_mid"] > 0:
                out = _set(out, "t_mid", k, max(base["t_mid"] * s, T_WEB_MIN))
            return out

        # bending, then the webs, then bending again: thinner webs lower I a little, so the skins are re-checked
        mid = np.zeros(len(y), dtype=bool)
        mid[step_midpoints(design, y)[k]] = True

        def mid_bending():
            # the bending material needed at the middle of the step (the steps model a continuous box)
            return bending(_bisect(lambda s: _bending_ok(bending(s), k, y, cases, mid)))

        d = mid_bending()
        if webs_free:
            d = webs(_bisect(lambda s: _shear_ok(webs(s, d), y, cases, mask)), d)
            d = mid_bending()

        # round up to what can be ordered and machined
        for f in ("t_top", "t_bot", "t_front", "t_rear", "t_mid"):
            v = getattr(d, f)[k]
            d = _set(d, f, k, _ceil(v, 0.1e-3) if v > 0 else 0)
        d = _set(d, "a_stringer", k, _ceil(d.a_stringer[k], 10e-6))
    return d


def check(design, y, cases):
    ixx, j = dfl.section_profiles(y, design)
    mid = step_midpoints(design, y)
    u = {"deflection": 0.0, "twist": 0.0, "bending": 0.0, "shear": 0.0}
    for c in cases:
        torque = case_torque(design, y, c)
        v, theta = dfl.ultimate_deflection(y, c["moment"], torque, ixx, j)
        v_max, twist_max, _ = dfl.check_limits(v, theta)
        t, cmp = dfl.bending_stress(y[mid], c["moment"][mid], design)
        u["deflection"] = max(u["deflection"], v_max / dfl.max_deflection)
        u["twist"] = max(u["twist"], twist_max / dfl.max_twist)
        u["bending"] = max(u["bending"], max(t.max(), -cmp.min()) / SIGMA_ALLOW)
        u["shear"] = max(u["shear"], web_shear_stress(y, c["shear"], torque, design).max() / TAU_ALLOW)
    return u


def describe(design):
    f = lambda vals, scale, fmt: ", ".join(fmt.format(v * scale) for v in vals)
    return "\n".join([
        f"{design.name}",
        f"  steps from [m]   : {f(design.step_start, 1, '{:.2f}')}",
        f"  t_front [mm]     : {f(design.t_front, 1e3, '{:.1f}')}",
        f"  t_mid [mm]       : {f(design.t_mid, 1e3, '{:.1f}')}",
        f"  t_rear [mm]      : {f(design.t_rear, 1e3, '{:.1f}')}",
        f"  t_top [mm]       : {f(design.t_top, 1e3, '{:.1f}')}",
        f"  t_bot [mm]       : {f(design.t_bot, 1e3, '{:.1f}')}",
        f"  n_stringers      : {f(design.n_stringers, 1, '{:.0f}')}",
        f"  a_stringer [mm^2]: {f(design.a_stringer, 1e6, '{:.0f}')}",
    ])


if __name__ == "__main__":
    import design_options
    import designs

    y = np.linspace(0, geo.b / 2, 1001)
    cases = design_options.load_cases(y)
    for d in designs.OPTIONS:
        sized = size(d, y, cases)
        u = check(sized, y, cases)
        print(describe(sized))
        print(f"  box mass one half wing: {dfl.box_mass(d):.1f} -> {dfl.box_mass(sized):.1f} kg")
        print("  utilisation: " + ", ".join(f"{k} {v:.2f}" for k, v in u.items()) + "\n")
