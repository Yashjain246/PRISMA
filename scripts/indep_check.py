"""Independent re-measurement of a design, sharing no physics or metric code with plasmoforge.

Reflectance comes from the third-party ``tmm`` package (S. Byrnes, ``tmm.coh_tmm``); the dip analysis is
a brute-force scan written here from the metric definitions:
  * coarse scan theta_c .. 89.9 deg at 0.004 deg, then a 0.0002 deg scan around the deepest minimum;
  * FWHM at h = (R_min + 1)/2 with linearly interpolated crossings;
  * valid = theta_c(own sample) + 0.05 < theta_res < 85, R_min <= 0.1, both half-level crossings found,
    no other local minimum with depth > 50 % of the main dip (healthy and diseased curves).
Only material indices / monolayer thicknesses are read from plasmoforge (input data, not code under test).
"""
from __future__ import annotations

import math

import numpy as np
import tmm

LAM = 633.0
COARSE = 0.004
FINE = 0.0002


def _R(nlist, dlist, th_deg):
    return np.array([tmm.coh_tmm("p", nlist, dlist, math.radians(t), LAM)["R"] for t in th_deg])


def dip(n_layers, d_layers, n_prism, n_s, rmin_rule=True):
    """Metrics of one curve. n_layers/d_layers: internal layers (complex index, nm)."""
    nlist = [n_prism, *n_layers, n_s]
    dlist = [np.inf, *d_layers, np.inf]
    tc = math.degrees(math.asin(n_s / n_prism)) if n_s < n_prism else float("nan")
    out = dict(theta_c=tc, theta_res=np.nan, R_min=np.nan, fwhm=np.nan, depth2_ratio=np.nan, valid=False, why="")
    if not np.isfinite(tc):
        out["why"] = "no critical angle"
        return out
    th = np.arange(tc + 1e-6, 89.9, COARSE)
    R = _R(nlist, dlist, th)
    i = int(np.argmin(R))
    # local minima on the coarse grid (for the second-dip rule)
    loc = np.where((R[1:-1] < R[:-2]) & (R[1:-1] <= R[2:]))[0] + 1
    lo, hi = th[max(i - 3, 0)], th[min(i + 3, len(th) - 1)]
    thf = np.arange(lo, hi, FINE)
    Rf = _R(nlist, dlist, thf)
    j = int(np.argmin(Rf))
    t0, r0 = thf[j], Rf[j]
    # widen the fine window until both half-level crossings are inside
    h = (r0 + 1) / 2
    left, right = None, None
    span = max(hi - lo, 0.02)
    for _ in range(8):
        a, b = t0 - span, t0 + span
        a = max(a, tc + 1e-6)
        b = min(b, 89.9)
        thf = np.arange(a, b, FINE)
        Rf = _R(nlist, dlist, thf)
        j = int(np.argmin(Rf))
        t0, r0 = thf[j], Rf[j]
        h = (r0 + 1) / 2
        L = np.where(Rf[:j] >= h)[0]
        Rr = np.where(Rf[j:] >= h)[0]
        if len(L) and len(Rr):
            k = L[-1]
            left = thf[k] + (h - Rf[k]) * (thf[k + 1] - thf[k]) / (Rf[k + 1] - Rf[k])
            k = j + Rr[0]
            right = thf[k - 1] + (h - Rf[k - 1]) * (thf[k] - thf[k - 1]) / (Rf[k] - Rf[k - 1])
            break
        if a <= tc + 1e-6 and b >= 89.9:
            break
        span *= 2
    # exact minimum: bounded scalar minimisation of tmm's R(theta) around the fine-grid minimum
    from scipy.optimize import minimize_scalar
    f = lambda t: tmm.coh_tmm("p", nlist, dlist, math.radians(t), LAM)["R"]
    res = minimize_scalar(f, bounds=(t0 - FINE, t0 + FINE), method="bounded", options=dict(xatol=1e-8))
    if res.fun < r0:
        t0, r0 = float(res.x), float(res.fun)
    out.update(theta_res=float(t0), R_min=float(r0))
    if left is not None:
        out["fwhm"] = float(right - left)
    others = [m for m in loc if abs(th[m] - t0) > max(3 * (out["fwhm"] if left is not None else 0.05), 0.05)]
    d1 = 1 - r0
    d2 = max([1 - R[m] for m in others], default=0.0)
    out["depth2_ratio"] = d2 / d1 if d1 > 0 else np.inf
    why = []
    if not (tc + 0.05 < t0 < 85):
        why.append("dip position")
    if rmin_rule and r0 > 0.1:
        why.append("R_min>0.1")
    if left is None:
        why.append("no FWHM")
    if out["depth2_ratio"] > 0.5:
        why.append("second dip")
    out["valid"] = not why
    out["why"] = ",".join(why)
    return out


def measure(cfg_name: str, d_buffer: float, d_metal: float, d_top: float, n_h: float, n_d: float) -> dict:
    """Independent metrics for a design given by config name (e.g. 'MgF2/Ag/BSA') and thicknesses in nm."""
    from plasmoforge.configs import by_name
    from plasmoforge.materials import load_materials

    mats = load_materials()
    c = by_name(cfg_name)
    nl = [mats[c.buffer].n, mats[c.metal].n, mats[c.top].n]
    dl = [d_buffer, d_metal, d_top]
    npr = mats["BK7"].n.real
    H = dip(nl, dl, npr, n_h)
    D = dip(nl, dl, npr, n_d, rmin_rule=False)  # spec: R_min <= 0.1 applies to the healthy curve
    S = (D["theta_res"] - H["theta_res"]) / (n_d - n_h) if n_d != n_h else np.nan
    return dict(theta_res=H["theta_res"], R_min=H["R_min"], fwhm=H["fwhm"], theta_res_d=D["theta_res"],
                R_min_d=D["R_min"], fwhm_d=D["fwhm"],
                S=S, FoM=S / H["fwhm"] if H["fwhm"] else np.nan, valid=bool(H["valid"] and D["valid"]),
                why=("H:" + H["why"] if H["why"] else "") + (" D:" + D["why"] if D["why"] else ""),
                depth2_ratio=H["depth2_ratio"])
