"""
spr_tmm.py — Fast, vectorised Transfer Matrix Method (TMM) for
Kretschmann-configuration SPR sensors (prism / layer stack / analyte).

Computes p-polarised reflectance vs incidence angle, then extracts
the standard SPR metrics used in the literature:
  - resonance angle (theta_res, deg)
  - minimum reflectance (R_min)
  - FWHM of the dip (deg)
  - sensitivity S = d(theta_res)/d(n_analyte)   (deg/RIU)
  - detection accuracy DA = 1/FWHM
  - figure of merit FOM = S/FWHM   (1/RIU)

Usage example at the bottom (python spr_tmm.py).
"""
import numpy as np


def reflectance_p(n_layers, d_layers_nm, wavelength_nm, theta_deg):
    """p-polarised reflectance of a planar multilayer.

    n_layers     : complex refractive indices [prism, layer1, ..., layerN, analyte]
    d_layers_nm  : thicknesses of the N internal layers (nm)
    theta_deg    : array of incidence angles inside the prism (deg)
    """
    n = np.asarray(n_layers, dtype=complex)
    d = np.asarray(d_layers_nm, dtype=float)
    th = np.deg2rad(np.atleast_1d(theta_deg))
    k0 = 2 * np.pi / wavelength_nm

    # n0 sin(theta0) is conserved through the stack
    beta = n[0] * np.sin(th)                       # shape (A,)
    # longitudinal factor n_j cos(theta_j) for every layer, shape (L, A)
    ncos = np.sqrt(n[:, None] ** 2 - beta[None, :] ** 2 + 0j)
    ncos = np.where(np.imag(ncos) < 0, -ncos, ncos)  # decaying branch
    q = ncos / n[:, None] ** 2                       # p-pol admittance

    # characteristic matrix product of the internal layers
    M11 = np.ones_like(beta); M12 = np.zeros_like(beta)
    M21 = np.zeros_like(beta); M22 = np.ones_like(beta)
    for j in range(1, len(n) - 1):
        phi = k0 * d[j - 1] * ncos[j]
        c, s = np.cos(phi), np.sin(phi)
        a11, a12, a21, a22 = c, -1j * s / q[j], -1j * q[j] * s, c
        M11, M12, M21, M22 = (M11 * a11 + M12 * a21, M11 * a12 + M12 * a22,
                              M21 * a11 + M22 * a21, M21 * a12 + M22 * a22)
    q1, qN = q[0], q[-1]
    num = (M11 + M12 * qN) * q1 - (M21 + M22 * qN)
    den = (M11 + M12 * qN) * q1 + (M21 + M22 * qN)
    return np.abs(num / den) ** 2


def dip_metrics(theta_deg, R):
    """Resonance angle, R_min and FWHM (deg) of the SPR dip."""
    i = int(np.argmin(R))
    # parabolic refinement of the minimum
    if 0 < i < len(R) - 1:
        y0, y1, y2 = R[i - 1], R[i], R[i + 1]
        h = theta_deg[1] - theta_deg[0]
        denom = (y0 - 2 * y1 + y2)
        off = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
        th_res = theta_deg[i] + off * h
    else:
        th_res = theta_deg[i]
    Rmin = R[i]
    half = (R[i] + 1.0) / 2.0   # half-depth level (dip measured from R=1 baseline)
    left = np.where(R[:i] > half)[0]
    right = np.where(R[i:] > half)[0]
    if len(left) == 0 or len(right) == 0:
        return th_res, Rmin, np.nan
    l = left[-1]; r = i + right[0]
    tl = np.interp(half, [R[l + 1], R[l]], [theta_deg[l + 1], theta_deg[l]])
    tr = np.interp(half, [R[r - 1], R[r]], [theta_deg[r - 1], theta_deg[r]])
    return th_res, Rmin, tr - tl


def sensor_metrics(prism_n, layers_n, layers_d, wavelength_nm,
                   n_analyte=1.330, dn=0.005,
                   theta=np.linspace(40, 89.9, 20000)):
    """All standard SPR performance metrics for one design."""
    out = {}
    res = []
    for na in (n_analyte, n_analyte + dn):
        R = reflectance_p([prism_n, *layers_n, na], layers_d, wavelength_nm, theta)
        res.append(dip_metrics(theta, R))
    (t0, Rmin0, fw0), (t1, _, _) = res
    S = (t1 - t0) / dn
    out.update(theta_res=t0, R_min=Rmin0, FWHM=fw0, S_deg_per_RIU=S,
               DA=1 / fw0 if fw0 else np.nan, FOM=S / fw0 if fw0 else np.nan)
    return out


if __name__ == "__main__":
    # Optical constants at 633 nm commonly used in Kretschmann-SPR papers
    BK7, AU, AG = 1.5151, 0.1838 + 3.4313j, 0.0562 + 4.2776j
    print("BK7 / Au 50 nm / water:",
          {k: round(v, 3) for k, v in sensor_metrics(BK7, [AU], [50], 633).items()})
