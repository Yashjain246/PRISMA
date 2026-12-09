"""NumPy transfer-matrix method (TMM) for p-polarised light, vectorised over designs and angles.

Port of ``reference/spr_tmm.py`` (characteristic-matrix form, CLAUDE.md B7) with broadcasting:

* ``n``  : (..., M) complex indices [prism, layer_1, ..., layer_N, sample], M = N + 2
* ``d``  : (..., N) thicknesses of the internal layers in nm
* ``theta_deg`` : (..., A) incidence angles in the prism (deg)

returns R with shape (..., A). All maths in complex128 / float64.
"""
from __future__ import annotations

import numpy as np

WAVELENGTH_NM = 633.0


def reflectance(n, d, theta_deg, wavelength_nm: float = WAVELENGTH_NM) -> np.ndarray:
    """p-polarised reflectance |r_p|^2 of prism / N layers / sample."""
    n = np.asarray(n, dtype=np.complex128)
    d = np.asarray(d, dtype=np.float64)
    th = np.deg2rad(np.asarray(theta_deg, dtype=np.float64))
    k0 = 2.0 * np.pi / wavelength_nm
    M = n.shape[-1]
    if d.shape[-1] != M - 2:
        raise ValueError(f"need {M - 2} thicknesses, got {d.shape[-1]}")

    beta = n[..., 0:1] * np.sin(th)  # (..., A), conserved tangential component
    b2 = beta**2

    def qcos(nj):
        """ncos_j (decaying branch) and p-admittance q_j for layer index nj (..., 1)."""
        nc = np.sqrt(nj**2 - b2)
        nc = np.where(nc.imag < 0, -nc, nc)
        # exactly at a layer's critical angle ncos = 0 and s/q = 0/0; 1e-12 gives the correct limit
        nc = np.where(np.abs(nc) < 1e-12, 1e-12 + 0j, nc)
        return nc, nc / nj**2

    nc0, q0 = qcos(n[..., 0:1])
    m11 = np.ones_like(beta)
    m12 = np.zeros_like(beta)
    m21 = np.zeros_like(beta)
    m22 = np.ones_like(beta)
    for j in range(1, M - 1):
        ncj, qj = qcos(n[..., j : j + 1])
        phi = k0 * d[..., j - 1 : j] * ncj
        c, s = np.cos(phi), np.sin(phi)
        a12 = -1j * s / qj
        a21 = -1j * qj * s
        m11, m12, m21, m22 = (
            m11 * c + m12 * a21,
            m11 * a12 + m12 * c,
            m21 * c + m22 * a21,
            m21 * a12 + m22 * c,
        )
    _, qs = qcos(n[..., M - 1 : M])
    a = (m11 + m12 * qs) * q0
    b = m21 + m22 * qs
    r = (a - b) / (a + b)
    return r.real**2 + r.imag**2


def stack(n_prism, layers_n, n_sample) -> np.ndarray:
    """Build the (..., M) index array [prism, layers..., sample] with broadcasting."""
    layers_n = np.asarray(layers_n, dtype=np.complex128)
    n_sample = np.asarray(n_sample, dtype=np.complex128)
    shape = np.broadcast_shapes(layers_n.shape[:-1], n_sample.shape)
    lp = np.broadcast_to(layers_n, shape + layers_n.shape[-1:])
    pr = np.full(shape + (1,), n_prism, dtype=np.complex128)
    return np.concatenate([pr, lp, np.broadcast_to(n_sample, shape)[..., None]], axis=-1)


def critical_angle_deg(n_sample, n_prism) -> np.ndarray:
    """Critical angle (deg) of prism/sample."""
    return np.degrees(np.arcsin(np.real(n_sample) / np.real(n_prism)))
