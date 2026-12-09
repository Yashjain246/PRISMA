"""Differentiable dip metrics on the fine grid (Phase 4.1-4.2).

Window finder (4.1): the NumPy 3-stage zoom (:func:`sprint.metrics_np.measure_batch`) run without
gradient, so the fine windows are *identical* to the exact metrics' windows. It runs in parallel
worker processes. Fine grids are constants for TensorFlow (no gradient through the window choice).

Two metric variants (4.2), both differentiable w.r.t. the reflectance values and hence the thicknesses:

* **(I) interpolation**: grid-minimum index and half-level crossing indices are chosen without
  gradient; θ_res and R_min come from the parabolic vertex of the 3 points around the minimum,
  FWHM from linearly interpolated half-level crossings. Same formulas as the exact metrics.
* **(S) soft**: softmin-weighted θ_res and R_min (temperature τ × dip depth), soft FWHM =
  step × Σ sigmoid((h − R_i)/(κ × depth)).
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from joblib import Parallel, delayed

from .metrics_np import measure_batch
from .settings import physics
from .tmm_tf import build_stack, reflectance, reflectance_xla

F64 = tf.float64


# --------------------------------------------------------------------------- 4.1 window finder
@dataclass
class Windows:
    """Fine windows and auxiliary info for B designs (all NumPy, no gradient)."""

    lo_h: np.ndarray
    hi_h: np.ndarray
    lo_d: np.ndarray
    hi_d: np.ndarray
    theta2: np.ndarray      # angle of the deepest other minimum of the healthy curve (nan if none)
    theta_c: np.ndarray     # healthy critical angle
    theta_c_d: np.ndarray
    found: np.ndarray       # both dips found (windows meaningful)
    exact: dict             # the full exact-metric dict (valid flags etc.)


_POOL = None


def _pool(n_jobs):
    global _POOL
    if _POOL is None or _POOL.n_jobs != n_jobs:
        _POOL = Parallel(n_jobs=n_jobs, backend="loky")
    return _POOL


def find_windows(layers_n, d, n_h, n_d, n_jobs: int = 1, chunk: int = 32) -> Windows:
    """Exact metrics + fine windows. Designs whose dip was not found get a fallback window
    [θ_c, θ_c + 3°] and ``found = False``."""
    layers_n, d = np.asarray(layers_n), np.asarray(d)
    n_h, n_d = np.broadcast_to(n_h, (len(d),)).astype(float), np.broadcast_to(n_d, (len(d),)).astype(float)
    if n_jobs == 1 or len(d) <= chunk:
        m = measure_batch(layers_n, d, n_h, n_d)
    else:
        idx = np.array_split(np.arange(len(d)), max(1, len(d) // chunk))
        parts = _pool(n_jobs)(delayed(measure_batch)(layers_n[i], d[i], n_h[i], n_d[i]) for i in idx)
        m = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    found = np.isfinite(m["fine_lo"]) & np.isfinite(m["fine_lo_d"])

    def fb(x, tc):
        return np.where(np.isfinite(x), x, tc)

    lo_h = fb(m["fine_lo"], m["theta_c"])
    hi_h = np.where(np.isfinite(m["fine_hi"]), m["fine_hi"], m["theta_c"] + 3.0)
    lo_d = fb(m["fine_lo_d"], m["theta_c_d"])
    hi_d = np.where(np.isfinite(m["fine_hi_d"]), m["fine_hi_d"], m["theta_c_d"] + 3.0)
    return Windows(lo_h, hi_h, lo_d, hi_d, m["theta2"], m["theta_c"], m["theta_c_d"], found, m)


def fine_grid(lo, hi, n_points: int | None = None) -> np.ndarray:
    """(B, P) uniform angle grids, P = fine_points (801)."""
    P = n_points or physics()["grid"]["fine_points"]
    return lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, P)[None, :]


# --------------------------------------------------------------------------- 4.2 metric variants
def _gather(x, i):
    return tf.gather(x, i, axis=1, batch_dims=1)


def interp_metrics(theta: tf.Tensor, R: tf.Tensor, crossing: str = "iqi") -> dict[str, tf.Tensor]:
    """Variant (I). theta (B,P) constant grid, R (B,P) differentiable. NaN-free outputs; ``ok`` flags
    rows whose minimum is interior and whose two half-level crossings exist.

    ``crossing``: "linear" (same as the exact metrics) or "iqi" (default): inverse quadratic
    interpolation through the 3 flank points next to the crossing. Values agree to ~1e-5 relative,
    but the linear version's *slope* oscillates as a crossing passes grid nodes; FWHM's derivative is
    a small difference of two large crossing velocities, so that oscillation corrupts ∂FWHM/∂d
    (DECISIONS.md, 4.4). IQI error is O(step³), which removes the problem.
    """
    P = tf.shape(R)[1]  # dynamic: batch/grid dims are relaxed inside the compiled core
    Rs = tf.stop_gradient(R)
    i = tf.argmin(Rs, axis=1, output_type=tf.int32)
    edge = (i == 0) | (i == P - 1)
    ic = tf.clip_by_value(i, 1, P - 2)
    y0, y1, y2 = _gather(R, ic - 1), _gather(R, ic), _gather(R, ic + 1)
    den = y0 - 2.0 * y1 + y2
    pos = tf.stop_gradient(den) > 0
    sden = tf.where(pos, den, tf.ones_like(den))
    off = tf.where(pos, 0.5 * (y0 - y2) / sden, tf.zeros_like(den))
    step = _gather(theta, ic + 1) - _gather(theta, ic)
    th_res = _gather(theta, ic) + off * step
    # minimum on the window edge (dip cut off at θ_c or 89.99°): the vertex is a constant grid angle,
    # so use a softmin angle there to keep a gradient for the position penalty
    depth = tf.maximum(1.0 - tf.reduce_min(Rs, 1, keepdims=True), 1e-3)
    w = tf.nn.softmax(-(R - tf.reduce_min(Rs, 1, keepdims=True)) / (0.05 * depth), axis=1)
    th_res = tf.where(edge, tf.reduce_sum(w * theta, 1), th_res)
    Rv = tf.where(pos, y1 - (y2 - y0) ** 2 / (8.0 * sden), y1)
    Rv = tf.minimum(Rv, y1)  # no clip at 0: keeps dR_min/dd where the vertex is ~0 (DECISIONS 4.4)
    h = 0.5 * (Rv + 1.0)

    # crossing indices without gradient
    hs = tf.stop_gradient(h)
    idx = tf.range(P)[None, :]
    above = Rs > hs[:, None]
    lmask = above & (idx < ic[:, None])
    rmask = above & (idx > ic[:, None])
    has_l = tf.reduce_any(lmask, 1)
    has_r = tf.reduce_any(rmask, 1)
    jl = P - 1 - tf.argmax(tf.cast(tf.reverse(lmask, [1]), tf.int32), axis=1, output_type=tf.int32)
    jl = tf.clip_by_value(jl, 0, P - 2)
    jr = tf.clip_by_value(tf.argmax(tf.cast(rmask, tf.int32), axis=1, output_type=tf.int32), 1, P - 1)

    def cross(ja, jb):
        ta, tb, Ra, Rb = _gather(theta, ja), _gather(theta, jb), _gather(R, ja), _gather(R, jb)
        dR = Rb - Ra
        dR = tf.where(tf.abs(tf.stop_gradient(dR)) > 0, dR, tf.ones_like(dR))
        return ta + (h - Ra) * (tb - ta) / dR

    def iqi(j0, j1, j2):
        """θ at R = h from the inverse quadratic through 3 monotone flank points."""
        t = [_gather(theta, j) for j in (j0, j1, j2)]
        r = [_gather(R, j) for j in (j0, j1, j2)]

        def sd(x):  # safe denominator
            return tf.where(tf.abs(tf.stop_gradient(x)) > 1e-300, x, tf.ones_like(x) * 1e-300)

        out = 0.0
        for k in range(3):
            a, b = [m for m in range(3) if m != k]
            out = out + t[k] * (h - r[a]) * (h - r[b]) / sd((r[k] - r[a]) * (r[k] - r[b]))
        return out

    if crossing == "iqi":
        # left: jl (above h) and the next two points towards the minimum; right: mirror image
        jl3 = tf.clip_by_value(jl, 0, P - 3)
        jr3 = tf.clip_by_value(jr, 2, P - 1)
        tl, tr = iqi(jl3, jl3 + 1, jl3 + 2), iqi(jr3 - 2, jr3 - 1, jr3)
        # fall back to linear where the 3 points are not strictly monotone (e.g. next to the minimum)
        def mono(j0, sign):
            r0, r1, r2 = (_gather(Rs, j) for j in (j0, j0 + 1, j0 + 2))
            return (sign * (r1 - r0) > 0) & (sign * (r2 - r1) > 0)

        ml = mono(jl3, -1.0)
        mr = mono(jr3 - 2, 1.0)
        tl = tf.where(ml, tl, cross(jl, jl + 1))
        tr = tf.where(mr, tr, cross(jr - 1, jr))
    else:
        tl, tr = cross(jl, jl + 1), cross(jr - 1, jr)
    ok = has_l & has_r & ~edge
    width = theta[:, -1] - theta[:, 0]
    fwhm = tf.where(ok, tr - tl, tf.stop_gradient(width))
    fwhm = tf.maximum(fwhm, 1e-6)
    return dict(theta_res=th_res, R_min=Rv, fwhm=fwhm, ok=ok)


def soft_metrics(theta: tf.Tensor, R: tf.Tensor, tau: float = 0.02, kappa: float = 0.02) -> dict:
    """Variant (S): softmin θ_res and R_min (temperature τ × depth), sigmoid-count FWHM (κ × depth)."""
    Rs = tf.stop_gradient(R)
    rmin_grid = tf.reduce_min(Rs, 1, keepdims=True)
    depth = tf.maximum(1.0 - rmin_grid, 1e-3)
    w = tf.nn.softmax(-(R - rmin_grid) / (tau * depth), axis=1)
    th_res = tf.reduce_sum(w * theta, 1)
    Rv = tf.reduce_sum(w * R, 1)
    h = 0.5 * (Rv + 1.0)
    step = theta[:, 1] - theta[:, 0]
    fwhm = step * tf.reduce_sum(tf.sigmoid((h[:, None] - R) / (kappa * depth)), 1)
    fwhm = tf.maximum(fwhm, 1e-6)
    ok = tf.ones_like(th_res, dtype=tf.bool)
    return dict(theta_res=th_res, R_min=Rv, fwhm=fwhm, ok=ok)


# --------------------------------------------------------------------------- full differentiable pass
def evaluate_tf(layers_n, d: tf.Tensor, n_h, n_d, win: Windows, variant: str = "I",
                tau: float = 0.02, kappa: float = 0.02, n_prism: float = 1.51508,
                xla: bool = True) -> dict[str, tf.Tensor]:
    """Differentiable metrics for B designs; ``d`` (B, 3) float64 tensor (gradients flow to it).

    Returns θ_res, R_min, FWHM (healthy), θ_res_d (diseased), S, plus R at the second-dip angle
    (R2, healthy curve; 1 where there is none) for the second-dip penalty.
    """
    prep = prepare(layers_n, n_h, n_d, win, n_prism)
    return metrics_core(d, prep, variant, float(tau), float(kappa), bool(xla))


def prepare(layers_n, n_h, n_d, win: Windows, n_prism: float = 1.51508) -> dict[str, tf.Tensor]:
    """NumPy-side inputs of :func:`metrics_core` (no gradient): stacks, fine grids, flags."""
    th_h = fine_grid(win.lo_h, win.hi_h)
    th_d = fine_grid(win.lo_d, win.hi_d)
    has2 = np.isfinite(win.theta2)
    th2 = np.where(has2, win.theta2, win.theta_c + 1.0)
    # one TMM call: healthy fine grid (+ second-dip angle appended) and diseased fine grid
    th_all = np.concatenate([np.concatenate([th_h, th2[:, None]], 1),
                             np.concatenate([th_d, th_d[:, -1:]], 1)], 0)
    nl = tf.constant(np.asarray(layers_n), tf.complex128)
    n_all = tf.concat([build_stack(nl, n_prism, tf.constant(np.asarray(n_h, float))),
                       build_stack(nl, n_prism, tf.constant(np.asarray(n_d, float)))], 0)
    return dict(n_all=n_all, th_all=tf.constant(th_all), has2=tf.constant(has2),
                dn=tf.constant(np.asarray(n_d, float) - np.asarray(n_h, float)),
                theta_c=tf.constant(np.asarray(win.theta_c, float)),
                theta_c_d=tf.constant(np.asarray(win.theta_c_d, float)), found=tf.constant(win.found))


@tf.function(reduce_retracing=True)
def metrics_core(d, prep, variant="I", tau=0.01, kappa=0.01, xla=True):
    """Compiled differentiable part: TMM on the fine grids -> metric variant -> S, R2."""
    B = tf.shape(d)[0]
    fn = reflectance_xla if xla else reflectance
    th_all = prep["th_all"]
    P = tf.shape(th_all)[1] - 1
    R_all = fn(prep["n_all"], tf.concat([d, d], 0), th_all)
    th_h, th_d = th_all[:B, :P], th_all[B:, :P]
    R_h, R2, R_d = R_all[:B, :P], R_all[:B, P], R_all[B:, :P]
    if variant == "I":
        mh, md = interp_metrics(th_h, R_h), interp_metrics(th_d, R_d)
    else:
        mh, md = soft_metrics(th_h, R_h, tau, kappa), soft_metrics(th_d, R_d, tau, kappa)
    S = (md["theta_res"] - mh["theta_res"]) / prep["dn"]
    R2 = tf.where(prep["has2"], R2, tf.ones_like(R2))
    return dict(theta_res=mh["theta_res"], R_min=mh["R_min"], fwhm=mh["fwhm"], ok=mh["ok"] & md["ok"],
                theta_res_d=md["theta_res"], fwhm_d=md["fwhm"], S=S, R2=R2,
                theta_c=prep["theta_c"], theta_c_d=prep["theta_c_d"], found=prep["found"])
