"""Exact (non-differentiable) dip metrics with a 3-stage zoom grid.

Pipeline per design and per sample index:

1. **Coarse** grid θ_c,max … 89.9° at 0.01°. Local minima are found; the 3 deepest are candidates
   (a narrow LRSPR dip can be undersampled at 0.01°, so we do not trust the coarse depth ranking alone).
2. **Medium** grid per candidate: ±max(3·W_coarse, 0.1°), 801 points → FWHM estimate.
3. **Fine** grid: θ_res ± max(3·FWHM, 0.03°), 801 points → final θ_res, R_min, FWHM.

The main dip is the candidate with the lowest fine R_min. Windows never extend below θ_c,max (below
the critical angle light is transmitted into the sample and R drops for a different reason).

Validity (healthy sample): θ_c + 0.05° < θ_res < 85°, R_min ≤ 0.1, FWHM defined (both half-level
crossings exist), and no other local minimum with depth (1 − R) > 0.5 × main depth.
The diseased curve must also have a dominant dip in range with a defined FWHM (so S is well defined),
but its R_min is not constrained.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import current_process
from threading import Lock
from dataclasses import dataclass

import numpy as np

from .settings import physics
from .tmm_np import critical_angle_deg, reflectance

DEDUP_CANDIDATES = True  # see _find_dips_chunk: ignore refined candidates that converged onto the main dip

# validity reason bit flags
OK = 0
NO_DIP = 1
OUT_OF_RANGE = 2
SHALLOW = 4
SECOND_DIP = 8
NO_FWHM = 16
DISEASED_BAD = 32
MODE_HOP = 64

REASONS = {
    NO_DIP: "no dip",
    OUT_OF_RANGE: "dip outside (theta_c+0.05, 85) deg",
    SHALLOW: "R_min > 0.1",
    SECOND_DIP: "second dip > 50% of main depth",
    NO_FWHM: "FWHM undefined",
    DISEASED_BAD: "diseased dip invalid",
    MODE_HOP: "healthy and diseased dips are different modes (dip shift not continuous)",
}


def reason_text(code: int) -> str:
    """Human-readable list of failed validity checks."""
    if code == OK:
        return "valid"
    return "; ".join(v for k, v in REASONS.items() if code & k)


def _p():
    return physics()


# --------------------------------------------------------------------------- reflectance engine
# "numpy": tmm_np.reflectance (the reference; used for the dataset, tests and reported numbers).
# "xla":   the same float64 TMM compiled with TensorFlow/XLA (tmm_tf); agrees with NumPy to ~1e-13 and
#          is several times faster on a multi-core CPU. The design tool and the web app use it.
ENGINE = "numpy"
XLA_BLOCK = (64, 512)  # every call is cut into blocks of this shape, so XLA compiles only once


def set_engine(name: str) -> None:
    """Select the reflectance engine for all exact metrics ("numpy" or "xla")."""
    global ENGINE
    if name not in ("numpy", "xla"):
        raise ValueError(f"unknown engine {name!r}")
    ENGINE = name


def _reflectance(n, d, th, wl):
    return reflectance(n, d, th, wl) if ENGINE == "numpy" else _reflectance_xla(n, d, th, wl)


def _reflectance_xla(n, d, th, wl):
    """``reflectance`` for (B, M) stacks on a (B, A) angle grid, evaluated in fixed-shape XLA blocks."""
    import tensorflow as tf

    from .tmm_tf import reflectance_xla

    rows, cols = XLA_BLOCK
    n = np.asarray(n, np.complex128)
    d = np.asarray(d, np.float64)
    th = np.asarray(th, np.float64)
    B, A = th.shape
    if B == 0:
        return np.zeros((0, A))
    nb = -(-A // cols)  # angle blocks per curve; the last one is padded with its final angle
    thp = np.concatenate([th, np.repeat(th[:, -1:], nb * cols - A, 1)], 1).reshape(B * nb, cols)
    ridx = np.repeat(np.arange(B), nb)
    total = len(ridx)
    pad = -total % rows
    ridx = np.concatenate([ridx, np.zeros(pad, int)])
    thp = np.concatenate([thp, np.repeat(thp[:1], pad, 0)])
    out = np.empty((len(ridx), cols))

    def block(s):
        r = ridx[s:s + rows]
        out[s:s + rows] = reflectance_xla(tf.constant(n[r]), tf.constant(d[r]), tf.constant(thp[s:s + rows]),
                                          wl).numpy()

    starts = range(0, len(ridx), rows)
    if len(starts) > 1 and THREADS > 1:
        list(_executor().map(block, starts))  # TF releases the GIL; blocks run side by side
    else:
        for s in starts:
            block(s)
    return out[:total].reshape(B, nb * cols)[:, :A]


# --------------------------------------------------------------------------- grid primitives
def dip_on_grid(theta: np.ndarray, R: np.ndarray) -> dict[str, np.ndarray]:
    """Dip metrics of the grid minimum for each row of (N, P) arrays.

    θ_res and R_min from the parabolic vertex through the 3 points around the grid minimum;
    FWHM from linearly interpolated crossings of the half-depth level h = (R_min + 1)/2.
    """
    N, P = R.shape
    r = np.arange(N)
    i = np.argmin(R, axis=1)
    edge = (i == 0) | (i == P - 1)
    ic = np.clip(i, 1, P - 2)
    y0, y1, y2 = R[r, ic - 1], R[r, ic], R[r, ic + 1]
    den = y0 - 2 * y1 + y2
    step = theta[r, ic + 1] - theta[r, ic]
    pos = den > 0
    sden = np.where(pos, den, 1.0)
    off = np.where(pos, 0.5 * (y0 - y2) / sden, 0.0)
    th_res = theta[r, ic] + off * step
    Rv = np.where(pos, y1 - (y2 - y0) ** 2 / (8 * sden), y1)
    Rv = np.clip(Rv, 0.0, y1)
    h = 0.5 * (Rv + 1.0)

    idx = np.arange(P)[None, :]
    above = R > h[:, None]
    lmask = above & (idx < ic[:, None])
    rmask = above & (idx > ic[:, None])
    has_l = lmask.any(1)
    has_r = rmask.any(1)
    jl = P - 1 - np.argmax(lmask[:, ::-1], axis=1)
    jl = np.clip(jl, 0, P - 2)
    jr = np.clip(np.argmax(rmask, axis=1), 1, P - 1)

    def interp(ja, jb):
        ta, tb, Ra, Rb = theta[r, ja], theta[r, jb], R[r, ja], R[r, jb]
        dR = np.where(Rb != Ra, Rb - Ra, 1.0)
        return ta + (h - Ra) * (tb - ta) / dR

    tl = interp(jl, jl + 1)
    tr = interp(jr - 1, jr)
    ok = has_l & has_r & ~edge
    fwhm = np.where(ok, tr - tl, np.nan)
    return dict(theta_res=th_res, R_min=Rv, fwhm=fwhm, edge=edge, i_min=i, t_left=tl, t_right=tr)


def _window_grid(lo, hi, n_points):
    """(N, n_points) uniform grids between lo and hi."""
    u = np.linspace(0.0, 1.0, n_points)[None, :]
    return lo[:, None] + (hi - lo)[:, None] * u


# --------------------------------------------------------------------------- 3-stage zoom
@dataclass
class DipResult:
    """Arrays (B,) describing the main dip of each curve, plus window info for the TF pipeline."""

    theta_res: np.ndarray
    R_min: np.ndarray
    fwhm: np.ndarray
    depth2: np.ndarray       # deepest other local minimum depth (0 if none)
    theta2: np.ndarray       # its angle (nan if none)
    fine_lo: np.ndarray      # fine window used for the final metrics
    fine_hi: np.ndarray
    found: np.ndarray        # a candidate dip exists and was refined


# threads only in the main process; pool workers already run in parallel
THREADS = min(8, os.cpu_count() or 1) if current_process().name == "MainProcess" else 1
_POOL = None


def _executor() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(THREADS)
    return _POOL


def find_dips(n_stack: np.ndarray, d: np.ndarray, theta_lo: np.ndarray,
              wavelength_nm: float = 633.0, chunk: int = 48) -> DipResult:
    """Main dip of each curve. n_stack (B, M) complex, d (B, M-2), theta_lo (B,) start of the scan."""
    B = n_stack.shape[0]
    # NumPy releases the GIL inside its array loops, so chunks run in parallel threads
    chunk = max(2, min(chunk, 8, -(-B // THREADS)))  # small chunks stay in cache
    if ENGINE == "xla":
        chunk = max(min(B, 384), 1)  # XLA spreads each chunk over all cores; chunks run one after another
    starts = range(0, B, chunk)
    work = lambda s: _find_dips_chunk(n_stack[s:s + chunk], d[s:s + chunk], theta_lo[s:s + chunk], wavelength_nm)
    if THREADS > 1 and len(starts) > 1 and ENGINE == "numpy":
        outs = list(_executor().map(work, starts))
    else:
        outs = [work(s) for s in starts]
    if not outs:
        e = np.zeros(0)
        return DipResult(e, e, e, e, e, e, e, e.astype(bool))
    return DipResult(*[np.concatenate([getattr(o, f) for o in outs])
                       for f in DipResult.__dataclass_fields__])


def _find_dips_chunk(n_stack, d, theta_lo, wl) -> DipResult:
    g = _p()["grid"]
    step, tmax = g["coarse_step_deg"], g["coarse_max_deg"]
    B = n_stack.shape[0]
    K = int(np.ceil((tmax - theta_lo.min()) / step)) + 1
    th = theta_lo[:, None] + step * np.arange(K)[None, :]
    mask = th <= tmax + 1e-9
    th = np.minimum(th, tmax)
    R = _reflectance(n_stack, d, th, wl)

    # interior local minima where both neighbours are inside the scan
    lm = np.zeros_like(mask)
    lm[:, 1:-1] = (mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]
                   & (R[:, 1:-1] < R[:, :-2]) & (R[:, 1:-1] <= R[:, 2:]))
    R_lm = np.where(lm, R, np.inf)
    order = np.argsort(R_lm, axis=1)[:, :4]
    R_sorted = np.take_along_axis(R_lm, order, 1)
    n_cand = min(3, K)

    # coarse width estimate for each (design, candidate)
    pairs_b, pairs_c = np.nonzero(np.isfinite(R_sorted[:, :n_cand]))
    ci = order[pairs_b, pairs_c]
    Rr = R[pairs_b]
    thr = th[pairs_b]
    hc = 0.5 * (Rr[np.arange(len(ci)), ci] + 1)
    idx = np.arange(K)[None, :]
    above = (Rr > hc[:, None]) & mask[pairs_b]
    lmask = above & (idx < ci[:, None])
    rmask = above & (idx > ci[:, None])
    ok_w = lmask.any(1) & rmask.any(1)
    jl = K - 1 - np.argmax(lmask[:, ::-1], axis=1)
    jr = np.argmax(rmask, axis=1)
    rr = np.arange(len(ci))
    Wc = np.where(ok_w, thr[rr, jr] - thr[rr, jl], np.nan)
    Wc = np.maximum(Wc, step)
    center = thr[rr, ci]

    lo_lim = theta_lo[pairs_b]
    hi_lim = np.full_like(lo_lim, 89.99)

    # medium stage (one retry with a 4x window if crossings are missing)
    w_m = np.where(np.isfinite(Wc), np.maximum(3 * Wc, g["medium_min_half_width_deg"]), 1.0)
    nb, db = n_stack[pairs_b], d[pairs_b]
    med = None
    for attempt in range(2):
        lo = np.maximum(center - w_m, lo_lim)
        hi = np.minimum(center + w_m, hi_lim)
        tg = _window_grid(lo, hi, g["medium_points"])
        m = dip_on_grid(tg, _reflectance(nb, db, tg, wl))
        if med is None:
            med = m
        else:
            redo = ~np.isfinite(med["fwhm"])
            for k in med:
                med[k] = np.where(redo, m[k], med[k])
        if attempt == 0:
            bad = ~np.isfinite(med["fwhm"])
            if not bad.any():
                break
            w_m = np.where(bad, 4 * w_m, w_m)

    # fine stage
    Fm = med["fwhm"]
    wf = np.where(np.isfinite(Fm), np.maximum(g["fine_fwhm_mult"] * Fm, g["fine_min_half_width_deg"]),
                  w_m)
    cf = med["theta_res"]
    flo = np.maximum(cf - wf, lo_lim)
    fhi = np.minimum(cf + wf, hi_lim)
    tg = _window_grid(flo, fhi, g["fine_points"])
    fin = dip_on_grid(tg, _reflectance(nb, db, tg, wl))

    # choose main candidate = lowest fine R_min per design
    Rfine = np.full((B, n_cand), np.inf)
    Rfine[pairs_b, pairs_c] = fin["R_min"]
    pair_id = np.full((B, n_cand), -1)
    pair_id[pairs_b, pairs_c] = np.arange(len(pairs_b))
    best_c = np.argmin(Rfine, axis=1)
    found = np.isfinite(Rfine[np.arange(B), best_c])
    pid = pair_id[np.arange(B), best_c]

    def pick(arr, fill=np.nan):
        out = np.full(B, fill, dtype=float)
        out[found] = arr[pid[found]]
        return out

    theta_res = pick(fin["theta_res"])
    R_min = pick(fin["R_min"])
    fwhm = pick(fin["fwhm"])
    fine_lo, fine_hi = pick(flo), pick(fhi)

    # deepest other minimum: other refined candidates (fine R_min) or the 4th coarse minimum
    other_R = Rfine.copy()
    other_R[np.arange(B), best_c] = np.inf
    other_th = np.full((B, n_cand), np.nan)
    other_th[pairs_b, pairs_c] = fin["theta_res"]
    fw0 = np.nan_to_num(fwhm, nan=0.0)[:, None]
    near_fine = lambda t: np.abs(t - theta_res[:, None]) <= np.maximum(0.5 * fw0, 1e-3)
    near_coarse = lambda t: np.abs(t - theta_res[:, None]) <= np.maximum(fw0, 1.5 * step)
    if DEDUP_CANDIDATES:
        # A shallow, wide ripple gets a refinement window (±3 x its width) that can contain the main dip;
        # its refined minimum then lands ON the main dip and was counted as a second dip as deep as the
        # main one (false rejection; found by scripts/stress_test.py). A candidate that refined onto the
        # main dip contributes its own coarse minimum instead, and only if that lies away from the main
        # dip (the ripple may itself have been picked as "main" when it refined marginally deeper).
        dup = near_fine(other_th)
        dup[np.arange(B), best_c] = True
        coarse_th = np.take_along_axis(th, order[:, :n_cand], 1)
        coarse_R = np.where(near_coarse(coarse_th), np.inf, R_sorted[:, :n_cand])
        other_R = np.where(dup, coarse_R, other_R)
        other_th = np.where(dup, coarse_th, other_th)
    if R_sorted.shape[1] > n_cand:
        R4 = R_sorted[:, n_cand]
        th4 = np.where(np.isfinite(R4), th[np.arange(B), order[:, n_cand]], np.nan)
        if DEDUP_CANDIDATES:  # a 4th coarse minimum inside the main dip is part of it
            R4 = np.where(near_coarse(th4[:, None])[:, 0], np.inf, R4)
        other_R = np.concatenate([other_R, R4[:, None]], 1)
        other_th = np.concatenate([other_th, th4[:, None]], 1)
    j2 = np.argmin(other_R, axis=1)
    R2 = other_R[np.arange(B), j2]
    depth2 = np.where(np.isfinite(R2), 1 - R2, 0.0)
    theta2 = np.where(np.isfinite(R2), other_th[np.arange(B), j2], np.nan)
    return DipResult(theta_res, R_min, fwhm, depth2, theta2, fine_lo, fine_hi, found)


# --------------------------------------------------------------------------- full measurement
def measure_batch(layers_n: np.ndarray, d: np.ndarray, n_h, n_d, n_prism: float = 1.51508,
                  wavelength_nm: float = 633.0, early_reject: bool = False) -> dict[str, np.ndarray]:
    """Exact metrics for B designs.

    layers_n : (B, N) complex internal-layer indices, d : (B, N) thicknesses (nm),
    n_h, n_d : (B,) or scalars, healthy and diseased sample indices.
    Returns a dict of (B,) arrays: theta_c (healthy), theta_c_d, theta_res, R_min, fwhm, theta_res_d, R_min_d, fwhm_d,
    S (deg/RIU), FoM (1/RIU), DA (1/deg), depth2, theta2, valid (bool), reason (int bit flags),
    and the fine windows (fine_lo/hi, fine_lo_d/hi_d) used for the final metrics.

    ``early_reject``: measure the diseased curve only for designs whose healthy dip is valid
    (dataset generation); rejected designs get NaN diseased metrics and are invalid.
    """
    v = _p()["validity"]
    layers_n = np.atleast_2d(np.asarray(layers_n, np.complex128))
    d = np.atleast_2d(np.asarray(d, np.float64))
    B = layers_n.shape[0]
    n_h = np.broadcast_to(np.asarray(n_h, float), (B,)).copy()
    n_d = np.broadcast_to(np.asarray(n_d, float), (B,)).copy()
    if v.get("theta_c_rule", "own") == "max":  # both curves vs the larger index
        th_c = th_c_d = critical_angle_deg(np.maximum(n_h, n_d), n_prism)
    else:  # each curve vs its own sample's critical angle
        th_c = critical_angle_deg(n_h, n_prism)
        th_c_d = critical_angle_deg(n_d, n_prism)
    pr = np.full((B, 1), n_prism, np.complex128)
    st_h = np.concatenate([pr, layers_n, n_h[:, None].astype(np.complex128)], 1)
    st_d = np.concatenate([pr, layers_n, n_d[:, None].astype(np.complex128)], 1)
    cmax = v.get("continuity_max")
    n_m = 0.5 * (n_h + n_d)
    M_all = None
    if early_reject:
        H = find_dips(st_h, d, th_c, wavelength_nm)
    else:  # healthy and diseased curves in one call (rows are independent; fewer, larger batches)
        stacks, ds, los = [st_h, st_d], [d, d], [th_c, th_c_d]
        if ENGINE == "xla" and cmax is not None:
            # the mid-index curve of the continuity check too (it is only used for rows that pass the
            # other checks): one batch instead of two sequential ones; the per-row results are the same
            stacks.append(np.concatenate([pr, layers_n, n_m[:, None].astype(np.complex128)], 1))
            ds.append(d)
            los.append(critical_angle_deg(n_m, n_prism))
        X = find_dips(np.concatenate(stacks), np.concatenate(ds), np.concatenate(los), wavelength_nm)
        part = lambda i: DipResult(*[getattr(X, f)[i * B:(i + 1) * B] for f in DipResult.__dataclass_fields__])
        H, D = part(0), part(1)
        if len(stacks) == 3:
            M_all = part(2)

    def dip_ok(X, tc):
        in_range = (X.theta_res > tc + v["theta_c_margin_deg"]) & (X.theta_res < v["theta_max_deg"])
        dom = X.depth2 <= v["second_dip_ratio"] * (1 - X.R_min)
        return in_range, dom, np.isfinite(X.fwhm)

    rng_h, dom_h, fw_h = dip_ok(H, th_c)
    if early_reject:
        keep = np.nonzero(H.found & rng_h & dom_h & fw_h & (H.R_min <= v["rmin_max"]))[0]
        Dk = find_dips(st_d[keep], d[keep], th_c_d[keep], wavelength_nm)
        D = DipResult(*[np.full(B, np.nan) for _ in DipResult.__dataclass_fields__])
        D.found = np.zeros(B, bool)
        for f in DipResult.__dataclass_fields__:
            getattr(D, f)[keep] = getattr(Dk, f)
    rng_d, dom_d, fw_d = dip_ok(D, th_c_d)
    reason = np.zeros(B, int)
    reason |= np.where(~H.found, NO_DIP, 0)
    reason |= np.where(H.found & ~rng_h, OUT_OF_RANGE, 0)
    reason |= np.where(H.found & ~(H.R_min <= v["rmin_max"]), SHALLOW, 0)
    reason |= np.where(H.found & ~dom_h, SECOND_DIP, 0)
    reason |= np.where(H.found & ~fw_h, NO_FWHM, 0)
    reason |= np.where(~(D.found & rng_d & dom_d & fw_d), DISEASED_BAD, 0)

    # dip continuity: the dip at the mid index must lie near the midpoint of the two dips.
    # A linear (or gently curved) shift gives nonlin ~ 0; a hop to another mode gives ~0.5.
    nonlin = np.full(B, np.nan)
    if cmax is not None:
        chk = np.nonzero(reason == OK)[0]
        if chk.size and M_all is not None:
            M = DipResult(*[getattr(M_all, f)[chk] for f in DipResult.__dataclass_fields__])
        elif chk.size:
            st_m = np.concatenate([pr[chk], layers_n[chk], n_m[chk, None].astype(np.complex128)], 1)
            M = find_dips(st_m, d[chk], critical_angle_deg(n_m[chk], n_prism), wavelength_nm)
        if chk.size:
            half = 0.5 * (H.theta_res[chk] + D.theta_res[chk])
            span = np.abs(D.theta_res[chk] - H.theta_res[chk])
            with np.errstate(divide="ignore", invalid="ignore"):
                nl = np.where(M.found, np.abs(M.theta_res - half) / np.maximum(span, 1e-9), np.inf)
            nonlin[chk] = nl
            reason[chk] |= np.where(nl > cmax, MODE_HOP, 0)
    valid = reason == OK

    dn = n_d - n_h
    S = (D.theta_res - H.theta_res) / dn
    with np.errstate(divide="ignore", invalid="ignore"):
        FoM = S / H.fwhm
        DA = 1.0 / H.fwhm
    return dict(
        theta_c=th_c, theta_c_d=th_c_d, theta_res=H.theta_res, R_min=H.R_min, fwhm=H.fwhm,
        theta_res_d=D.theta_res, R_min_d=D.R_min, fwhm_d=D.fwhm,
        S=S, FoM=FoM, DA=DA, depth2=H.depth2, theta2=H.theta2, depth2_d=D.depth2,
        valid=valid, reason=reason, nonlin=nonlin,
        fine_lo=H.fine_lo, fine_hi=H.fine_hi, fine_lo_d=D.fine_lo, fine_hi_d=D.fine_hi,
    )


def measure(cfg, d_buffer: float, d_metal: float, d_bsa: float, n_h: float, n_d: float) -> dict:
    """Exact metrics for one design given its :class:`plasmoforge.configs.Config` and thicknesses."""
    from .configs import layer_indices, thicknesses
    from .materials import index

    out = measure_batch(layer_indices(cfg)[None], thicknesses(cfg, d_buffer, d_metal, d_bsa)[None],
                        n_h, n_d, index("BK7").real)
    res = {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in out.items()}
    res["reason_text"] = reason_text(res["reason"])
    return res


_PROCS_LOCK = Lock()  # one batch at a time on the shared worker pool


def measure_parallel(layers_n, d, n_h, n_d, n_jobs: int = 1, chunk: int = 32) -> dict[str, np.ndarray]:
    """``measure_batch`` split over worker processes (same results).

    joblib keeps the loky worker processes alive between calls, so repeated batches skip the start-up cost.
    """
    layers_n, d = np.atleast_2d(layers_n), np.atleast_2d(d)
    B = len(d)
    n_h = np.broadcast_to(np.asarray(n_h, float), (B,)).copy()
    n_d = np.broadcast_to(np.asarray(n_d, float), (B,)).copy()
    chunk = max(2, min(chunk, -(-B // max(n_jobs, 1))))
    if n_jobs <= 1 or B <= chunk or ENGINE == "xla":
        return measure_batch(layers_n, d, n_h, n_d)
    from joblib import Parallel, delayed
    idx = np.array_split(np.arange(B), -(-B // chunk))
    with _PROCS_LOCK:
        parts = Parallel(n_jobs=n_jobs, backend="loky")(delayed(measure_batch)(layers_n[i], d[i], n_h[i], n_d[i]) for i in idx)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
