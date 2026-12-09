"""Success definition (Phase 8.1) and the exact-metric target loss shared by baselines and evaluation.

A target is a **success** if (exact metrics): |ΔS|/S ≤ 3 %, |ΔFWHM|/FWHM ≤ 10 %, |ΔR_min| ≤ 0.05,
R_min ≤ 0.1 and the dip is valid.
"""
from __future__ import annotations

import numpy as np

from .metrics_np import measure_batch
from .sampler import design_arrays

TOL = dict(S=0.03, fwhm=0.10, R_min=0.05)


def errors(m: dict, t: dict) -> dict[str, np.ndarray]:
    """Relative S and FWHM errors, absolute R_min error (NaN where the metric is undefined)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(S=np.abs(m["S"] - t["S"]) / np.abs(t["S"]),
                    fwhm=np.abs(m["fwhm"] - t["fwhm"]) / t["fwhm"],
                    R_min=np.abs(m["R_min"] - t["R_min"]))


def success(m: dict, t: dict) -> np.ndarray:
    e = errors(m, t)
    with np.errstate(invalid="ignore"):
        return (m["valid"] & (e["S"] <= TOL["S"]) & (e["fwhm"] <= TOL["fwhm"]) & (e["R_min"] <= TOL["R_min"])
                & (m["R_min"] <= 0.1))


def target_loss(m: dict, t: dict, w=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Exact-metric loss: w_S|ΔS|/S + w_F|log(F/F_t)| + w_R|ΔR_min|; invalid designs get +10
    (plus whatever finite terms exist), so any valid design beats any invalid one."""
    with np.errstate(invalid="ignore", divide="ignore"):
        lS = np.abs(m["S"] - t["S"]) / np.abs(t["S"])
        lF = np.abs(np.log(m["fwhm"] / t["fwhm"]))
        lR = np.abs(m["R_min"] - t["R_min"])
    L = w[0] * np.nan_to_num(lS, nan=5.0) + w[1] * np.nan_to_num(lF, nan=5.0) + w[2] * np.nan_to_num(lR, nan=1.0)
    return np.where(m["valid"], L, 10.0 + L)


def measure_designs(cfg, d_buffer, d_metal, d_bsa, n_h, n_d) -> dict:
    nl, d = design_arrays(cfg, d_buffer, d_metal, d_bsa)
    return measure_batch(nl, d, n_h, n_d)


def summarize(m: dict, t: dict, seconds: float | None = None, name: str = "") -> dict:
    """Success rate and median errors (over all targets; undefined errors count as inf)."""
    e = errors(m, t)
    s = success(m, t)
    med = {k: float(np.median(np.nan_to_num(v, nan=np.inf))) for k, v in e.items()}
    out = dict(method=name, n=len(s), success=float(s.mean()), valid=float(m["valid"].mean()),
               med_rel_dS=med["S"], med_rel_dFWHM=med["fwhm"], med_abs_dRmin=med["R_min"])
    if seconds is not None:
        out["sec_per_target"] = seconds / len(s)
    return out
