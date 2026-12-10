"""Training loss computed through the optics model, shared by training, refinement and the multi-start
gradient baseline.

thicknesses (tf, float64) -> windows (NumPy exact zoom, no gradient) -> TF TMM healthy + diseased
-> differentiable metrics -> per-design loss
    w_S·|S − S_t|/S_t + w_F·|log(FWHM/FWHM_t)| + w_R·|R_min − R_min,t| + Σ w_p·penalty.
Target terms are masked for designs whose dip was not found or whose FWHM crossings are missing
(their metric values are meaningless); penalties still apply.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf

from .metrics_tf import evaluate_tf, find_windows
from .penalties import penalties
from .sampler import design_arrays


@dataclass
class LossConfig:
    w_S: float = 1.0
    w_F: float = 1.0
    w_R: float = 1.0
    w_pen: dict = field(default_factory=lambda: dict(shallow=1.0, position=1.0, second=1.0))
    variant: str = "I"
    tau: float = 0.01
    kappa: float = 0.01
    use_penalties: bool = True


def layer_indices(cfg) -> np.ndarray:
    nl, _ = design_arrays(np.asarray(cfg), 1000.0, 20.0, 5.0)
    return nl


def windows_for(d_np, t, n_jobs):
    """Exact windows (and exact metrics) for thicknesses ``d_np`` and targets ``t``."""
    return find_windows(layer_indices(t["cfg"]), d_np, t["n_h"], t["n_d"], n_jobs=n_jobs)


def physics_loss(d: tf.Tensor, t: dict, lc: LossConfig, win=None, n_jobs: int = 10):
    """Per-design loss (B,) and the metric dict. ``d`` must be computed inside the caller's tape."""
    if win is None:
        win = windows_for(d.numpy(), t, n_jobs)
    m = evaluate_tf(layer_indices(t["cfg"]), d, t["n_h"], t["n_d"], win, lc.variant, lc.tau, lc.kappa)
    L = loss_from_metrics(m, tf.constant(t["S"]), tf.constant(t["fwhm"]), tf.constant(t["R_min"]), lc)
    m["windows"] = win
    return L, m


def loss_from_metrics(m: dict, S_t, F_t, R_t, lc: LossConfig) -> tf.Tensor:
    """Per-design loss from differentiable metrics; adds the penalty terms and ``target_loss`` to ``m``."""
    use = m["found"] & m["ok"]
    lS = tf.abs(m["S"] - S_t) / tf.abs(S_t)
    lF = tf.abs(tf.math.log(m["fwhm"] / F_t))
    lR = tf.abs(m["R_min"] - R_t)
    zero = tf.zeros_like(lS)
    target = tf.where(use, lc.w_S * lS + lc.w_F * lF + lc.w_R * lR, zero)
    pen = penalties(m)
    ptot = tf.add_n([lc.w_pen[k] * v for k, v in pen.items()]) if lc.use_penalties else zero
    m.update(pen)
    m["target_loss"] = target
    return target + ptot
