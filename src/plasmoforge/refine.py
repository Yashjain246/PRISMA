"""Gradient refinement through the TF TMM and the multi-start gradient baseline.

Thicknesses are sigmoid-parameterised inside their bounds; Adam on the physics loss, batched over
designs. The NumPy window finder returns *exact* metrics of the current thicknesses at every step, so
each design keeps its best-so-far design by exact loss and stops updating once it is a success.
"""
from __future__ import annotations

import time

import numpy as np
import tensorflow as tf

from .configs import mono_table
from .data import bounds
from .model import thickness_to_unit, unit_to_thickness
from .physics_loss import LossConfig, layer_indices, loss_from_metrics, windows_for
from .success import success, target_loss


def _sub(t, idx):
    return {k: np.asarray(v)[idx] for k, v in t.items()}


_GRADS: dict = {}


def compiled_grad(key, loss_of_metrics, variant: str = "I", tau: float = 0.01, kappa: float = 0.01):
    """One compiled function per loss: (z, prep, cfg_consts, done, aux) -> d(sum of loss over rows not done)/dz.

    z are the sigmoid parameters (B, 3); thicknesses = lo + sigmoid(z)·span with the 2D top layer fixed
    at L x monolayer (same as ``unit_to_thickness``). ``loss_of_metrics(m, aux)`` returns the per-design
    loss from the differentiable metrics. The whole step is compiled with XLA (same gradients as
    running it op by op, about 6x faster).
    """
    if key not in _GRADS:
        from .metrics_tf import metrics_body
        from .tmm_tf import reflectance_core

        # plain functions inside (no nested tf.function): XLA then compiles once per shape instead of
        # once per input value
        @tf.function(jit_compile=True, reduce_retracing=True)
        def grad(z, prep, lo, span, mono, done, aux):
            with tf.GradientTape() as tape:
                tape.watch(z)
                d = lo + tf.sigmoid(z) * span
                d = tf.stack([d[:, 0], d[:, 1], tf.where(mono > 0, mono, d[:, 2])], 1)
                m = metrics_body(d, prep, variant, tau, kappa, reflectance_core)
                L = loss_of_metrics(m, aux)
                loss = tf.reduce_sum(tf.where(done, tf.zeros_like(L), L))
            g = tape.gradient(loss, z)
            return tf.where(tf.math.is_finite(g), g, tf.zeros_like(g))

        _GRADS[key] = grad
    return _GRADS[key]


def cfg_consts(cfg) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """(lo, span, mono) tensors for :func:`compiled_grad`."""
    b = bounds()
    return (tf.constant(b[:, 0], tf.float64), tf.constant(b[:, 1] - b[:, 0], tf.float64),
            tf.constant(mono_table()[np.asarray(cfg)], tf.float64))


def _target_grad(lc: LossConfig):
    key = ("target", lc.w_S, lc.w_F, lc.w_R, tuple(sorted(lc.w_pen.items())), lc.variant, lc.tau, lc.kappa,
           lc.use_penalties)
    return compiled_grad(key, lambda m, a: loss_from_metrics(m, a["S"], a["fwhm"], a["R_min"], lc),
                         lc.variant, lc.tau, lc.kappa)


def refine(u0: np.ndarray, t: dict, steps: int = 100, lr: float = 0.05, lc: LossConfig | None = None,
           n_jobs: int = 10, early_stop: bool = True, verbose: bool = False,
           group: np.ndarray | None = None) -> dict:
    """Refine B designs from unit-thickness starts ``u0`` (B,3) toward targets ``t``.

    The TF pass always uses the full batch (a fixed shape, so XLA compiles once); finished designs get
    zero gradient and their windows are not recomputed. Returns best unit thicknesses, best exact
    metrics, success flags, steps used, best exact loss and wall time.
    ``group`` (B,) ints: rows sharing a group (several starts for one target) all stop as soon as one
    of them is a success.
    """
    from .metrics_tf import prepare

    lc = lc or LossConfig()
    grad_fn = _target_grad(lc)
    consts = cfg_consts(t["cfg"])
    aux = {k: tf.constant(np.asarray(t[k], float)) for k in ("S", "fwhm", "R_min")}
    nl = layer_indices(t["cfg"])
    B = len(u0)
    eps = 1e-4
    uc = np.clip(u0, eps, 1 - eps)
    z = tf.Variable(np.log(uc / (1 - uc)))
    opt = tf.keras.optimizers.Adam(lr)
    best_u = np.array(u0, float)
    best_L = np.full(B, np.inf)
    best_ok = np.zeros(B, bool)
    best_m = None
    done = np.zeros(B, bool)
    n_steps = np.zeros(B, int)
    win_all = None
    t0 = time.time()
    for k in range(steps + 1):
        act = np.nonzero(~done)[0] if early_stop else np.arange(B)
        if len(act) == 0:
            break
        u = tf.sigmoid(z)
        d_np = unit_to_thickness(u, t["cfg"]).numpy()
        wa = windows_for(d_np[act], _sub(t, act), n_jobs)
        if win_all is None:
            win_all = wa if len(act) == B else windows_for(d_np, t, n_jobs)
        else:
            for f in ("lo_h", "hi_h", "lo_d", "hi_d", "theta2", "theta_c", "theta_c_d", "found"):
                getattr(win_all, f)[act] = getattr(wa, f)
        # bookkeeping with exact metrics of the current thicknesses (active rows)
        ex = wa.exact
        ta = _sub(t, act)
        Lx = target_loss(ex, ta, (lc.w_S, lc.w_F, lc.w_R))
        ok = success(ex, ta)
        # a success always beats a non-success; otherwise the lower exact loss wins
        better = (ok & ~best_ok[act]) | ((ok == best_ok[act]) & (Lx < best_L[act]))
        best_ok[act[better]] = ok[better]
        ui = u.numpy()[act]
        best_u[act[better]] = ui[better]
        best_L[act[better]] = Lx[better]
        if best_m is None:
            best_m = {kk: np.full(B, np.nan) if np.asarray(v).dtype.kind == "f" else np.zeros(B, np.asarray(v).dtype)
                      for kk, v in ex.items()}
        for kk, v in ex.items():
            best_m[kk][act[better]] = np.asarray(v)[better]
        n_steps[act] = k
        done[act[ok]] = True
        if group is not None and ok.any():
            done |= np.isin(group, group[act[ok]])
        if verbose and k % 10 == 0:
            sr = best_ok.mean() if group is None else np.isin(np.unique(group), group[best_ok]).mean()
            print(f"  step {k:3d}: active {len(act):5d}, success {sr:.3f}, "
                  f"mean best loss {np.mean(np.minimum(best_L, 20)):.3f}, {time.time() - t0:.0f}s", flush=True)
        if k == steps or (early_stop and done.all()):
            break
        prep = prepare(nl, t["n_h"], t["n_d"], win_all)
        g = grad_fn(tf.convert_to_tensor(z), prep, *consts, tf.constant(done), aux)
        opt.apply_gradients([(g, z)])
    succ = success(best_m, t)
    return dict(u=best_u, metrics=best_m, success=succ, steps=n_steps, loss=best_L,
                seconds=time.time() - t0)


def multistart(t: dict, starts: int = 8, steps: int = 200, lr: float = 0.05, seed: int = 0,
               lc: LossConfig | None = None, n_jobs: int = 10, verbose: bool = False) -> dict:
    """Multi-start baseline: ``starts`` random starts per target, keep the best by exact loss."""
    rng = np.random.default_rng(seed)
    B = len(t["S"])
    rep = np.repeat(np.arange(B), starts)
    tt = _sub(t, rep)
    u0 = rng.uniform(0.02, 0.98, (B * starts, 3))
    r = refine(u0, tt, steps, lr, lc, n_jobs, early_stop=True, verbose=verbose, group=rep)
    # best start per target: a success first, then the lowest exact loss
    L = np.where(r["success"], -1e9, 0.0) + r["loss"]
    L = L.reshape(B, starts)
    j = np.argmin(L, 1)
    pick = np.arange(B) * starts + j
    m = {k: v[pick] for k, v in r["metrics"].items()}
    return dict(u=r["u"][pick], metrics=m, success=success(m, t), seconds=r["seconds"])
