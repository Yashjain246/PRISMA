"""Training of the inverse network.

Stage A: supervised warm start, MSE on normalised thickness labels (BSA label masked for 2D configs).
Stage B: training through the optics: NN -> thicknesses -> windows (NumPy) -> TF TMM -> differentiable
metrics -> loss (+ penalties); Adam with cosine decay, global-norm clipping 1.0; early stopping on the
validation success rate measured with exact NumPy metrics on a fixed subset.

Run: ``python -m plasmoforge.train --config configs/train.yaml [--out runs/<name>] [--smoke]``.
All settings live in the YAML; command-line ``--set key=value`` overrides single entries.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from .data import Normalizer, continuous_inputs, features, labels, load_dataset, load_splits, make_splits, targets
from .model import build_model, unit_to_thickness
from .physics_loss import LossConfig, physics_loss, windows_for
from .settings import DATA, ROOT
from .success import success, summarize


DROP = {"theta_c": False}  # set from the run config (ablation 8.3)


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def log(path: Path, msg: str):
    print(msg, flush=True)
    with open(path / "log.txt", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def predict_unit(model, X, heads_pick: str = "first", bs: int = 4096) -> np.ndarray:
    """Unit thicknesses (B, 3) (or (B, H, 3) if ``heads_pick == 'all'``)."""
    out = np.concatenate([model(X[i : i + bs], training=False).numpy() for i in range(0, len(X), bs)])
    if out.ndim == 3 and heads_pick == "first":
        out = out[:, 0]
    return out.astype(np.float64)


def exact_eval(model, data, idx, norm, n_jobs, heads=1):
    """Exact metrics of NN-only proposals for rows ``idx`` (best head by exact loss if multi-head)."""
    X = features(data, idx, norm, DROP["theta_c"])
    t = targets(data, idx)
    U = predict_unit(model, X, "all" if heads > 1 else "first")
    if heads == 1:
        d = unit_to_thickness(U, t["cfg"]).numpy()
        win = windows_for(d, t, n_jobs)
        return win.exact, t, U
    from .success import target_loss

    best = None
    for h in range(heads):
        d = unit_to_thickness(U[:, h], t["cfg"]).numpy()
        ex = windows_for(d, t, n_jobs).exact
        L = target_loss(ex, t)
        if best is None:
            best, bL, bU = ex, L, U[:, h].copy()
        else:
            b = L < bL
            for k in best:
                best[k] = np.where(b, ex[k], best[k])
            bU[b] = U[b, h]
            bL = np.minimum(L, bL)
    return best, t, bU


def stage_a(model, data, sp, norm, cfg, out):
    """Supervised warm start."""
    a = cfg["stage_a"]
    Xtr, (Ytr, Mtr) = features(data, sp["train"], norm, DROP["theta_c"]), labels(data, sp["train"])
    Xva, (Yva, Mva) = features(data, sp["val"], norm, DROP["theta_c"]), labels(data, sp["val"])
    opt = tf.keras.optimizers.Adam(a["lr"])
    heads = cfg["model"].get("heads", 1)

    @tf.function
    def step(x, y, m):
        with tf.GradientTape() as tape:
            p = model(x, training=True)
            if heads > 1:  # min over heads (several valid designs per target)
                e = tf.reduce_sum(m[:, None] * (p - y[:, None]) ** 2, -1) / tf.reduce_sum(m, -1, keepdims=True)
                loss = tf.reduce_mean(tf.reduce_min(e, 1))
            else:
                loss = tf.reduce_sum(m * (p - y) ** 2) / tf.reduce_sum(m)
        g = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss

    def val_mse():
        p = model(Xva, training=False).numpy()
        if heads > 1:
            e = (Mva[:, None] * (p - Yva[:, None]) ** 2).sum(-1) / Mva.sum(-1, keepdims=True)
            return float(e.min(1).mean())
        return float((Mva * (p - Yva) ** 2).sum() / Mva.sum())

    best, best_w, bad = np.inf, None, 0
    rng = np.random.default_rng(cfg["seed"])
    hist = []
    for ep in range(a["epochs"]):
        perm = rng.permutation(len(Xtr))
        tl = [float(step(Xtr[perm[i : i + a["batch"]]], Ytr[perm[i : i + a["batch"]]], Mtr[perm[i : i + a["batch"]]]))
              for i in range(0, len(perm), a["batch"])]
        v = val_mse()
        hist.append(dict(stage="A", epoch=ep, train_mse=np.mean(tl), val_mse=v))
        log(out, f"[A] epoch {ep:3d} train {np.mean(tl):.5f} val {v:.5f}")
        if v < best - 1e-5:
            best, best_w, bad = v, model.get_weights(), 0
        else:
            bad += 1
            if bad >= a["patience"]:
                break
    model.set_weights(best_w)
    return hist


def stage_b(model, data, sp, norm, cfg, out, val_idx):
    """Training through the optics model."""
    b = cfg["stage_b"]
    lc = LossConfig(**{k: v for k, v in cfg["loss"].items()})
    heads = cfg["model"].get("heads", 1)
    tr = sp["train"]
    # max_train: each epoch uses a fresh random subset of this size (time budget), so successive
    # epochs still cover the whole training set
    n_ep = min(b.get("max_train") or len(tr), len(tr))
    steps_per_epoch = max(1, n_ep // b["batch"])
    total = steps_per_epoch * b["epochs"]
    sched = tf.keras.optimizers.schedules.CosineDecay(b["lr"], total, alpha=0.05)
    opt = tf.keras.optimizers.Adam(sched)
    Xtr_all = features(data, tr, norm, DROP["theta_c"])
    rng = np.random.default_rng(cfg["seed"] + 1)
    best, best_w, bad, hist = -1.0, model.get_weights(), 0, []
    tau0, kappa0 = lc.tau, lc.kappa

    def evaluate(ep):
        ex, t, _ = exact_eval(model, data, val_idx, norm, cfg["n_jobs"], heads)
        s = summarize(ex, t, name="val")
        return s

    s0 = evaluate(-1)
    log(out, f"[B] start: val success {s0['success']:.4f} valid {s0['valid']:.3f} "
             f"dS {s0['med_rel_dS']:.4f} dF {s0['med_rel_dFWHM']:.4f} dR {s0['med_abs_dRmin']:.4f}")
    best = s0["success"]
    hist.append(dict(stage="B", epoch=-1, **s0))
    t_start = time.time()
    for ep in range(b["epochs"]):
        if lc.variant == "S" and b.get("anneal", False):  # anneal soft temperatures downwards
            f = 1.0 - 0.75 * ep / max(1, b["epochs"] - 1)
            lc.tau, lc.kappa = tau0 * f, kappa0 * f
        perm = rng.permutation(len(tr))[:n_ep]
        losses, t_ep = [], time.time()
        # full batches only: a fixed shape means XLA compiles the TMM once
        for i in range(0, max(1, len(perm) - b["batch"] + 1), b["batch"]):
            rows = tr[perm[i : i + b["batch"]]]
            x = Xtr_all[perm[i : i + b["batch"]]]
            t = targets(data, rows)
            with tf.GradientTape() as tape:
                u = model(x, training=True)
                if heads > 1:
                    Ls = []
                    for h in range(heads):
                        d = unit_to_thickness(u[:, h], t["cfg"])
                        Lh, _ = physics_loss(d, t, lc, n_jobs=cfg["n_jobs"])
                        Ls.append(Lh)
                    L = tf.reduce_min(tf.stack(Ls, 1), 1)
                else:
                    d = unit_to_thickness(u, t["cfg"])
                    L, _ = physics_loss(d, t, lc, n_jobs=cfg["n_jobs"])
                loss = tf.reduce_mean(L)
            g = tape.gradient(loss, model.trainable_variables)
            g = [tf.where(tf.math.is_finite(x_), x_, tf.zeros_like(x_)) for x_ in g]
            g, _ = tf.clip_by_global_norm(g, 1.0)
            opt.apply_gradients(zip(g, model.trainable_variables))
            losses.append(float(loss))
            if time.time() - t_start > b["max_minutes"] * 60:
                break
        msg = f"[B] epoch {ep:3d} loss {np.mean(losses):.4f} ({time.time() - t_ep:.0f}s, {len(losses)} steps)"
        if (ep + 1) % b["eval_every"] == 0 or ep == b["epochs"] - 1 or time.time() - t_start > b["max_minutes"] * 60:
            s = evaluate(ep)
            hist.append(dict(stage="B", epoch=ep, train_loss=np.mean(losses), **s))
            msg += (f" | val success {s['success']:.4f} valid {s['valid']:.3f} dS {s['med_rel_dS']:.4f} "
                    f"dF {s['med_rel_dFWHM']:.4f} dR {s['med_abs_dRmin']:.4f}")
            if s["success"] > best:
                best, best_w, bad = s["success"], model.get_weights(), 0
                model.save_weights(str(out / "best_b.weights.h5"))
            else:
                bad += 1
        else:
            hist.append(dict(stage="B", epoch=ep, train_loss=np.mean(losses)))
        log(out, msg)
        if bad >= b["patience"] or time.time() - t_start > b["max_minutes"] * 60:
            break
    model.set_weights(best_w)
    return hist, best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "train.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. stage_b.lr=1e-4")
    ap.add_argument("--init", default=None, help="weights file to start Stage B from (skips Stage A)")
    ap.add_argument("--dataset", default="dataset")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    for s in a.set:
        k, v = s.split("=", 1)
        node = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            node = node[kk]
        node[ks[-1]] = yaml.safe_load(v)
    if a.smoke:
        cfg["stage_a"]["epochs"], cfg["stage_b"]["epochs"] = 2, 1
        cfg["stage_b"]["max_train"], cfg["val_subset"] = 512, 256
        cfg["stage_b"]["eval_every"] = 1
    out = Path(a.out or ROOT / "runs" / cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    set_seeds(cfg["seed"])
    DROP["theta_c"] = bool(cfg.get("drop_theta_c", False))
    data = load_dataset(a.dataset)
    sp_path = DATA / f"{a.dataset}_splits.npz"
    sp = load_splits(a.dataset) if sp_path.exists() else make_splits(data, a.dataset)
    norm_path = DATA / f"{a.dataset}_norm.json"
    if norm_path.exists():
        norm = Normalizer.load(norm_path)
    else:
        tr = sp["train"]
        norm = Normalizer.fit(continuous_inputs(data["S"][tr], data["fwhm"][tr], data["R_min"][tr],
                                                data["n_h"][tr], data["n_d"][tr], data["theta_c"][tr]))
        norm.save(norm_path)
    val_idx = np.random.default_rng(123).choice(sp["val"], min(cfg["val_subset"], len(sp["val"])), replace=False)
    m = cfg["model"]
    model = build_model(m["width"], m["depth"], m.get("layernorm", False), m.get("residual", False),
                        m.get("heads", 1), cfg["seed"])
    hist = []
    t0 = time.time()
    if a.init:
        model.load_weights(a.init)
    elif cfg["stage_a"]["epochs"] > 0:
        hist += stage_a(model, data, sp, norm, cfg, out)
        model.save_weights(str(out / "stage_a.weights.h5"))
    log(out, f"stage A done in {time.time() - t0:.0f}s")
    if cfg["stage_b"]["epochs"] > 0:
        hb, best = stage_b(model, data, sp, norm, cfg, out, val_idx)
        hist += hb
    model.save_weights(str(out / "final.weights.h5"))
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    ex, t, _ = exact_eval(model, data, val_idx, norm, cfg["n_jobs"], m.get("heads", 1))
    s = summarize(ex, t, name=cfg["name"])
    s["minutes"] = (time.time() - t0) / 60
    (out / "val_summary.json").write_text(json.dumps(s, indent=1))
    log(out, f"final val: {json.dumps(s)}")
    return s


if __name__ == "__main__":
    main()
