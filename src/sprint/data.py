"""Dataset access, splits (Phase 5.3) and the NN input pipeline (Phase 7.1).

NN inputs: [S_t, log FWHM_t, R_min,t, n_h, n_d, θ_c] (standardised with train-set statistics, saved to
``data/norm.json``) + config one-hot (15). Labels: thicknesses normalised to [0, 1] inside the B4 bounds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .configs import mono_table, onehot_matrix
from .settings import DATA, load_yaml, physics

CONT = ["S", "log_fwhm", "R_min", "n_h", "n_d", "theta_c"]


def load_dataset(name: str = "dataset") -> dict[str, np.ndarray]:
    z = np.load(DATA / f"{name}.npz")
    return {k: z[k] for k in z.files}


def make_splits(data: dict, name: str = "dataset") -> dict[str, np.ndarray]:
    """80/10/10 random split stratified by configuration; saved to data/<name>_splits.npz."""
    sp = load_yaml("dataset.yaml")["splits"]
    rng = np.random.default_rng(sp["seed"])
    out = {"train": [], "val": [], "test": []}
    for c in np.unique(data["cfg"]):
        idx = rng.permutation(np.nonzero(data["cfg"] == c)[0])
        n = len(idx)
        n_tr, n_va = int(round(sp["train"] * n)), int(round(sp["val"] * n))
        out["train"].append(idx[:n_tr])
        out["val"].append(idx[n_tr : n_tr + n_va])
        out["test"].append(idx[n_tr + n_va :])
    out = {k: np.sort(np.concatenate(v)) for k, v in out.items()}
    np.savez(DATA / f"{name}_splits.npz", **out)
    return out


def load_splits(name: str = "dataset") -> dict[str, np.ndarray]:
    z = np.load(DATA / f"{name}_splits.npz")
    return {k: z[k] for k in z.files}


def bounds() -> np.ndarray:
    """(3, 2) thickness bounds [buffer, metal, bsa] in nm."""
    b = physics()["bounds_nm"]
    return np.array([b["buffer"], b["metal"], b["bsa"]], float)


def continuous_inputs(S, fwhm, R_min, n_h, n_d, theta_c) -> np.ndarray:
    return np.stack([S, np.log(fwhm), R_min, n_h, n_d, theta_c], 1).astype(np.float64)


@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    def __call__(self, x):
        return (x - self.mean) / self.std

    def save(self, path=DATA / "norm.json"):
        path.write_text(json.dumps(dict(cols=CONT, mean=self.mean.tolist(), std=self.std.tolist())))

    @classmethod
    def load(cls, path=DATA / "norm.json"):
        j = json.loads(path.read_text())
        return cls(np.array(j["mean"]), np.array(j["std"]))

    @classmethod
    def fit(cls, x):
        return cls(x.mean(0), x.std(0) + 1e-12)


def features(data: dict, idx, norm: Normalizer, drop_theta_c: bool = False) -> np.ndarray:
    """Float32 NN inputs for rows ``idx``: standardised continuous targets + config one-hot.
    ``drop_theta_c`` (ablation 8.3) zeroes the standardised critical-angle input (column 5)."""
    cont = continuous_inputs(data["S"][idx], data["fwhm"][idx], data["R_min"][idx], data["n_h"][idx],
                             data["n_d"][idx], data["theta_c"][idx])
    oh = onehot_matrix()[data["cfg"][idx]]
    z = norm(cont)
    if drop_theta_c:
        z[:, CONT.index("theta_c")] = 0.0
    return np.concatenate([z, oh], 1).astype(np.float32)


def labels(data: dict, idx) -> np.ndarray:
    """Normalised thickness labels in [0, 1] (B, 3) and a mask (BSA label unused for 2D configs)."""
    b = bounds()
    d = np.stack([data["d_buffer"][idx], data["d_metal"][idx], data["d_bsa"][idx]], 1)
    y = (d - b[:, 0]) / (b[:, 1] - b[:, 0])
    mask = np.ones_like(y)
    mask[:, 2] = (mono_table()[data["cfg"][idx]] == 0).astype(float)
    return y.astype(np.float32), mask.astype(np.float32)


def targets(data: dict, idx) -> dict[str, np.ndarray]:
    """Target metrics + sample info for rows ``idx`` (float64)."""
    return dict(cfg=data["cfg"][idx], S=data["S"][idx], fwhm=data["fwhm"][idx], R_min=data["R_min"][idx],
                n_h=data["n_h"][idx], n_d=data["n_d"][idx], theta_c=data["theta_c"][idx])
