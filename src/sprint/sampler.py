"""Random design sampler (CLAUDE.md 5.1) and helpers that turn config ids + thicknesses into TMM arrays."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .configs import all_configs, index_table, mono_table
from .settings import physics


@dataclass
class Designs:
    """A batch of designs: config id, continuous thicknesses (nm) and sample indices."""

    cfg: np.ndarray       # (B,) int config index
    d_buffer: np.ndarray
    d_metal: np.ndarray
    d_bsa: np.ndarray     # ignored by 2D configs
    n_h: np.ndarray
    n_d: np.ndarray

    def __len__(self) -> int:
        return len(self.cfg)

    def subset(self, idx) -> "Designs":
        return Designs(*[getattr(self, f)[idx] for f in self.__dataclass_fields__])

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """(layers_n (B,3) complex, d (B,3) nm) for the TMM."""
        return design_arrays(self.cfg, self.d_buffer, self.d_metal, self.d_bsa)


def design_arrays(cfg, d_buffer, d_metal, d_bsa):
    """Layer indices (B,3) and thicknesses (B,3); 2D top thickness = L x monolayer."""
    cfg = np.asarray(cfg, int)
    nl = index_table()[cfg]
    mono = mono_table()[cfg]
    d_top = np.where(mono > 0, mono, d_bsa)
    d = np.stack([np.asarray(d_buffer, float) * np.ones(len(cfg)),
                  np.asarray(d_metal, float) * np.ones(len(cfg)), d_top], 1)
    return nl, d


def sample_thicknesses(rng: np.random.Generator, n: int):
    """Uniform thicknesses inside the B4 bounds."""
    b = physics()["bounds_nm"]
    return (rng.uniform(*b["buffer"], n), rng.uniform(*b["metal"], n), rng.uniform(*b["bsa"], n))


def sample_indices(rng: np.random.Generator, n: int, nh_range=(1.33, 1.41), dn_range=(0.002, 0.04),
                   nd_range=(1.33, 1.42)):
    """n_h ~ U(1.33,1.41), |dn| ~ U(0.002,0.04) with random sign, n_d kept in [1.33, 1.42] (resampled)."""
    n_h = rng.uniform(*nh_range, n)
    n_d = np.empty(n)
    todo = np.arange(n)
    while len(todo):
        dn = rng.uniform(*dn_range, len(todo)) * rng.choice([-1.0, 1.0], len(todo))
        cand = n_h[todo] + dn
        ok = (cand >= nd_range[0]) & (cand <= nd_range[1])
        n_d[todo[ok]] = cand[ok]
        todo = todo[~ok]
    return n_h, n_d


def sample_designs(rng: np.random.Generator, n: int, cfg_ids=None) -> Designs:
    """n random designs; config ids drawn uniformly from ``cfg_ids`` (default: all 372)."""
    cfg_ids = np.arange(len(all_configs())) if cfg_ids is None else np.asarray(cfg_ids)
    cfg = rng.choice(cfg_ids, n) if len(cfg_ids) > 1 else np.full(n, cfg_ids[0])
    db, dm, dbsa = sample_thicknesses(rng, n)
    n_h, n_d = sample_indices(rng, n)
    return Designs(cfg.astype(int), db, dm, dbsa, n_h, n_d)
