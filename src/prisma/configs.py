"""Discrete design configurations.

A configuration fixes the materials: buffer, metal, top material and (for 2D tops) the number of
layers L. Continuous thicknesses (buffer, metal, BSA) are chosen by the network.

Stack order: prism / buffer / metal / top / sample. For a 2D top the top thickness is
``L * monolayer``; for BSA it is the continuous BSA thickness.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np

from .materials import load_materials
from .settings import physics


@dataclass(frozen=True)
class Config:
    """One discrete material configuration."""

    idx: int
    buffer: str
    metal: str
    top: str
    layers: int  # 2D layer count (1..5); 0 for BSA

    @property
    def is_2d(self) -> bool:
        return self.layers > 0

    @property
    def combo(self) -> str:
        """Material combination name (ignores layer count), e.g. ``MgF2/Ag/WS2``."""
        return f"{self.buffer}/{self.metal}/{self.top}"

    @property
    def name(self) -> str:
        return self.combo + (f"x{self.layers}" if self.is_2d else "")


@lru_cache(maxsize=None)
def all_configs() -> tuple[Config, ...]:
    """The full enumeration: buffers x metals x ({BSA} + 2D x L)."""
    p = physics()
    out: list[Config] = []
    for b in p["buffers"]:
        for m in p["metals"]:
            for t in p["top_materials"]:
                if t == "BSA":
                    out.append(Config(len(out), b, m, t, 0))
                else:
                    for L in range(1, p["max_2d_layers"] + 1):
                        out.append(Config(len(out), b, m, t, L))
    return tuple(out)


ONEHOT_DIM = 4 + 3 + 7 + 1


def onehot(cfg: Config) -> np.ndarray:
    """Encoding: buffer one-hot (4) + metal one-hot (3) + top one-hot (7) + L/5 (0 for BSA)."""
    p = physics()
    v = np.zeros(ONEHOT_DIM)
    v[p["buffers"].index(cfg.buffer)] = 1
    v[4 + p["metals"].index(cfg.metal)] = 1
    v[7 + p["top_materials"].index(cfg.top)] = 1
    v[14] = cfg.layers / p["max_2d_layers"]
    return v


def onehot_matrix(cfgs: Sequence[Config] | None = None) -> np.ndarray:
    """Stacked encodings, shape (n_configs, 15)."""
    cfgs = all_configs() if cfgs is None else cfgs
    return np.stack([onehot(c) for c in cfgs])


def layer_indices(cfg: Config) -> np.ndarray:
    """Complex indices of the 3 internal layers [buffer, metal, top]."""
    mats = load_materials()
    return np.array([mats[cfg.buffer].n, mats[cfg.metal].n, mats[cfg.top].n], dtype=np.complex128)


def top_thickness(cfg: Config, d_bsa: float | np.ndarray = 0.0) -> float | np.ndarray:
    """Top-layer thickness: BSA -> d_bsa; 2D -> L x monolayer."""
    if cfg.is_2d:
        mono = load_materials()[cfg.top].monolayer_nm
        return cfg.layers * mono + 0.0 * np.asarray(d_bsa)
    return d_bsa


def thicknesses(cfg: Config, d_buffer, d_metal, d_bsa=6.0) -> np.ndarray:
    """Thickness array (..., 3) = [buffer, metal, top] in nm (broadcast over inputs)."""
    d_buffer, d_metal, d_bsa = np.broadcast_arrays(
        np.asarray(d_buffer, float), np.asarray(d_metal, float), np.asarray(d_bsa, float)
    )
    return np.stack([d_buffer, d_metal, np.asarray(top_thickness(cfg, d_bsa), float)], axis=-1)


@lru_cache(maxsize=None)
def _tables() -> tuple[np.ndarray, np.ndarray]:
    nl = np.stack([layer_indices(c) for c in all_configs()])
    mono = np.array([float(top_thickness(c, 0.0)) for c in all_configs()])
    nl.flags.writeable = False
    mono.flags.writeable = False
    return nl, mono


def index_table(cfgs: Sequence[Config] | None = None) -> np.ndarray:
    """Layer indices per config, shape (n_configs, 3) complex128."""
    if cfgs is None:
        return _tables()[0]
    return np.stack([layer_indices(c) for c in cfgs])


def mono_table(cfgs: Sequence[Config] | None = None) -> np.ndarray:
    """Fixed 2D top thickness per config (0 for BSA), shape (n_configs,)."""
    if cfgs is None:
        return _tables()[1]
    return np.array([float(top_thickness(c, 0.0)) for c in cfgs])


def filter_configs(
    buffers: Iterable[str] | None = None,
    metals: Iterable[str] | None = None,
    tops: Iterable[str] | None = None,
    layers: Iterable[int] | None = None,
) -> list[Config]:
    """Configs restricted to the given materials (None = no restriction)."""
    def ok(val, allowed):
        return allowed is None or val in set(allowed)

    return [
        c
        for c in all_configs()
        if ok(c.buffer, buffers) and ok(c.metal, metals) and ok(c.top, tops)
        and (layers is None or not c.is_2d or c.layers in set(layers))
    ]


def by_name(name: str) -> Config:
    """Look up a config by its ``name`` (e.g. ``MgF2/Ag/WS2x2`` or ``MgF2/Ag/BSA``)."""
    for c in all_configs():
        if c.name == name:
            return c
    raise KeyError(name)
