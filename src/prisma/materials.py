"""Materials library and sample presets.

Complex refractive indices at 633 nm come from ``configs/materials.yaml``; sample presets from
``configs/samples.yaml``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .settings import load_yaml


@dataclass(frozen=True)
class Material:
    """One material: complex index n at 633 nm, role, optional monolayer thickness (2D only)."""

    name: str
    role: str
    n: complex
    monolayer_nm: float | None
    source: str
    verified: bool


@lru_cache(maxsize=None)
def load_materials() -> dict[str, Material]:
    """All materials in ``configs/materials.yaml`` keyed by name."""
    raw = load_yaml("materials.yaml")["materials"]
    out = {}
    for name, m in raw.items():
        out[name] = Material(
            name=name,
            role=m["role"],
            n=complex(m["n_real"], m["n_imag"]),
            monolayer_nm=None if m["monolayer_nm"] is None else float(m["monolayer_nm"]),
            source=str(m["source"]),
            verified=bool(m["verified"]),
        )
    return out


def index(name: str) -> complex:
    """Complex refractive index of a material at 633 nm."""
    return load_materials()[name].n


def bk7_sellmeier(wavelength_um: float) -> float:
    """Schott N-BK7 Sellmeier refractive index (wavelength in micrometres)."""
    B = (1.03961212, 0.231792344, 1.01046945)
    C = (0.00600069867, 0.0200179144, 103.560653)
    l2 = wavelength_um**2
    return float(np.sqrt(1 + sum(b * l2 / (l2 - c) for b, c in zip(B, C))))


@dataclass(frozen=True)
class Sample:
    """A healthy -> diseased sample preset."""

    name: str
    n_healthy: float
    n_diseased: float
    source: str


def load_samples() -> dict[str, Sample]:
    """All presets in ``configs/samples.yaml`` keyed by name."""
    raw = load_yaml("samples.yaml")["samples"]
    return {
        k: Sample(k, float(v["n_healthy"]), float(v["n_diseased"]), str(v["source"]))
        for k, v in raw.items()
    }
