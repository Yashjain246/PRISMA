"""Phase 1.1-1.3: materials, BK7 Sellmeier, sample presets."""
import numpy as np

from sprint.materials import bk7_sellmeier, load_materials, load_samples


def test_all_materials_load():
    mats = load_materials()
    assert len(mats) == 15
    roles = {"prism", "metal", "buffer", "top", "top2d"}
    for m in mats.values():
        assert isinstance(m.n, complex)
        assert m.role in roles
        assert 0 <= m.n.imag < 10 and 0 < m.n.real < 6
        if m.role == "top2d":
            assert m.monolayer_nm is not None and 0.2 < m.monolayer_nm < 1.5
        else:
            assert m.monolayer_nm is None
        if m.role in ("buffer", "prism"):
            assert m.n.imag == 0 and 1.2 < m.n.real < 1.6
        if m.role == "metal":
            assert m.n.imag > 3 and m.n.real < 0.5
    assert sum(m.role == "top2d" for m in mats.values()) == 6
    assert sum(m.role == "buffer" for m in mats.values()) == 4
    assert sum(m.role == "metal" for m in mats.values()) == 3


def test_bk7_sellmeier():
    n = bk7_sellmeier(0.633)
    assert abs(n - 1.51508) < 1e-4
    assert abs(load_materials()["BK7"].n.real - n) < 1e-4


def test_samples():
    s = load_samples()
    assert len(s) == 10
    for v in s.values():
        assert 1.33 <= v.n_healthy <= 1.42 and 1.33 <= v.n_diseased <= 1.42
        assert v.n_healthy != v.n_diseased
    assert s["malaria_schizont"].n_diseased < s["malaria_schizont"].n_healthy
