"""Phase 1.4: configuration enumerator."""
import numpy as np

from sprint.configs import all_configs, by_name, filter_configs, onehot_matrix, thicknesses
from sprint.materials import load_materials


def test_count_and_unique():
    cfgs = all_configs()
    assert len(cfgs) == 372
    oh = onehot_matrix()
    assert oh.shape == (372, 15)
    assert len({tuple(r) for r in oh}) == 372
    assert len({c.name for c in cfgs}) == 372
    assert len({c.combo for c in cfgs}) == 84


def test_2d_thickness():
    mats = load_materials()
    c = by_name("MgF2/Ag/WS2x3")
    d = thicknesses(c, 1500, 30, 6.0)
    assert np.allclose(d, [1500, 30, 3 * mats["WS2"].monolayer_nm])
    c = by_name("LiF/Au/BSA")
    assert np.allclose(thicknesses(c, 1000, 20, 4.0), [1000, 20, 4.0])


def test_filter():
    assert len(filter_configs(metals=["Ag"])) == 124
    assert len(filter_configs(tops=["BSA"])) == 12
    assert len(filter_configs(buffers=["MgF2"], metals=["Ag", "Au"], tops=["BSA", "WS2"], layers=[1])) == 4
