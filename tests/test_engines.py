"""The compiled (XLA) reflectance engine gives the same exact metrics as the NumPy reference."""
import numpy as np

import plasmoforge.metrics_np as M
from plasmoforge.sampler import sample_designs


def test_xla_engine_matches_numpy():
    D = sample_designs(np.random.default_rng(7), 400)
    nl, d = D.arrays()
    out = {}
    for engine in ("numpy", "xla"):
        M.set_engine(engine)
        try:
            out[engine] = M.measure_batch(nl, d, D.n_h, D.n_d)
        finally:
            M.set_engine("numpy")
    a, b = out["numpy"], out["xla"]
    assert (a["valid"] == b["valid"]).all()
    v = a["valid"]
    assert v.sum() >= 10
    for k in ("theta_res", "R_min", "fwhm", "S", "theta_res_d", "R_min_d", "fwhm_d", "FoM", "depth2"):
        x, y = a[k][v], b[k][v]
        assert np.allclose(x, y, rtol=1e-8, atol=1e-11), k
