"""Phase 2.3-2.4: exact metrics vs a brute-force 0.0002 deg grid on random valid designs."""
import numpy as np
import pytest

from sprint.metrics_np import dip_on_grid, measure_batch
from sprint.sampler import sample_designs
from sprint.tmm_np import reflectance, stack

N_DESIGNS = 300


def brute(nl, d, ns, th_c, step=0.0002):
    th = np.arange(th_c, 89.9, step)[None, :]
    R = reflectance(stack(1.51508, nl[None], ns), d[None], th)
    m = dip_on_grid(th, R)
    return m["theta_res"][0], m["R_min"][0], m["fwhm"][0]


def valid_designs(n, seed=0):
    rng = np.random.default_rng(seed)
    got = []
    while sum(len(g[0]) for g in got) < n:
        D = sample_designs(rng, 3000)
        nl, d = D.arrays()
        m = measure_batch(nl, d, D.n_h, D.n_d)
        v = np.nonzero(m["valid"])[0]
        got.append((nl[v], d[v], D.n_h[v], D.n_d[v], {k: m[k][v] for k in m}))
    cat = lambda i: np.concatenate([g[i] for g in got])[:n]
    mets = {k: np.concatenate([g[4][k] for g in got])[:n] for k in got[0][4]}
    return cat(0), cat(1), cat(2), cat(3), mets


@pytest.mark.slow
def test_metrics_vs_bruteforce():
    nl, d, nh, nd, m = valid_designs(N_DESIGNS)
    dth, dR, dF, dS = [], [], [], []
    for i in range(N_DESIGNS):
        t, r, f = brute(nl[i], d[i], nh[i], m["theta_c"][i])
        td, _, _ = brute(nl[i], d[i], nd[i], m["theta_c_d"][i])
        dth.append(abs(t - m["theta_res"][i]))
        dR.append(abs(r - m["R_min"][i]))
        dF.append(abs(f - m["fwhm"][i]) / f)
        dS.append(abs((td - t) / (nd[i] - nh[i]) - m["S"][i]))
    dth, dR, dF, dS = map(np.array, (dth, dR, dF, dS))
    print(f"max|dtheta|={dth.max():.2e} deg  max|dRmin|={dR.max():.2e}  max FWHM rel={dF.max():.2e}  "
          f"max|dS|={dS.max():.3f} deg/RIU  (FWHM range {m['fwhm'].min():.4f}-{m['fwhm'].max():.3f})")
    assert dth.max() <= 5e-4
    assert dF.max() <= 5e-3
    assert dR.max() <= 1e-3
