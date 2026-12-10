"""Exact metrics vs a brute-force 0.0002 deg grid on random valid designs."""
import numpy as np
import pytest

from plasmoforge.metrics_np import dip_on_grid, measure_batch
from plasmoforge.sampler import sample_designs
from plasmoforge.tmm_np import reflectance, stack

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


def test_mode_hop_flagged():
    """A healthy/diseased pair whose dips are different modes (dataset row with S ~ 2957 deg/RIU)
    must be invalid (MODE_HOP); the same stack with a small index step stays valid."""
    from plasmoforge.configs import all_configs, layer_indices, thicknesses
    from plasmoforge.metrics_np import MODE_HOP

    cfg = all_configs()[310]
    assert cfg.name == "TeflonAF/Ag/BSA"
    nl = layer_indices(cfg)[None]
    d = thicknesses(cfg, 598.6192677491175, 37.45023478304111, 7.091597583476316)[None]
    hop = measure_batch(nl, d, 1.3630764368059642, 1.369244178930793)
    assert hop["reason"][0] & MODE_HOP and not hop["valid"][0]
    assert hop["nonlin"][0] > 0.2
    # valid dataset row (MgF2/Ag/BSA): continuous shift
    good_cfg = [c for c in all_configs() if c.name == "MgF2/Ag/BSA"][0]
    g = measure_batch(layer_indices(good_cfg)[None], thicknesses(good_cfg, 623.4590257412146, 44.3051218910446, 2.092403437724845)[None],
                      1.3300653539367413, 1.3531938712233782)
    assert g["valid"][0] and g["nonlin"][0] < 0.1


def test_ripple_not_counted_as_second_dip():
    """A shallow ripple near the critical angle (R ~ 0.95) whose refinement window contains the main dip must
    not be reported as a second dip as deep as the main one (bug found by scripts/stress_test.py, case E3)."""
    from plasmoforge.configs import by_name
    from plasmoforge.metrics_np import measure

    m = measure(by_name("LiF/Ag/BSA"), 2015.17, 21.56, 2.304, n_h=1.36, n_d=1.42)
    assert m["valid"], m["reason_text"]
    assert m["depth2"] < 0.1 * (1 - m["R_min"])          # the ripple is ~5 % of the main depth
    assert abs(m["theta2"] - m["theta_res"]) > 1.0       # and sits ~1.5 deg away, not on the main dip


def test_ripple_picked_as_main_candidate():
    """Variant: the near-critical-angle ripple's candidate refines onto the main dip marginally deeper than the
    true main candidate and is picked as 'main'; the main dip's coarse minimum must then not be reported as a
    second dip (stress test case E11, rank 5)."""
    from plasmoforge.configs import by_name
    from plasmoforge.metrics_np import measure

    m = measure(by_name("MgF2/Ag/WS2x1"), 1408.57, 16.22, 0.8, n_h=1.376, n_d=1.39)
    assert m["valid"], m["reason_text"]
    assert m["depth2"] < 0.1 * (1 - m["R_min"])
