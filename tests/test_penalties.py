"""Each penalty is 0 on a good design and > 0 (finite, nonzero gradient) on a bad one."""
from functools import lru_cache

import numpy as np
import tensorflow as tf

from plasmoforge.metrics_np import OUT_OF_RANGE, SECOND_DIP, SHALLOW, measure_batch
from plasmoforge.metrics_tf import evaluate_tf, find_windows
from plasmoforge.penalties import penalties
from plasmoforge.sampler import sample_designs


@lru_cache(maxsize=1)
def _pool(n=2500, seed=0):
    """Random BSA-config designs (all 3 thicknesses matter) with their exact metrics (cached)."""
    from plasmoforge.configs import filter_configs

    rng = np.random.default_rng(seed)
    ids = [c.idx for c in filter_configs(tops=["BSA"])]
    D = sample_designs(rng, n, ids)
    nl, d = D.arrays()
    return D, nl, d, measure_batch(nl, d, D.n_h, D.n_d)


def _pick(flag_test):
    """First pooled design satisfying ``flag_test``."""
    D, nl, d, m = _pool()
    i = int(np.nonzero(flag_test(m))[0][0])
    return nl[i : i + 1], d[i : i + 1], D.n_h[i : i + 1], D.n_d[i : i + 1]


def _pen_and_grad(nl, d, nh, nd):
    win = find_windows(nl, d, nh, nd)
    dv = tf.Variable(d)
    with tf.GradientTape(persistent=True) as tape:
        m = evaluate_tf(nl, dv, nh, nd, win, "I")
        p = penalties(m)
        tot = {k: tf.reduce_sum(v) for k, v in p.items()}
    return {k: (float(tot[k]), tape.gradient(tot[k], dv)) for k in tot}


def test_good_design_zero():
    out = _pen_and_grad(*_pick(lambda m: m["valid"]))
    for k, (v, _) in out.items():
        assert v == 0.0, k


def _check_bad(name, flag):
    out = _pen_and_grad(*_pick(lambda m: (m["reason"] & flag) > 0))
    v, g = out[name]
    g = g.numpy()
    print(name, v, g)
    assert v > 0
    assert np.all(np.isfinite(g)) and np.abs(g).sum() > 0


def test_shallow():
    _check_bad("shallow", SHALLOW)


def test_position():
    _check_bad("position", OUT_OF_RANGE)


def test_second_dip():
    _check_bad("second", SECOND_DIP)
