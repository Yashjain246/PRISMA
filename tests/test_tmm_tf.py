"""Phase 3.2-3.3: TF TMM parity with NumPy and gradient check against finite differences."""
import numpy as np
import tensorflow as tf

from sprint.configs import all_configs
from sprint.sampler import design_arrays, sample_designs
from sprint.tmm_np import reflectance as R_np
from sprint.tmm_np import stack
from sprint.tmm_tf import reflectance as R_tf

N_PRISM = 1.51508


def parity_designs(rng, n=1000):
    """Random project designs plus extreme cases."""
    D = sample_designs(rng, n - 6)
    nl, d = D.arrays()
    ns = D.n_h
    cfgs = all_configs()
    # extremes: 2500 nm buffer, 15 nm metal, 5-layer 2D tops, 50 nm metal
    ext = [i for i, c in enumerate(cfgs) if c.layers == 5][:4] + [0, 1]
    nl_e, d_e = design_arrays(np.array(ext), np.full(6, 2500.0), np.array([15, 15, 15, 15, 50, 50.0]),
                              np.full(6, 10.0))
    nl = np.concatenate([nl, nl_e])
    d = np.concatenate([d, d_e])
    ns = np.concatenate([ns, np.array([1.33, 1.42, 1.37, 1.41, 1.33, 1.42])])
    return stack(N_PRISM, nl, ns), d


def test_parity():
    rng = np.random.default_rng(0)
    n, d = parity_designs(rng)
    th = np.concatenate([np.linspace(40, 89.9, 399), [89.9]])[None, :].repeat(len(n), 0)
    Rn = R_np(n, d, th)
    Rt = R_tf(tf.constant(n), tf.constant(d), tf.constant(th)).numpy()
    err = np.abs(Rn - Rt).max()
    print(f"max |R_tf - R_np| = {err:.2e}")
    assert err <= 1e-10


def test_gradient_fd():
    """Reverse-mode dR/dd vs central finite differences (h = 1e-4 nm).

    A float64 finite difference has noise ~1e-15/h ~ 1e-11, which swamps small gradients
    (error falls 10x when h grows 10x; see DECISIONS.md 3.3). The FD reference is therefore
    evaluated in 30-digit mpmath on a random subsample of 3000 (design, angle, layer) points with
    |dR/dd| > 1e-10. The TF gradient itself has an absolute float64 floor ~5e-13 (in the flat R ~ 1
    region), so the relative test uses points with |dR/dd| > 1e-8 and an absolute test covers all
    sampled points. Relative thresholds (median 1e-6, p99 1e-4) and h are the plan's.
    """
    from test_tmm_np import reflectance_mp

    rng = np.random.default_rng(1)
    n, d = parity_designs(rng, 200)
    th = np.linspace(60, 89.9, 120)[None, :].repeat(len(n), 0)
    dv = tf.Variable(d)
    with tf.GradientTape() as tape:
        R = R_tf(tf.constant(n), dv, tf.constant(th))
    jac = tape.batch_jacobian(R, dv).numpy()  # (B, A, 3)
    b, a, k = np.nonzero(np.abs(jac) > 1e-10)
    pick = rng.choice(len(b), 3000, replace=False)
    h = 1e-4
    rel = []
    for i in pick:
        dp, dm = d[b[i]].copy(), d[b[i]].copy()
        dp[k[i]] += h
        dm[k[i]] -= h
        fd = (reflectance_mp(n[b[i]], dp, th[b[i], a[i]], dps=30)
              - reflectance_mp(n[b[i]], dm, th[b[i], a[i]], dps=30)) / (2 * h)
        ad = jac[b[i], a[i], k[i]]
        rel.append((abs(ad - fd) / abs(ad), abs(ad - fd), abs(ad)))
    rel = np.array(rel)
    big = rel[:, 2] > 1e-8
    r = rel[big, 0]
    med, p99 = np.median(r), np.percentile(r, 99)
    print(f"gradient rel err (mpmath FD, |g|>1e-8): median {med:.2e}, p99 {p99:.2e}, n={big.sum()}; "
          f"all points: median rel {np.median(rel[:, 0]):.2e}, abs err p99 {np.percentile(rel[:, 1], 99):.2e}")
    assert med <= 1e-6
    assert p99 <= 1e-4
    assert np.percentile(rel[~big, 1], 99) <= 1e-11  # absolute floor where gradients are tiny
