"""Phase 2.1-2.2: NumPy TMM against the ``tmm`` package and basic physics identities."""
import numpy as np
import pytest

from sprint.tmm_np import reflectance

tmm = pytest.importorskip("tmm")

WL = 633.0


def random_stack(rng):
    """Random 5-medium stack: prism / 3 layers / sample (realistic ranges for this project)."""
    prism = rng.uniform(1.45, 1.75)
    kinds = []
    for _ in range(3):
        k = rng.integers(3)
        if k == 0:  # dielectric
            kinds.append(complex(rng.uniform(1.3, 1.6), 0))
        elif k == 1:  # metal
            kinds.append(complex(rng.uniform(0.04, 0.4), rng.uniform(3.0, 5.2)))
        else:  # 2D-like
            kinds.append(complex(rng.uniform(2.3, 5.1), rng.uniform(0.3, 1.4)))
    d = [rng.uniform(300, 2500), rng.uniform(5, 60), rng.uniform(0.3, 10)]
    sample = rng.uniform(1.30, 1.42)
    return np.array([prism, *kinds, sample]), np.array(d)


def reflectance_mp(n, d, theta_deg, wl=WL, dps=50):
    """50-digit reference (mpmath) of the same characteristic-matrix formula, used as a referee."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = dps
    n = [mp.mpc(complex(x)) for x in n]
    k0 = 2 * mp.pi / wl
    b = n[0] * mp.sin(mp.radians(theta_deg))

    def qc(nj):
        c = mp.sqrt(nj**2 - b**2)
        c = -c if mp.im(c) < 0 else c
        return c, c / nj**2

    _, q0 = qc(n[0])
    M = mp.matrix([[1, 0], [0, 1]])
    for j in range(1, len(n) - 1):
        c, q = qc(n[j])
        ph = k0 * d[j - 1] * c
        M = M * mp.matrix([[mp.cos(ph), -1j * mp.sin(ph) / q], [-1j * q * mp.sin(ph), mp.cos(ph)]])
    _, qs = qc(n[-1])
    a = (M[0, 0] + M[0, 1] * qs) * q0
    bb = M[1, 0] + M[1, 1] * qs
    return float(abs((a - bb) / (a + bb)) ** 2)


def test_matches_tmm_package():
    """|R - R_tmm| <= 1e-12 on 200 random stacks, 40-89.9 deg.

    Near 89.9 deg behind a ~2 um evanescent buffer both float64 codes carry ~1e-12 rounding error
    (and ``tmm`` deliberately perturbs near-opaque layers). Where the two differ by more than 1e-12,
    a 50-digit mpmath evaluation decides: ours must then be within 1e-12 of the exact value.
    See DECISIONS.md (2.1).
    """
    rng = np.random.default_rng(0)
    theta = np.linspace(40, 89.9, 60)
    worst, refereed, worst_exact = 0.0, 0, 0.0
    for _ in range(200):
        n, d = random_stack(rng)
        R = reflectance(n, d, theta)
        ref = np.array([
            tmm.coh_tmm("p", list(n), [np.inf, *d, np.inf], np.radians(t), WL)["R"] for t in theta
        ])
        diff = np.abs(R - ref)
        worst = max(worst, diff.max())
        for j in np.nonzero(diff > 1e-12)[0]:
            refereed += 1
            err = abs(R[j] - reflectance_mp(n, d, theta[j]))
            worst_exact = max(worst_exact, err)
            assert err <= 1e-12
    print(f"max |R - R_tmm| = {worst:.2e}; refereed points {refereed}; their max |R - R_exact| = {worst_exact:.2e}")
    assert refereed <= 5


def test_batched_equals_loop():
    rng = np.random.default_rng(1)
    ns, ds = zip(*[random_stack(rng) for _ in range(20)])
    ns, ds = np.array(ns), np.array(ds)
    theta = np.linspace(50, 89, 101)
    Rb = reflectance(ns, ds, theta)
    for i in range(20):
        # a single row can take the lossless fast path while the mixed batch takes the general one
        assert np.max(np.abs(Rb[i] - reflectance(ns[i], ds[i], theta))) < 1e-13


def test_fast_path_equals_general():
    import sprint.tmm_np as T

    rng = np.random.default_rng(4)
    from sprint.sampler import sample_designs
    from sprint.tmm_np import stack

    D = sample_designs(rng, 300)
    nl, d = D.arrays()
    n = stack(1.51508, nl, D.n_h)
    th = np.linspace(55, 89.9, 400)[None].repeat(300, 0)
    R1 = reflectance(n, d, th)
    T.FAST_PATH = False
    try:
        R2 = reflectance(n, d, th)
    finally:
        T.FAST_PATH = True
    print(f"fast vs general: {np.abs(R1 - R2).max():.2e}")
    assert np.abs(R1 - R2).max() < 1e-12


def test_single_interface_fresnel():
    n0, n1 = 1.51508, 1.333 + 0.01j
    th = np.radians(np.linspace(1, 89, 200))
    c0 = np.cos(th)
    c1 = np.sqrt(1 - (n0 * np.sin(th) / n1) ** 2 + 0j)
    rp = (n1 * c0 - n0 * c1) / (n1 * c0 + n0 * c1)
    R = reflectance([n0, n1], np.zeros(0), np.degrees(th))
    assert np.max(np.abs(R - np.abs(rp) ** 2)) < 1e-13


def test_lossless_tir_is_one():
    n = [1.51508, 1.38, 1.45, 4.9, 1.38]  # all lossless
    th = np.linspace(66, 89.9, 300)  # beyond TIR at 1.38
    R = reflectance(n, [1500, 20, 0.8], th)
    assert np.max(np.abs(R - 1)) < 1e-12


def test_lossy_in_unit_interval():
    rng = np.random.default_rng(2)
    for _ in range(100):
        n, d = random_stack(rng)
        R = reflectance(n, d, np.linspace(20, 89.9, 200))
        assert R.min() >= -1e-14 and R.max() <= 1 + 1e-12


def test_zero_thickness_layer_removed():
    rng = np.random.default_rng(3)
    th = np.linspace(40, 89.9, 200)
    for _ in range(20):
        n, d = random_stack(rng)
        d0 = d.copy()
        d0[2] = 0.0
        R_full = reflectance(n, d0, th)
        R_cut = reflectance(np.delete(n, 3), np.delete(d0, 2), th)
        assert np.max(np.abs(R_full - R_cut)) < 1e-13
