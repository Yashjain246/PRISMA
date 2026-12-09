"""Phase 2.5: Wark, Lee & Corn 2005 regression."""
from sprint.wark2005 import run


def test_wark2005():
    r = run(save=True)
    assert abs(r["theta_c"] - 50.91) <= 0.01
    assert abs(r["conv_fwhm"] - 1.19) / 1.19 <= 0.05
    assert abs(r["lr_fwhm"] - 0.146) / 0.146 <= 0.05
    assert abs(r["best_au"] - 30) <= 5
