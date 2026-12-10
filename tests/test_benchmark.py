"""Regression against a published long-range SPR experiment."""
from plasmoforge.benchmark import run


def test_published_lrspr_experiment():
    r = run(save=True)
    assert abs(r["theta_c"] - 50.91) <= 0.01
    assert abs(r["conv_fwhm"] - 1.19) / 1.19 <= 0.05
    assert abs(r["lr_fwhm"] - 0.146) / 0.146 <= 0.05
    assert abs(r["best_au"] - 30) <= 5
