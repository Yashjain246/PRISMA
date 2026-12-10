"""Design-tool input checks: inputs without physical meaning stop with a clear message (no NaN output,
no traceback). Found by scripts/stress_test.py (cases E1, E6-E9, E12-E16)."""
import pytest

from plasmoforge.design import parser, validate

BASE = ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.05"]


def check(argv):
    a = parser().parse_args(argv)
    if a.preset:
        from plasmoforge.materials import load_samples

        s = load_samples()[a.preset]
        a.nh, a.nd = a.nh or s.n_healthy, a.nd or s.n_diseased
    return validate(a), a


@pytest.mark.parametrize("argv,msg", [
    (["--nh", "1.38", "--nd", "1.38", "--S", "55", "--fwhm", "0.05"], "must differ"),
    (["--nh", "1.52", "--nd", "1.53", "--S", "55", "--fwhm", "0.05"], "prism"),
    (BASE[:4] + ["--fwhm", "0"], "FWHM must be positive"),
    (BASE[:4] + ["--fwhm", "-0.05"], "FWHM must be positive"),
    (["--preset", "blood_jurkat", "--S", "-55", "--fwhm", "0.05"], "S must be positive"),
    (BASE + ["--rmin", "-0.1"], "R_min"),
    (BASE + ["--metals", "Pt"], "unknown metal Pt"),
    (BASE + ["--metals", "Ag,Pt"], "unknown metal Pt"),
    (BASE + ["--top", "WS2", "--layers", "7"], "between 1 and 5"),
    (BASE + ["--buffers", "glass"], "unknown buffer"),
])
def test_rejected(argv, msg):
    with pytest.raises(SystemExit, match=msg):
        check(argv)


def test_case_insensitive_and_warnings():
    warn, a = check(BASE + ["--metals", "ag,AU", "--top", "bsa", "--rmin", "0.3"])
    assert a.metals == "Ag,Au" and a.top == "BSA"
    _, a = check(BASE + ["--top", "ws2,Graphene,mxene"])
    assert a.top == "WS2,graphene,MXene"
    assert any("lowered to 0.1" in w for w in warn)
    warn, _ = check(["--nh", "1.45", "--nd", "1.46", "--S", "55", "--fwhm", "0.05"])
    assert any("training range" in w for w in warn)
    warn, _ = check(BASE)
    assert warn == []


def test_unknown_preset():
    from plasmoforge.design import main

    with pytest.raises(SystemExit, match="unknown preset"):
        main(["--preset", "lung_a549", "--S", "55", "--fwhm", "0.05"])
