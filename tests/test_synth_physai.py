"""scripts/synth_physai.py: each check must notice a wrong answer, which a restatement of the same formula cannot."""
import importlib.util
import math
import os
import random
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("synth_physai", os.path.join(HERE, "..", "scripts", "synth_physai.py"))
synth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(synth)

NEEDS_SCIPY = {"blasius", "stokes", "fin", "lumped", "advdiff"}


def _docs(fam, n):
    return [fam(random.Random(i)) for i in range(n)]


@pytest.mark.parametrize("fam", synth.FAMILIES, ids=lambda fam: fam.__name__[4:])
def test_every_family_writes_checked_documents(fam):
    if fam.__name__[4:] in NEEDS_SCIPY:
        pytest.importorskip("scipy")
    kept = [(text, err) for text, err, tol in _docs(fam, 12) if err <= tol]
    assert len(kept) >= 6
    for text, err in kept:
        assert math.isfinite(err) and "Solution." in text
        assert ("Numerical check:" in text) != ("Cross-check:" in text)


def test_the_script_stops_without_scipy(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setattr(sys, "argv", ["synth_physai.py", "--out", str(tmp_path / "out"), "--docs", "4"])
    with pytest.raises(SystemExit):
        synth.main()
    assert "needs scipy" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_the_header_lists_every_family():
    assert f"Families ({len(synth.FAMILIES)})" in synth.__doc__


def test_reynolds_check_is_the_ratio_of_the_two_terms():
    assert synth.check_reynolds(1000.0, 0.5, 0.2, 1e-3) == pytest.approx(1e5, rel=1e-6)


def test_pipe_check_solves_for_the_flow_from_the_pressure_drop():
    mu, Lp, R, Q = 1e-3, 3.0, 0.01, 2e-5
    dP = 8 * mu * Lp * Q / (math.pi * R ** 4)
    assert synth.check_pipe(dP, Lp, R, mu) == pytest.approx(Q, rel=1e-4)
    assert synth.check_pipe(1.02 * dP, Lp, R, mu) != pytest.approx(Q, rel=1e-2)       # a wrong pressure drop is noticed


def test_wall_check_solves_for_temperatures():
    ks, Ls, area, t1, t2 = [0.8, 45.0, 0.04], [0.1, 0.02, 0.05], 2.0, 100.0, 20.0
    rs = [L / (k * area) for L, k in zip(Ls, ks)]
    q = (t1 - t2) / sum(rs)
    qn, inner = synth.check_wall(ks, Ls, area, t1, t2)
    assert qn == pytest.approx(q, rel=1e-9)
    assert inner == pytest.approx([t1 - q * rs[0], t1 - q * (rs[0] + rs[1])], rel=1e-9)


def test_gnielinski_against_a_hand_calculation():
    # Re 1e4, Pr 0.7: f = (0.79 ln 1e4 - 1.64)^-2 = 0.03148, Nu = 29.8
    assert synth.gnielinski(1e4, 0.7) == pytest.approx(29.8, abs=0.1)


def test_dittus_boelter_documents_do_not_claim_a_numerical_solution():
    docs = [d for d in _docs(synth.fam_convection, 60) if "Dittus-Boelter" in d[0]]
    assert docs
    for text, err, tol in docs:
        assert "Cross-check: the Gnielinski" in text and "Numerical check" not in text
        assert err > 1e-6 and tol <= 0.30             # two different correlations never agree to rounding


def test_skin_depth_never_uses_a_ferromagnetic_metal():
    assert not any("carbon steel" in text for text, _, _ in _docs(synth.fam_skin, 300))


def test_docs_is_the_total_over_all_workers():
    for docs, workers in ((3, 2), (100000, 8), (5, 8), (7, 3)):
        per = synth.split_docs(docs, workers)
        assert len(per) == workers and sum(per) == docs and max(per) - min(per) <= 1
