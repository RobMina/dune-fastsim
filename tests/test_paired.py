"""dunefastsim.paired over hepsimbench.paired: exact cases and a jackknife error of the right size."""

import numpy as np
import pytest

pytest.importorskip("hepsimbench")

from dunefastsim.paired import paired_report, per_unit  # noqa: E402


def test_proportional_arms_have_zero_error():
    e = np.array([100.0, 200.0, 300.0, 400.0])
    rep = paired_report(e, e, light=(7000 * e, 0.99 * 7000 * e))
    assert rep["light"]["ratio"] == pytest.approx(0.99) and rep["light"]["ratio_se"] == pytest.approx(0.0, abs=1e-12)
    assert rep["light"]["per_mev"]["ratio"] == pytest.approx(0.99)
    assert rep["light"]["per_mev"]["ratio_se"] == pytest.approx(0.0, abs=1e-12)
    assert rep["energy"]["ratio"] == pytest.approx(1.0)


def test_per_mev_jackknife_matches_spread():
    rng = np.random.default_rng(0)
    n = 4000
    e_ref, e_cand = rng.uniform(500, 1000, n), rng.uniform(500, 1000, n)
    l_ref = 7000 * e_ref * rng.normal(1, 0.05, n)
    l_cand = 6950 * e_cand * rng.normal(1, 0.05, n)
    r = per_unit(l_ref, e_ref, l_cand, e_cand)
    assert r["ratio"] == pytest.approx(6950 / 7000, rel=3e-3)
    assert r["ratio_se"] == pytest.approx(0.05 * np.sqrt(2) / np.sqrt(n), rel=0.2)
