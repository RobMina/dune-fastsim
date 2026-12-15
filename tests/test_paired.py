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


def test_per_mev_jackknife_is_the_paired_delta_method_error():
    """Shared primaries: the arms see the same energies and a large common fluctuation (10 %), plus small independent
    ones (1 %). The jackknife must match the delta-method error of the paired influence values (the two agree to
    O(1/n)), and pairing must remove the common part (an unpaired error would be ~10x larger)."""
    rng = np.random.default_rng(0)
    n = 4000
    e_ref = rng.uniform(500, 1000, n)
    e_cand = e_ref * rng.normal(1, 0.002, n)
    common = rng.normal(0, 0.10, n)
    l_ref = 7000 * e_ref * (1 + common + rng.normal(0, 0.01, n))
    l_cand = 6950 * e_cand * (1 + common + rng.normal(0, 0.01, n))
    r = per_unit(l_ref, e_ref, l_cand, e_cand)
    big_r = (l_cand.sum() / e_cand.sum()) / (l_ref.sum() / e_ref.sum())
    z = l_cand / l_cand.sum() - e_cand / e_cand.sum() - l_ref / l_ref.sum() + e_ref / e_ref.sum()
    delta = big_r * np.sqrt(n * z.var(ddof=1))
    assert r["ratio"] == pytest.approx(big_r, rel=1e-12)
    assert r["ratio_se"] == pytest.approx(delta, rel=0.02)
    assert r["ratio_se"] < 0.3 * big_r * 0.10 * np.sqrt(2 / n)
