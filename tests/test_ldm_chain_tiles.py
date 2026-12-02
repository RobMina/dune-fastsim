"""ldm.chain's tile summary helpers (no generator needed)."""

import numpy as np

from dunefastsim.ldm.chain import _pow2, _tiles


def test_pow2():
    assert _pow2(1) == 1024 and _pow2(1024) == 1024 and _pow2(1025) == 2048 and _pow2(5, lo=4) == 8


def test_tiles_per_mev_and_errors():
    e = np.array([100.0, 200.0, 0.5])  # the last event (<= 1 MeV in the volumes) leaves the quantiles
    tl = np.array([[700.0, 3.0, 10], [1400.0, 4.0, 20], [1.0, 1.0, 1]])
    s = _tiles(e, tl)
    assert s["arrivals_per_mev"] == (2101.0 / 300.5)
    assert np.isclose(s["arrivals_per_mev_mc_error"], np.sqrt(9 + 16 + 1) / 300.5)
    assert s["arrivals_per_mev_per_event_q10_50_90"] == [7.0, 7.0, 7.0]
    assert s["lit_median"] == 10.0
