"""dunefastsim.light.steps: deposits -> lumen step fields (frame, chord, padding, mask)."""

import numpy as np
import pytest

pytest.importorskip("jax")

from dunefastsim.light import steps as S  # noqa: E402


def test_directions_unit_and_axes():
    d = np.asarray(S.directions([0.0, np.pi / 2, np.pi / 2], [0.0, 0.0, np.pi / 2]))
    np.testing.assert_allclose(d, [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-7)


def test_segments_frame_chord_and_padding():
    pos = np.array([[0.0, 0.0, 0.0], [1000.0, -500.0, 2000.0]])
    d = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    seg = {k: np.asarray(v) for k, v in S.segments(pos, d, [10.0, 4.0], [5.0, 7.0], [2.0, 3.0], n_pad=4).items()}
    off = np.array(S.WORLD_OFFSET_M)
    assert all(v.shape[0] == 4 for v in seg.values())
    np.testing.assert_allclose(0.5 * (seg["start"][:2] + seg["end"][:2]), pos / 1000.0 + off, atol=1e-6)
    np.testing.assert_allclose(seg["end"][0] - seg["start"][0], [0.010, 0, 0], atol=1e-6)
    np.testing.assert_allclose(seg["end"][1] - seg["start"][1], [0, 0, 0.004], atol=1e-6)
    np.testing.assert_allclose(seg["step_length"][:2], [0.010, 0.004], rtol=1e-6)
    np.testing.assert_array_equal(seg["edep"], [2.0, 3.0, 0.0, 0.0])
    np.testing.assert_array_equal(seg["t_start"][:2], seg["t_end"][:2])
    assert np.all(seg["step_length"] > 0)


def test_segments_mask_and_zero_length():
    seg = S.segments(np.zeros((2, 3)), np.array([[0, 0, 1.0]] * 2), [0.0, 1.0], [0, 0], [1.0, 1.0],
                     mask=np.array([True, False]))
    np.testing.assert_array_equal(np.asarray(seg["edep"]), [1.0, 0.0])
    assert float(seg["step_length"][0]) == pytest.approx(S.MIN_STEP_M)


def test_segments_refuses_overflow():
    with pytest.raises(ValueError):
        S.segments(np.zeros((3, 3)), np.ones((3, 3)), [1.0] * 3, [0.0] * 3, [1.0] * 3, n_pad=2)


def test_inside_half_open():
    lo, hi = np.array([[0.0, 0, 0], [10, 0, 0]]), np.array([[10.0, 10, 10], [20, 10, 10]])
    p = np.array([[5.0, 5, 5], [10, 5, 5], [20, 5, 5], [-1, 5, 5]])
    np.testing.assert_array_equal(np.asarray(S.inside(p, lo, hi)), [True, True, False, False])


def test_from_option_b_and_step_record_agree():
    th, ph = np.array([0.3, 2.0]), np.array([1.0, -2.5])
    d = np.asarray(S.directions(th, ph))
    common = dict(dx=[1.0, 2.0], t=[3.0, 4.0], de=[0.5, 0.25])
    a = S.from_step_record({"position": [[1, 2, 3], [4, 5, 6]], "theta": th, "phi": ph, **common})
    b = S.from_option_b({"positions_mm": [[1, 2, 3], [4, 5, 6]], "dir": d, **common})
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-6)


def test_source_builds_on_lumen_params():
    pytest.importorskip("lumen")
    import dunefastsim.light  # noqa: F401 -- compat before lumen

    params = {"materials/LAr/SCINTILLATIONYIELD": 1.0}
    seg = S.segments(np.zeros((1, 3)), np.array([[0, 0, 1.0]]), [1.0], [0.0], [1.0])
    with pytest.raises(KeyError):  # no spectra or decay times: lumen refuses, as Geant4 would abort
        S.source(params, seg)
