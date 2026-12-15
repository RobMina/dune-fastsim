"""light.toyfit's Poisson fit (hepsimlib.fit) and checks (hepsimlib.testing) on a synthetic two-template model."""

import numpy as np
import pytest

pytest.importorskip("hepsimlib")

from hepsimlib.testing.closure import closure  # noqa: E402

from dunefastsim.light.toyfit import fit_counts  # noqa: E402

RNG = np.random.default_rng(0)
A, B = RNG.uniform(5, 50, 400), RNG.uniform(0, 30, 400) * np.linspace(0, 1, 400)


def expected(theta):
    return theta[0] * A + theta[1] * B


def jacobian(theta):
    return np.stack([A, B], axis=1)


def test_asimov_fit_returns_truth():
    truth = np.array([0.97, 1.05])
    est, err, res = fit_counts(expected, jacobian, expected(truth), [1.0, 1.0])
    np.testing.assert_allclose(est, truth, rtol=1e-8)
    assert np.all(err > 0) and res.converged


def test_closure_pulls():
    truth = np.array([0.97, 1.05])
    cl = closure(lambda th, rng: rng.poisson(expected(th)).astype(float),
                 lambda d: fit_counts(expected, jacobian, d, [1.0, 1.0])[:2], truth, range(200))
    pulls = (cl.estimates - cl.truth) / cl.errors
    assert np.all(np.abs(pulls.mean(0)) < 4 / np.sqrt(200))
    assert np.all(np.abs(pulls.std(0, ddof=1) - 1) < 0.15)
