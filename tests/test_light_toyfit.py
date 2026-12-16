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
    assert np.all(err > 0) and res.converged
    # gauss_newton stops at a Newton decrement 0.5 g^T H^-1 g <= 1e-10, i.e. within ~sqrt(2e-10) = 1.4e-5 of the fit
    # error of the optimum; an absolute rtol (1e-8 failed at 1.6e-7) does not follow from that stopping rule.
    assert np.all(np.abs(est - truth) < 1e-4 * err)


def test_closure_pulls():
    truth = np.array([0.97, 1.05])
    cl = closure(lambda th, rng: rng.poisson(expected(th)).astype(float),
                 lambda d: fit_counts(expected, jacobian, d, [1.0, 1.0])[:2], truth, range(200))
    assert not cl.failures and cl.n == 200  # closure catches fit exceptions: survivors alone could pass
    pulls = (cl.estimates - cl.truth) / cl.errors
    assert np.all(np.abs(pulls.mean(0)) < 4 / np.sqrt(200))
    assert np.all(np.abs(pulls.std(0, ddof=1) - 1) < 0.15)
