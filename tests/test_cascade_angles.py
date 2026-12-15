"""Option B's emission angles in float32: every direction goes through 1 - cos(theta), so GeV angles (~1/gamma, below
float32: a cosine rounds to 1 below theta = sqrt(eps32 / 2) ~ 2.4e-4 rad) do not collapse to zero (cf. hep-simkernels #9)."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from dunefastsim.transport import cascade as cs  # noqa: E402
from dunefastsim.transport.emphysics import ME  # noqa: E402

N = 20000


def _tsai_sin(T, dtype, seed=0):
    """sin(theta) of modified-Tsai emissions at kinetic energy T (MeV), rotated off the z axis in dtype."""
    r = np.random.default_rng(seed).uniform(1e-12, 1.0, (4, N))
    with jax.enable_x64(dtype == jnp.float64):
        a = [jnp.asarray(x, dtype) for x in r]
        omc = cs._tsai_omc(jnp.full(N, T, dtype), a[0], a[1], a[2])
        d = cs._rotate_u(jnp.tile(jnp.array([0.0, 0.0, 1.0], dtype), (N, 1)), omc, 2.0 * jnp.pi * a[3])
        return np.asarray(jnp.hypot(d[:, 0], d[:, 1]), np.float64), np.asarray(omc, np.float64)


@pytest.mark.parametrize("T", [1.0e3, 5.0e3, 2.0e4])
def test_tsai_angles_survive_float32(T):
    s32, omc32 = _tsai_sin(T, jnp.float32)
    s64, _ = _tsai_sin(T, jnp.float64)
    assert np.all(s32 > 0)  # no lane at an exact zero angle
    # the plain cosine does collapse here, so the test sees the floor it guards against
    assert np.mean(np.float32(1.0) - np.float32(omc32) == np.float32(1.0)) > 0.05
    q = [0.1, 0.5, 0.9]
    np.testing.assert_allclose(np.quantile(s32, q), np.quantile(s64, q), rtol=1e-3)
    # theta ~ m_e / E: the median angle times gamma is O(1)
    assert 0.1 < np.median(s64) * (1.0 + T / ME) < 10.0


def test_rotate_u_against_float64_rotation():
    rng = np.random.default_rng(1)
    d = rng.normal(size=(N, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = 10.0 ** rng.uniform(-12, np.log10(2.0), N)
    phi = rng.uniform(0, 2 * np.pi, N)
    with jax.enable_x64(True):
        out = np.asarray(cs._rotate_u(jnp.asarray(d), jnp.asarray(u), jnp.asarray(phi)))
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-12)
    # the angle to the old direction: 1 - cos = u (to float64 rounding of tiny u via the cross product)
    sin = np.linalg.norm(np.cross(d, out), axis=1)
    np.testing.assert_allclose(sin, np.sqrt(u * (2.0 - u)), rtol=1e-6, atol=1e-15)
