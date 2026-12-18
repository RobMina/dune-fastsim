"""Option B's photons (v0.0.19): Compton and conversion rates and final states from hepsimkernels.gammasec (Geant4
option 0); the previous tables stay selectable and conserve energy too."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimkernels")
import jax.numpy as jnp  # noqa: E402

from dunefastsim.transport import cascade as cs  # noqa: E402
from dunefastsim.transport import emphysics as em  # noqa: E402

SMALL = dict(nt=61, nk=61, nc=33, nx=33)


def test_rates_are_gammasecs():
    from hepsimkernels import gammasec

    h = em.build_tables(**SMALL)
    import inspect

    par = inspect.signature(em.build_tables).parameters
    kmin, tmax = (SMALL.get(n, par[n].default) for n in ("k_min", "t_max"))
    k = np.geomspace(kmin, tmax, len(h.sig_compton))  # build_tables' own nodes (exp(lnk0 + i dlnk) differs by ~1e-9)
    np.testing.assert_allclose(h.sig_compton, gammasec.compton_rate_per_mm(em.lar_material(), k), rtol=1e-9)
    np.testing.assert_allclose(h.sig_pair, gammasec.conv_rate_per_mm(em.lar_material(), k), rtol=1e-9)
    old = em.build_tables(photon_xs="legacy", **SMALL)
    assert not np.allclose(old.sig_compton, h.sig_compton)  # Storm-Israel differs from the free-electron total


@pytest.mark.parametrize("dtype,tol", [(jnp.float64, 1e-8), (jnp.float32, 2e-4)])  # test_cascade's energy tolerances
@pytest.mark.parametrize("model", ["gammasec", "tables"])
def test_photon_shower_conserves_energy(model, dtype, tol):
    with jax.enable_x64(True):
        tb = cs.device_tables(em.build_tables(**SMALL), dtype)
        cfg = cs.Config(n_cap=4096, m_cap=1 << 17, fill=0.15, photon_model=model)
        dep = cs.showers(tb, cfg, jax.random.PRNGKey(3), jnp.array([100.0, 3.0], dtype), jnp.zeros((2, 3), dtype),
                         jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype), primary=cs.GAMMA)
        n = int(dep.n)
        total = float(np.asarray(dep.de)[:n].astype(np.float64).sum()) + float(np.asarray(dep.nuclear_mev).sum())
        assert float(np.asarray(dep.lost_mev).sum()) == 0.0
    assert np.isclose(total, 103.0, rtol=tol)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_conversion_just_above_threshold_conserves_energy(dtype):
    """A photon converting between 2 m_e and 2.2 m_e gives its pair exactly T - 2 m_e (before this fix the sampler ran
    at 2.2 m_e there and created up to 0.1 MeV)."""
    me = em.ME
    with jax.enable_x64(True):
        tb = cs.device_tables(em.build_tables(**SMALL), dtype)
        T = jnp.asarray(np.linspace(2 * me * (1 + 1e-4), 2.2 * me, 64), dtype)
        keys = jnp.asarray(np.arange(1, 65, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15))
        d = jnp.tile(jnp.array([0.0, 0.0, 1.0], dtype), (64, 1))
        out = cs._gammasec(tb, keys, T, d, jnp.ones(64, bool))
        t_pm, t_pp = (np.asarray(out[k], np.float64) for k in (4, 5))
    want = np.asarray(T, np.float64) - 2 * me
    tol = 1e-5 if dtype == jnp.float32 else 1e-12        # MeV: ~80 float32 ulps of 1 MeV; float64 likewise loose
    assert np.all(t_pm >= 0) and np.all(t_pp >= 0)
    np.testing.assert_allclose(t_pm + t_pp, want, rtol=0, atol=tol)
