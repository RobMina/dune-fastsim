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


@pytest.mark.parametrize("model", ["gammasec", "tables"])
def test_photon_shower_conserves_energy(model):
    with jax.enable_x64(True):
        tb = cs.device_tables(em.build_tables(**SMALL), jnp.float64)
        cfg = cs.Config(n_cap=4096, m_cap=1 << 17, fill=0.15, photon_model=model)
        dep = cs.showers(tb, cfg, jax.random.PRNGKey(3), jnp.array([100.0, 3.0]), jnp.zeros((2, 3)),
                         jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]), primary=cs.GAMMA)
        n = int(dep.n)
        total = float(np.asarray(dep.de)[:n].sum()) + float(np.asarray(dep.nuclear_mev).sum())
        assert float(np.asarray(dep.lost_mev).sum()) == 0.0
    assert np.isclose(total, 103.0, rtol=1e-8)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_masked_gammasec_gives_the_same_showers(dtype):
    """gam_slots > 0 (v0.0.20) runs Compton and conversion only on their lanes, a few slots at a time; the showers
    are v0.0.19's all-lanes form to the last bit (64 slots: several chunks per step at the shower peak)."""
    with jax.enable_x64(True):
        tb = cs.device_tables(em.build_tables(**SMALL), dtype)
        out = []
        for slots in (0, 64):
            cfg = cs.Config(n_cap=4096, m_cap=1 << 17, fill=0.15, gam_slots=slots)
            dep = cs.showers(tb, cfg, jax.random.PRNGKey(5), jnp.array([300.0, 1000.0], dtype), jnp.zeros((2, 3), dtype),
                             jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype),
                             primary=jnp.array([cs.GAMMA, cs.E_MINUS]))
            out.append(jax.tree_util.tree_map(np.asarray, dep))
    a, b = out
    assert int(a.n) == int(b.n) > 1000
    for name in a._fields:
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
