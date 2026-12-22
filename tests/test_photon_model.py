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


# The masked against the all-lanes gammasec (gam_slots > 0 against 0). Both run the same per-lane program on the same
# keys and inputs, but XLA compiles it per width, and fusion (an FMA or not) can change last bits; a last-bit change can
# flip a rejection test inside a sampler and give that lane another valid sample, and a small angle recovered from a
# cosine magnifies a last-bit change. So lane-by-lane identity is not a property of the masked form and is not tested.
# What masking can get wrong is routing: a lane sampled with another lane's key, energy or direction, a lane dropped,
# or a lane outside the mask overwritten. Such a lane's sample differs from the right one by order one. The rule, fixed
# before comparing:
#   * lanes outside the mask keep their own fill values bit for bit (a distinct fill per lane, so a permutation shows);
#   * every masked lane is a valid sample: finite; Compton k' + T_e = k and conversion T- + T+ = k - 2 m_e to 64 ulps
#     of k (each is a sum of two terms of a few rounded operations); unit directions to 64 ulps;
#   * at least 99 % of each sampler's lanes agree with the all-lanes form within _AGREE: energies to 1e-3 k, directions
#     to 1e-2 (the Compton electron's to 1e-2 k / p_e, as it is p_gamma - p_gamma' normalised). A routing error moves
#     almost every lane; a flip needs a comparison within a few ulps of its threshold (about 1e-5 per lane in float32).
_AGREE_E, _AGREE_D, _N_LANES, _SLOTS = 1e-3, 1e-2, 4096, 32


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_masked_gammasec_routes_every_lane(dtype):
    """gam_slots > 0 (v0.0.20) runs Compton only on its lanes and conversion only on its lanes, _SLOTS at a time.
    Against v0.0.19's all-lanes form on the same 4096 lanes (photon energies log-uniform 0.05 MeV - 5 GeV, random
    directions; a random third of the lanes Compton, three quarters of the rest above 2 m_e conversion: about 1400
    and 1500 lanes, so ~45 chunks of _SLOTS = 32 each, and a chunk-boundary error moves more than the 1 % the rule
    allows). The rule above."""
    me = em.ME
    rng = np.random.default_rng(11)
    n = _N_LANES
    with jax.enable_x64(True):
        tb = cs.device_tables(em.build_tables(**SMALL), dtype)
        T = jnp.asarray(np.exp(rng.uniform(np.log(0.05), np.log(5000.0), n)), dtype)
        v = rng.normal(size=(n, 3))
        d = jnp.asarray(v / np.linalg.norm(v, axis=1, keepdims=True), dtype)
        keys = jnp.asarray(rng.integers(1, 2**63, n, dtype=np.int64).astype(np.uint64))
        r = rng.uniform(size=n)
        above = np.asarray(T, np.float64) > 2 * me
        is_comp = jnp.asarray(r < 1 / 3)
        is_pair = jnp.asarray((r >= 1 / 3) & above & (rng.uniform(size=n) < 0.75))
        gamma = jnp.ones(n, bool)
        f1 = -1.0 - np.arange(n)                                   # a distinct fill per lane (exact in float32)
        f3 = np.stack([f1, f1 - 0.5, f1 - 0.25], 1)
        fill = tuple(jnp.asarray(f1 - 0.125 * j if j in (0, 2, 4, 5) else f3 - 0.125 * j, dtype) for j in range(8))
        # under jit, as in the cascade: the masks are traced, so apply_masked takes its while_loop path
        full = [np.asarray(x, np.float64) for x in jax.jit(cs._gammasec)(tb, keys, T, d, gamma)]
        msk = jax.jit(cs._gammasec, static_argnums=8)(tb, keys, T, d, gamma, is_comp, is_pair, fill, _SLOTS)
        fill_np = [np.asarray(x) for x in fill]
        msk_raw = [np.asarray(x) for x in msk]
    msk = [x.astype(np.float64) for x in msk_raw]
    ic, ip = np.asarray(is_comp), np.asarray(is_pair)
    k = np.asarray(T, np.float64)
    assert ic.sum() > 1200 and ip.sum() > 1200
    ulp = float(jnp.finfo(dtype).eps)

    # outside the mask: the fill, bit for bit
    for j, lanes in ((0, ~ic), (1, ~ic), (2, ~ic), (3, ~ic), (4, ~ip), (5, ~ip), (6, ~ip), (7, ~ip)):
        assert np.array_equal(msk_raw[j][lanes], fill_np[j][lanes]), j

    # every masked lane a valid sample
    kg, dg, te, de, tm, tp, dm, dp = msk
    assert all(np.all(np.isfinite(x[ic])) for x in (kg, dg, te, de))
    assert all(np.all(np.isfinite(x[ip])) for x in (tm, tp, dm, dp))
    assert np.all(np.abs(kg[ic] + te[ic] - k[ic]) <= 64 * ulp * k[ic])
    assert np.all(np.abs(tm[ip] + tp[ip] - (k[ip] - 2 * me)) <= 64 * ulp * k[ip])
    assert np.all(kg[ic] >= 0) and np.all(te[ic] >= 0) and np.all(tm[ip] >= 0) and np.all(tp[ip] >= 0)
    for x, lanes in ((dg, ic), (de, ic), (dm, ip), (dp, ip)):
        assert np.all(np.abs(np.linalg.norm(x[lanes], axis=1) - 1.0) <= 64 * ulp)

    # agreement with the all-lanes form on at least 99 % of each sampler's lanes
    fk, fdg, fte, fde, ftm, ftp, fdm, fdp = full
    pe = np.sqrt(np.maximum(te * (te + 2 * me), 1e-300))
    ok_c = ((np.abs(kg - fk) <= _AGREE_E * k) & (np.abs(te - fte) <= _AGREE_E * k)
            & (np.abs(dg - fdg).max(1) <= _AGREE_D) & (np.abs(de - fde).max(1) <= _AGREE_D * np.maximum(1.0, k / pe)))
    ok_p = ((np.abs(tm - ftm) <= _AGREE_E * k) & (np.abs(tp - ftp) <= _AGREE_E * k)
            & (np.abs(dm - fdm).max(1) <= _AGREE_D) & (np.abs(dp - fdp).max(1) <= _AGREE_D))
    assert ok_c[ic].mean() >= 0.99, (int((~ok_c[ic]).sum()), int(ic.sum()))
    assert ok_p[ip].mean() >= 0.99, (int((~ok_p[ip]).sum()), int(ip.sum()))


@pytest.mark.parametrize("dtype,tol", [(jnp.float64, 1e-8), (jnp.float32, 2e-4)])
def test_masked_gammasec_shower_conserves_energy(dtype, tol):
    """gam_slots 64 (several chunks per step at the shower peak) conserves a 1 GeV shower's energy to the tolerances
    of tests/test_cascade.py::test_energy_conserved (which runs the default 1024 slots)."""
    with jax.enable_x64(True):
        tb = cs.device_tables(em.build_tables(**SMALL), dtype)
        cfg = cs.Config(n_cap=4096, m_cap=1 << 17, fill=0.15, gam_slots=64)
        dep = cs.to_numpy(cs.make_shower_fn(tb, cfg)(jax.random.PRNGKey(5), 1000.0, jnp.zeros(3),
                                                       jnp.array([0.0, 0, 1])))
    assert dep["lost_mev"] == 0.0 and dep["peak"] < cfg.n_cap
    total = dep["de"].sum(dtype=np.float64) + dep["nuclear_mev"]
    assert np.isclose(total, 1000.0, rtol=tol), total
    assert np.all(dep["de"] >= 0) and np.all(np.isfinite(dep["positions_mm"]))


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
    # MeV: far above rounding (a few ulps of 1.1 MeV) and four orders below the 0.1 MeV the clamp created
    tol = 1e-5 if dtype == jnp.float32 else 1e-12
    assert np.all(t_pm >= 0) and np.all(t_pp >= 0)
    np.testing.assert_allclose(t_pm + t_pp, want, rtol=0, atol=tol)
