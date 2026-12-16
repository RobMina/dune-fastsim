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


# Rounding bound for the masked against the all-lanes gammasec (fixed before comparing; not fitted to observations).
# Each lane runs the same per-lane program at both widths; XLA may fuse a multiply and an add (FMA) differently per
# width, which changes that operation's rounding by at most one ulp of its result. Inputs and every other kernel are
# the same, so all differences start in the sampler outputs:
#   * m = 40 rounded operations at most behind any output of one sampler call (counted on hepsimkernels.gammasec_jax:
#     the longest chain, ~35, is the Compton electron direction: energy fraction, 1 - cos, the rotation, and the
#     normalisation of p_gamma - p_gamma'), each off by at most one ulp of a quantity at its own scale: the photon
#     energy for energies (also where a kinetic energy is a small difference, e.g. a soft Compton electron), 1 for
#     direction components;
#   * G = 32 sampler calls at most along the ancestry of any deposit: about 10 pair / bremsstrahlung generations from
#     1.3 GeV down to 1 MeV, then up to ~20 Compton scatters of one photon before it is absorbed at k_track = 0.1 MeV.
#     A particle inherits its parent's position, direction and energy errors and adds its own, so they add along the
#     chain; the tracking that follows is the same code and is smooth in them (an energy error dE moves the path by at
#     most dE / (dE/dx), within the range; a direction error dtheta moves positions by at most dtheta times the path).
# So, with u the unit roundoff (2^-24, 2^-53) and tol = G m u (7.6e-5 in float32, 1.4e-13 in float64): every deposit
# energy is off by at most tol times the shower energy, every position by at most 2 tol L (L the largest distance of a
# deposit from the vertex: a direction term and a range term), hence per primary the deposited energy by tol E0, the
# energy-weighted centroid by 3 tol L, and the RMS radius r (r^2 off by at most 11 tol L^2) by 6 tol L^2 / r.
# Outside the bound: a last-bit difference that flips a discrete decision (a rejection test, a threshold). Its chance
# is about m u per comparison; it changes a lane's outcome macroscopically, so the test fails rather than absorbs it.
_GAM_M, _GAM_G = 40, 32


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_masked_gammasec_gives_the_same_showers(dtype):
    """gam_slots > 0 (v0.0.20) runs Compton and conversion only on their lanes, a few slots at a time (64 slots:
    several chunks per step at the shower peak). Against v0.0.19's all-lanes form: the same number of deposits, and
    per primary the deposited energy, centroid and RMS radius within the rounding bound derived above."""
    e0 = np.array([300.0, 1000.0])
    with jax.enable_x64(True):
        tb = cs.device_tables(em.build_tables(**SMALL), dtype)
        out = []
        for slots in (0, 64):
            cfg = cs.Config(n_cap=4096, m_cap=1 << 17, fill=0.15, gam_slots=slots)
            dep = cs.showers(tb, cfg, jax.random.PRNGKey(5), jnp.array(e0, dtype), jnp.zeros((2, 3), dtype),
                             jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype),
                             primary=jnp.array([cs.GAMMA, cs.E_MINUS]))
            out.append(jax.tree_util.tree_map(np.asarray, dep))
    a, b = out
    n = int(a.n)
    assert n == int(b.n) > 1000
    tol = _GAM_G * _GAM_M * float(jnp.finfo(dtype).eps) / 2          # unit roundoff = eps / 2
    for name in ("lost_mev", "nuclear_mev"):
        assert np.all(np.abs(getattr(a, name) - getattr(b, name)) <= tol * e0), name

    def moments(d, k):
        m = d.anc[:n] == k
        w = d.de[:n][m].astype(np.float64)
        pos = d.pos[:n][m].astype(np.float64)
        c = (w[:, None] * pos).sum(0) / w.sum()
        return w.sum(), c, np.sqrt((w * np.sum((pos - c) ** 2, axis=1)).sum() / w.sum()), np.linalg.norm(pos, axis=1).max()

    for k in (0, 1):
        (ea, ca, ra, la), (eb, cb, rb, lb) = moments(a, k), moments(b, k)
        L = max(la, lb)                                                  # mm; the vertex is the origin
        assert ea > 100.0 and abs(ea - eb) <= tol * e0[k]
        assert np.all(np.abs(ca - cb) <= 3 * tol * L)
        assert abs(ra - rb) <= 6 * tol * L * L / min(ra, rb)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_conversion_just_above_threshold_conserves_energy(dtype):
    """A photon converting between 2 m_e and 2.2 m_e gives its pair exactly T - 2 m_e (up to v0.0.19 the sampler ran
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
