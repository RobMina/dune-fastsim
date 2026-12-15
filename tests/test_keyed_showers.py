"""Option B's keyed random streams (v0.0.19): a primary's shower does not depend on what shares the buffer with it,
and primary_keys gives the same keys on the host and on the device."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimkernels")
import jax.numpy as jnp  # noqa: E402

from dunefastsim.transport import cascade as cs  # noqa: E402
from dunefastsim.transport import emphysics as em  # noqa: E402

E = np.array([150.0, 60.0, 300.0])
V = np.array([[0.0, 0.0, 0.0], [100.0, -40.0, 20.0], [-200.0, 10.0, 500.0]])
D = np.array([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])


def test_primary_keys_host_equals_device():
    with jax.enable_x64(True):
        host = cs.primary_keys(7, E, V, D)
        dev = np.asarray(cs.primary_keys(7, jnp.asarray(E), jnp.asarray(V), jnp.asarray(D), xp=jnp))
    assert host.dtype == np.uint64 and np.array_equal(host, dev)
    assert len(set(host.tolist())) == 3
    assert not np.array_equal(host, cs.primary_keys(8, E, V, D))


def _deposits_of(dep, anc):
    n = int(dep.n)
    a = np.asarray(dep.anc)[:n]
    rows = np.concatenate([np.asarray(dep.pos)[:n], np.asarray(dep.de)[:n, None], np.asarray(dep.dx)[:n, None],
                           np.asarray(dep.t)[:n, None]], axis=1)[a == anc]
    return rows[np.lexsort(rows.T[::-1])]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_shower_is_the_same_in_any_batch(dtype):
    with jax.enable_x64(True):  # uint64 stream keys; the floats stay in dtype
        tb = cs.device_tables(em.build_tables(nt=61, nk=61, nc=33, nx=33), dtype)
        fb = cs.make_showers_fn(tb, cs.Config(n_cap=4096, m_cap=1 << 17, fill=0.15))
        keys = cs.primary_keys(11, E, V, D)
        f = lambda a: jnp.asarray(a, dtype)  # noqa: E731
        alone = fb(jax.random.PRNGKey(0), f(E[:1]), f(V[:1]), f(D[:1]), jnp.asarray(keys[:1]))
        # the same primary second of three, a different call key: its stream key alone decides its shower
        order = [2, 0, 1]
        mixed = fb(jax.random.PRNGKey(5), f(E[order]), f(V[order]), f(D[order]), jnp.asarray(keys[order]))
        assert float(jnp.sum(alone.lost_mev)) == 0.0 and float(jnp.sum(mixed.lost_mev)) == 0.0
        a, b = _deposits_of(alone, 0), _deposits_of(mixed, 1)
    assert len(a) > 50 and a.shape == b.shape
    np.testing.assert_array_equal(a, b)
