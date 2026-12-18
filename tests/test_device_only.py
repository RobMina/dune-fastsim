"""The chain's traced programs stay on the device (hepsimkernels.device.audit: no host callbacks, infeed, outfeed or
host effects): option B's showers, the on-device volume split and JAXTPC's photons per deposit. The project's
requirement is a chain fully on the device; this checks each piece's program, not the host code between them."""

import os
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimkernels")
import jax.numpy as jnp  # noqa: E402
from hepsimkernels.device.audit import host_operations  # noqa: E402

B = 4


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_option_b_showers_device_only(dtype):
    from dunefastsim.transport import cascade as cs
    from dunefastsim.transport import emphysics as em

    with jax.enable_x64(True):  # uint64 stream keys; the floats stay in dtype
        tb = cs.device_tables(em.build_tables(nt=61, nk=61, nc=33, nx=33), dtype)
        fb = cs.make_showers_fn(tb, cs.Config(n_cap=256, m_cap=4096, fill=0.15))
        prog = jax.make_jaxpr(fb)(jax.random.PRNGKey(0), jnp.full(B, 100.0, dtype), jnp.zeros((B, 3), dtype),
                                  jnp.tile(jnp.array([0.0, 0.0, 1.0], dtype), (B, 1)))
    assert host_operations(prog) == []


@pytest.fixture(scope="module")
def jaxtpc():
    r = os.environ.get("JAXTPC_ROOT")
    if not r or not (Path(r) / "tools" / "loader.py").is_file():
        pytest.skip("JAXTPC_ROOT not set")
    from dunefastsim import charge as ch
    from dunefastsim.light import steps as S

    with ch.jaxtpc_precision():
        sim = S.light_simulator(str(ch.ndlar_template()), 512)
    return ch, S, sim


def test_volume_split_and_photons_device_only(jaxtpc):
    ch, S, sim = jaxtpc
    from dunefastsim.charge import device as dv

    n = 256
    rng = np.random.default_rng(0)
    pos, d = rng.normal(0, 500, (n, 3)), np.tile([0.0, 0.0, 1.0], (n, 1))
    dx, t, de = np.full(n, 3.0), np.zeros(n), np.full(n, 0.5)
    with ch.jaxtpc_precision():
        args = S.pad_deposits(n, pos, d, dx, t, de)
        prog = jax.make_jaxpr(lambda *a: S.jaxtpc_photon_fn(sim, 512)(*a, sim.default_sim_params))(*args)
        assert host_operations(prog) == []
        vt = dv.volume_table(sim.config)
        z = jnp.zeros(n, jnp.int32)
        split = jax.make_jaxpr(lambda p, e: dv.split_volumes(vt, 512, p, e, jnp.asarray(dx, jnp.float32),
                                                             z.astype(jnp.float32), z.astype(jnp.float32), z,
                                                             jnp.zeros(n, jnp.float32), z, z, z, jnp.ones(n, bool)))
        prog = split(jnp.asarray(pos, jnp.float32), jnp.asarray(de, jnp.float32))
        assert host_operations(prog) == []
