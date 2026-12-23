"""light.steps.jaxtpc_photon_fn: JAXTPC's photons and charge per deposit, back in deposit order. Needs JAXTPC_ROOT;
run on the batch cluster. Uses JAXTPC's own ND-LAr config."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from dunefastsim import charge as ch  # noqa: E402
from dunefastsim.light import steps as S  # noqa: E402

N_IN, N_OUT, N_PAD = 150, 50, 256


@pytest.fixture(scope="module")
def setup():
    import os
    from pathlib import Path

    r = os.environ.get("JAXTPC_ROOT")
    if not r or not (Path(r) / "tools" / "loader.py").is_file():
        pytest.skip("JAXTPC_ROOT not set")
    with ch.jaxtpc_precision():
        sim = S.light_simulator(str(ch.ndlar_template()), N_PAD)
    rng = np.random.default_rng(3)
    rc = np.array([v.ranges_cm for v in sim.config.volumes]) * 10.0  # (V, 3, 2) mm
    v = rng.integers(0, len(rc), N_IN)
    inside = rc[v, :, 0] + (rc[v, :, 1] - rc[v, :, 0]) * rng.uniform(0.1, 0.9, (N_IN, 3))
    outside = rc[:, :, 1].max(0) + rng.uniform(100.0, 1000.0, (N_OUT, 3))
    d = rng.normal(size=(N_IN + N_OUT, 3))
    # dE/dx 1.5-20 MeV/cm, an electron's range: JAXTPC's box models give R = ln(max(alpha + xi, 1)) / xi, exactly 0
    # (no charge, every quantum light) where alpha + xi <= 1, below ~0.3 MeV/cm at ND-LAr's 0.5 kV/cm
    dx = rng.uniform(0.5, 5.0, N_IN + N_OUT)
    de = rng.uniform(1.5, 20.0, N_IN + N_OUT) * dx / 10.0
    dep = (np.concatenate([inside, outside]), d / np.linalg.norm(d, axis=1, keepdims=True), dx,
           rng.uniform(0, 100, N_IN + N_OUT), de)
    return sim, S.jaxtpc_photon_fn(sim, N_PAD), dep


def test_photons_in_deposit_order(setup):
    sim, fn, (pos, d, dx, t, de) = setup
    with ch.jaxtpc_precision():
        L, Q, ov = fn(*S.pad_deposits(N_PAD, pos, d, dx, t, de), sim.default_sim_params)
    L, Q = np.asarray(L), np.asarray(Q)
    assert float(ov) == 0.0
    assert np.all(L[:N_IN] > 0) and np.all(Q[:N_IN] > 0)
    assert np.all(L[N_IN:] == 0) and np.all(Q[N_IN:] == 0)  # outside every volume, and padding
    rp = sim.default_sim_params.recomb_params
    w_ph = float(rp.w_value) * 1e-6 / (1.0 + float(rp.excitation_ratio))
    np.testing.assert_allclose(L[:N_IN] + Q[:N_IN], de[:N_IN] / w_ph, rtol=1e-4)  # L + Q = dE / W_ph


def test_recombination_gradient_conserves_quanta(setup):
    sim, fn, (pos, d, dx, t, de) = setup
    args = S.pad_deposits(N_PAD, pos, d, dx, t, de)

    def sums(a):
        sp = sim.default_sim_params
        sp = sp._replace(recomb_params=sp.recomb_params._replace(alpha=sp.recomb_params.alpha * a))
        L, Q, _ = fn(*args, sp)
        return jnp.stack([L.sum(), Q.sum()])

    with ch.jaxtpc_precision():
        _, (dl, dq) = jax.jvp(sums, (jnp.float32(1.0),), (jnp.float32(1.0),))
    assert float(dl) != 0.0
    np.testing.assert_allclose(float(dl), -float(dq), rtol=1e-3)  # light gains what charge loses


def test_pad_deposits_shapes_and_mask():
    pos, d = np.ones((3, 3)), np.tile([1.0, 0, 0], (3, 1))
    p, dd, dx, t, de, valid = S.pad_deposits(5, pos, d, [1, 2, 3], [0, 0, 0], [1, 1, 1])
    assert p.shape == (5, 3) and dd.shape == (5, 3) and de.shape == (5,)
    np.testing.assert_array_equal(valid, [True, True, True, False, False])
    np.testing.assert_array_equal(de[3:], 0.0)
    np.testing.assert_allclose(np.linalg.norm(dd, axis=1), 1.0)
    with pytest.raises(ValueError):
        S.pad_deposits(2, pos, d, [1, 2, 3], [0, 0, 0], [1, 1, 1])


def test_light_simulator_any_pad(setup):
    """A power-of-two total_pad above JAXTPC's 50,000 response cap and not a multiple of its 5000 hit chunk."""
    with ch.jaxtpc_precision():
        sim = S.light_simulator(str(ch.ndlar_template()), 1 << 16)
    assert sim.config.total_pad == 1 << 16
