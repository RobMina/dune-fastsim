"""dunefastsim.light.compat: the names lumen 0.2 uses that JAX 0.12 removed, put back and behaving as before. lumen
itself is checked against its own test suite on the batch cluster (README, "JAX 0.12"), not here."""

import jax
import jax.numpy as jnp
import numpy as np

import dunefastsim.light  # noqa: F401 -- applies the compatibility names
from dunefastsim.light import compat


def test_apply_is_idempotent_and_leaves_existing_names():
    assert compat.apply() == ()  # already applied on import, or JAX still has them


def test_is_concrete_tells_values_from_traced():
    seen = []

    @jax.jit
    def f(x):
        seen.append(jax.core.is_concrete(x))
        return x

    f(jnp.ones(3))
    assert jax.core.is_concrete(jnp.ones(3)) and seen == [False]


def test_enable_x64_is_a_context_that_restores():
    from jax.experimental import enable_x64

    before = jax.config.jax_enable_x64
    with enable_x64():
        assert jnp.asarray(np.float64(1.0)).dtype == jnp.float64
    with enable_x64(False):
        assert jnp.asarray(np.float64(1.0)).dtype == jnp.float32
    assert jax.config.jax_enable_x64 == before


def test_batch_tracer_is_what_vmap_traces_with():
    from jax.interpreters.batching import BatchTracer

    seen = []

    def f(x):
        seen.append(isinstance(x, BatchTracer))
        return x

    jax.vmap(f)(jnp.ones(3))
    assert seen == [True]
