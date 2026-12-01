"""Run lumen 0.2 on JAX 0.12: put back the three names lumen uses that JAX removed from its public modules.

lumen 0.2 pins ``jax==0.6.2`` (its decisions.md, 7); dune-fastsim runs on JAX 0.12.0.1, which BdNMC's port locks. On
0.12 lumen fails only where it uses ``jax.core.is_concrete``, ``jax.experimental.enable_x64`` and
``jax.interpreters.batching.BatchTracer``. :func:`apply` sets each one that is missing to its 0.12 equivalent:

- ``jax.core.is_concrete``: ``jax._src.core.is_concrete`` (the same function, no longer exported);
- ``jax.experimental.enable_x64(new_val=True)``: ``jax.enable_x64(new_val)``, the same thread-local context;
- ``jax.interpreters.batching.BatchTracer``: ``jax._src.interpreters.batching.BatchTracer``.

Two of the three come from ``jax._src``, JAX's private modules: this is a stopgap until lumen moves to public API.
Where JAX still has a name it is left alone, so on 0.6.2 :func:`apply` changes nothing.

With it, lumen v0.2.0's tests on JAX 0.12.0.1 give what they give on 0.6.2 on CPU and on an RTX A6000, except two
(UVA jobs 23597629, 23598543): one placement-overlap count off by 2 where the test allows 1 (CPU), and the persistent
compilation cache test on the GPU, which misses intermittently. The miss is JAX's, not lumen's: JAX 0.12 puts the GPU
topology fingerprint into every cache key, and that fingerprint includes the PCIe bandwidth XLA reads at start-up
(``GpuDeviceInfoProto.pcie_bandwidth``: 4 GiB/s on an idle A6000's power-saving link, 32 GiB/s otherwise; jobs
23672704-23673010). A process that starts at the other link speed recompiles everything; programs loaded from the
cache are bitwise those of a fresh compile, so the cache is safe to use, it only costs compile time when it misses.

``import dunefastsim.light`` applies it. As a pytest plugin (``-p dunefastsim.light.compat``) it applies it before a
test suite imports lumen; a ``sitecustomize`` that calls :func:`apply` also covers lumen's subprocesses.
"""

from __future__ import annotations


def apply() -> tuple[str, ...]:
    """Set the missing names; returns those set (empty where JAX has them all)."""
    import jax
    import jax.core
    import jax.experimental
    import jax.interpreters.batching as batching

    added = []
    if not hasattr(jax.core, "is_concrete"):
        from jax._src.core import is_concrete

        jax.core.is_concrete = is_concrete
        added.append("jax.core.is_concrete")
    if not hasattr(jax.experimental, "enable_x64"):

        def enable_x64(new_val: bool = True):
            """jax.experimental.enable_x64 as before JAX 0.12: a context with 64-bit mode set to ``new_val``."""
            return jax.enable_x64(new_val)

        jax.experimental.enable_x64 = enable_x64
        added.append("jax.experimental.enable_x64")
    if not hasattr(batching, "BatchTracer"):
        from jax._src.interpreters.batching import BatchTracer

        batching.BatchTracer = BatchTracer
        added.append("jax.interpreters.batching.BatchTracer")
    return tuple(added)


def pytest_configure(config):  # noqa: ARG001 -- pytest plugin hook
    apply()
