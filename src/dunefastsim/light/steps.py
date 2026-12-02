"""Deposits -> lumen's ``ScintillationSteps`` on lumen-tpc's ``dune_ndlar`` (the light side of the chain, forward).

A deposit, Geant4's step record or option B's, is a midpoint (detector frame, mm), a unit direction, a length ``dx``
(mm), a time (ns) and an energy (MeV). lumen wants a step's two ends in its world frame (m), the GDML's: lumen-tpc
converts ND-LAr from the TDR GDML v1.0.3, whose 70 ``volTPCActive`` boxes sit exactly where DUNE's v2026.03.06 hall
GDML puts them (UVA job 23699995: centres and half-sizes equal to 0.0 mm), and lumen's 1400 ArCLight tiles are
centred on the same point. So the detector frame of :mod:`dunefastsim.geometry.ndlar` maps to lumen's world by the
same offset, ``ND_HALL_V2026_03_06_OFFSET_M``, and a step is the chord ``mid -+ dir dx / 2``.

The functions here are written in ``jax.numpy`` with fixed shapes (``n_pad`` rows; rows past the deposits, and masked
rows, carry no energy: lumen's padding step, ``ScintillationSteps.LIGHTLESS``), so the conversion runs on the device
under ``jax.jit`` and one compiled ``lumen.simulate`` serves every event padded to the same size.

lumen's scintillation is the material's (``materials/LAr/SCINTILLATIONYIELD`` and its two components) times the
energy deposited, Birks off (``birks`` 0): it does not see the drift field. To give lumen JAXTPC's light instead
(recombination at each deposit's dE/dx and angle to the field, L = dE / W_ph - Q, so light and charge anti-correlate
deposit by deposit), :func:`jaxtpc_photon_fn` computes JAXTPC's photons per deposit and each step's ``edep`` becomes
photons / lumen's nominal yield: lumen then emits JAXTPC's photon count, its SCINTILLATIONYIELD scale acts as a light
yield relative to JAXTPC's (1 at nominal), and a derivative in JAXTPC's recombination parameters reaches the light
through ``edep`` (a ``reweight`` parameter of lumen's source).

    seg = segments(pos_mm, dirn, dx_mm, t_ns, de_mev, n_pad=4096)
    src = source(det.params(), seg)
    light = lumen.simulate(det, src, det.params(), samples=1 << 16, seed=0, speed="exact")

    photons, charge, _ = jaxtpc_photon_fn(sim, 4096)(*pad_deposits(4096, pos_mm, dirn, dx_mm, t_ns, de_mev),
                                                      sim.default_sim_params)
    seg = segments(pos_mm, dirn, dx_mm, t_ns, photons[:n] / nominal_yield(det.params()), n_pad=4096)
"""

from __future__ import annotations

import numpy as np

from dunefastsim.geometry.ndlar import ND_HALL_V2026_03_06_OFFSET_M

WORLD_OFFSET_M = ND_HALL_V2026_03_06_OFFSET_M  # detector frame -> lumen-tpc dune_ndlar world (m)
MIN_STEP_M = 1e-6  # a step's length floor (m): a zero-length step has no defined dE/dx for Birks
MATERIAL = "LAr"


def directions(theta, phi):
    """Unit vectors (n, 3) from a step record's (theta, phi) = (acos d_z, atan2(d_y, d_x))."""
    import jax.numpy as jnp

    th, ph = jnp.asarray(theta), jnp.asarray(phi)
    return jnp.stack([jnp.sin(th) * jnp.cos(ph), jnp.sin(th) * jnp.sin(ph), jnp.cos(th)], -1)


def inside(pos_mm, lo_mm, hi_mm):
    """Whether each point (n, 3) lies in any of the boxes [lo, hi) (V, 3) (detector frame, mm)."""
    import jax.numpy as jnp

    p = jnp.asarray(pos_mm)[:, None, :]
    return jnp.any(jnp.all((p >= jnp.asarray(lo_mm)) & (p < jnp.asarray(hi_mm)), -1), -1)


def segments(pos_mm, dirn, dx_mm, t_ns, de_mev, mask=None, n_pad: int | None = None, offset_m=WORLD_OFFSET_M):
    """lumen step fields (start, end, t_start, t_end, edep, step_length; m, ns, MeV) of n deposits, padded to
    ``n_pad`` rows (default n). Masked-out rows and padding rows carry no energy."""  # noqa: D205
    import jax.numpy as jnp

    f32 = jnp.float32
    off = jnp.asarray(offset_m, f32)
    pos, d = jnp.asarray(pos_mm, f32), jnp.asarray(dirn, f32)
    n = pos.shape[0]
    n_pad = n if n_pad is None else int(n_pad)
    if n_pad < n:
        raise ValueError(f"segments: {n} deposits do not fit n_pad={n_pad}")
    length = jnp.maximum(jnp.asarray(dx_mm, f32) / 1000.0, MIN_STEP_M)
    mid = pos / 1000.0 + off
    half = 0.5 * length[:, None] * d
    de = jnp.asarray(de_mev, f32)
    if mask is not None:
        de = jnp.where(jnp.asarray(mask), de, 0.0)
    t = jnp.asarray(t_ns, f32)
    k = n_pad - n
    pad1 = lambda a, v: jnp.concatenate([a, jnp.full((k,), v, f32)])  # noqa: E731
    pad3 = lambda a, v: jnp.concatenate([a, jnp.broadcast_to(jnp.asarray(v, f32), (k, 3))])  # noqa: E731
    return {
        "start": pad3(mid - half, off),
        "end": pad3(mid + half, off + jnp.array([MIN_STEP_M, 0.0, 0.0], f32)),
        "t_start": pad1(t, 0.0),
        "t_end": pad1(t, 0.0),
        "edep": pad1(de, 0.0),
        "step_length": pad1(length, MIN_STEP_M),
    }


def light_simulator(config_yaml, total_pad: int):
    """A JAXTPC DetectorSimulator for :func:`jaxtpc_photon_fn` (charge and light only, no readout run).

    JAXTPC wants ``total_pad`` a multiple of its response chunk and, as a pixel detector forces its track hits on, of
    its hit chunk (5000). The light path runs neither, so both are set to divide ``total_pad``: the hit chunk to
    ``total_pad``, the response chunk to ``total_pad`` halved while above 50,000 and even (``make_simulator``'s cap).
    """
    from dunefastsim import charge as ch

    ch._tools()
    from tools.config import create_track_hits_config

    rc = int(total_pad)
    while rc > 50_000 and rc % 2 == 0:
        rc //= 2
    return ch.make_simulator(config_yaml, total_pad=total_pad, response_chunk_size=rc,
                             track_config=create_track_hits_config(hits_chunk_size=int(total_pad)))


def jaxtpc_photon_fn(sim, total_pad: int, group_size: int = 5, gap_threshold_mm: float = 5.0):
    """jit-compiled ``(pos_mm, dirn, dx_mm, t_ns, de_mev, valid, sim_params) -> (photons, charge, overflow_mev)``:
    JAXTPC's scintillation photons and recombined electrons per input deposit (N,), for a fixed N.

    The deposits go through :func:`dunefastsim.charge.device.split_volumes` (JAXTPC's volumes of ``sim.config``; a
    deposit outside every volume, or beyond ``total_pad`` in one, gets 0) and JAXTPC's light calculator
    (recombination at the deposit's dE/dx and angle to the drift field; L = dE / W_ph - Q), and each slot's numbers
    are scattered back to the deposit it came from. Differentiable in ``sim_params`` (the recombination parameters,
    the field) and in the deposit energies. Call it with 64-bit mode off (``charge.jaxtpc_precision``); build ``sim``
    with :func:`light_simulator`.
    """  # noqa: D205
    import jax
    import jax.numpy as jnp

    from dunefastsim.charge import device as dv

    vt = dv.volume_table(sim.config)

    def f(pos, d, dx, t, de, valid, sim_params):
        n = pos.shape[0]
        theta = jnp.arccos(jnp.clip(d[:, 2], -1.0, 1.0))
        phi = jnp.arctan2(d[:, 1], d[:, 0])
        z = jnp.zeros(n, jnp.int32)
        stacked, info = dv.split_volumes(vt, total_pad, pos, de, dx, theta, phi, z, t / 1000.0, z, z, z, valid,
                                         group_size, gap_threshold_mm)
        q, light = dv.light_stacked(sim, stacked, sim_params)
        idx = jnp.where(info.original_index >= 0, info.original_index, n).ravel()
        back = lambda a: jnp.zeros(n, a.dtype).at[idx].add(a.ravel(), mode="drop")  # noqa: E731
        return back(light), back(q), info.overflow_mev

    return jax.jit(f)


def pad_deposits(n_pad: int, pos_mm, dirn, dx_mm, t_ns, de_mev):
    """The five deposit arrays padded to ``n_pad`` rows (float32), and the valid mask."""
    n = len(de_mev)
    if n > n_pad:
        raise ValueError(f"pad_deposits: {n} deposits do not fit n_pad={n_pad}")
    k = n_pad - n
    p2 = lambda a, v: np.concatenate([np.asarray(a, np.float32).reshape(n, 3), np.full((k, 3), v, np.float32)])  # noqa: E731
    p1 = lambda a: np.concatenate([np.asarray(a, np.float32), np.zeros(k, np.float32)])  # noqa: E731
    return (p2(pos_mm, 0.0), p2(dirn, 0.0) + np.array([0, 0, 1], np.float32) * (np.arange(n_pad) >= n)[:, None],
            p1(dx_mm), p1(t_ns), p1(de_mev), np.arange(n_pad) < n)


def nominal_yield(params, material: str = MATERIAL) -> float:
    """lumen's nominal scintillation yield of ``material`` (photons per MeV)."""
    return float(np.asarray(params[f"materials/{material}/SCINTILLATIONYIELD"]))


def source(params, seg: dict, material: str = MATERIAL, label=None):
    """lumen's ScintillationSteps of ``material`` over the step fields ``seg`` (``segments``); ``label`` (int, per
    row) is each step's event for ``lumen.simulate(..., events=E)``."""  # noqa: D205
    from lumen.sources.steps import ScintillationSteps

    return ScintillationSteps.of(params, material, **seg, **({} if label is None else {"label": label}))


def from_step_record(sd: dict):
    """(pos_mm, dirn, dx_mm, t_ns, de_mev) of a step record's event (JAXTPC ``extract_step_arrays``)."""
    pos = np.asarray(sd["position"], np.float32).reshape(-1, 3)
    d = np.asarray(directions(np.asarray(sd["theta"], np.float32), np.asarray(sd["phi"], np.float32)))
    return pos, d, np.asarray(sd["dx"], np.float32), np.asarray(sd["t"], np.float32), np.asarray(sd["de"], np.float32)


def from_option_b(ev: dict):
    """(pos_mm, dirn, dx_mm, t_ns, de_mev) of one option B event (``transport.cascade.split_events``)."""
    g = lambda k: np.asarray(ev[k], np.float32)  # noqa: E731
    return g("positions_mm").reshape(-1, 3), g("dir").reshape(-1, 3), g("dx"), g("t"), g("de")


def summary(light) -> dict:
    """Totals of a Light: summed expected arrivals and its Monte Carlo error, sensors lit, arrival-weighted time."""
    a = np.asarray(light.arrivals, np.float64)
    e = np.asarray(light.arrivals_error, np.float64)
    t = np.asarray(light.mean_arrival_time, np.float64)
    tot = float(a.sum())
    w = a > 0
    return {"arrivals": tot, "error": float(np.sqrt((e**2).sum())), "lit": int(w.sum()),
            "mean_time_ns": float((a[w] * t[w]).sum() / tot) if tot > 0 else float("nan")}
