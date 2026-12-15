"""BdNMC (JAX port) -> option B -> JAXTPC on the device (B3's chain).

BdNMC's port generates dark-matter scatters with ``pipeline.events(..., stream=True)``, which leaves each batch's
accepted rows on the device: the recoil electron's four-momentum (GeV) and its vertex and time (m and s, BdNMC's beam
frame). Each electron becomes an option B primary in ND-LAr's frame (bdnmc-dune's ``geometry.frame_from_card``: the
detector-centred frame by default, ``gdml_offset`` for a GDML's world frame), option B showers it, ``charge.device``
splits each shower into JAXTPC's drift volumes and JAXTPC computes charge and light, all on the device. Only per-event
totals come back to the host, and the electrons' energies, which the host uses to pack showers into option B's
buffer (at most ``budget_mev`` and ``b_batch`` showers per call).

With ``ref``, a step file simulated from a run of the same card and seed, Geant4's steps go through the same JAXTPC
simulator, and chain events are paired with reference events by content (kinetic energy, vertex, direction): the
paired events are the same scatters, compared event by event; the rest only as a sample. The port reproduces a run
event by event on GPUs (batch-invariant); on CPU its last bits differ between machines and a rejection step then
draws differently, so on another CPU node only part of the events pair (1457 of the first 2000 on the eta reference).

The port runs in float32 by default and turns JAX's 64-bit mode off on import. It runs here inside
:func:`generator_precision` (64-bit mode set globally: the port dispatches from a worker thread, which thread-local
contexts do not reach), JAXTPC inside ``charge.jaxtpc_precision`` and option B in float64 (or float32, ``b_dtype``).
The port needs JAX >= 0.11 (it locks 0.12.0.1); JAXTPC (declares jax<0.7) and option B pass their tests on 0.12.0.1.

With ``light`` (lumen-tpc's ``dune_ndlar`` converted with ``lumen.convert``), the light goes on to the 1400 ArCLight
tiles through lumen, still on the device: each event's JAXTPC photons are scattered back onto option B's buffer rows
(``SplitInfo.original_index``), and one ``lumen.simulate(..., events=b_batch)`` per buffer traces all its showers,
each row labelled by its shower and carrying its JAXTPC photons as energy (photons / lumen's nominal yield, as
``light.steps.jaxtpc_photon_fn``). lumen runs at speed "exact" with ``light_samples`` Monte Carlo photons per shower
slot. Tile times are relative to each shower's start (the vertex time is in the per-event rows). With ``ref``, each
Geant4 event goes through JAXTPC's photons and lumen the same way, one event per call.

CLI: python -m dunefastsim.ldm.chain card.dat --trials N --config ndlar.yaml --out report.json [--seed S]
     [--ref steps.h5] [--max-events N] [--total-pad N] [--light dune_ndlar.lumen] [--light-samples S]
"""

from __future__ import annotations

import contextlib
import json
import time

import numpy as np

M_E_MEV = 0.51099895


@contextlib.contextmanager
def generator_precision():
    """64-bit mode as BdNMC's port runs (its PRECISION), set globally for the block and restored after. Not the
    thread-local ``jax.enable_x64`` / ``disable_x64`` contexts: the port dispatches batches from a worker thread, which
    does not see them (it then traces with 64-bit mode on and its int32 loop counters fail)."""
    import bdnmc_jax
    import jax

    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", bdnmc_jax.PRECISION == "float64")
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", old)


def frame(card, gdml_offset=(0.0, 0.0, 0.0)):
    """(origin m, rotation 3x3) of ND-LAr's frame for a BdNMC card: r_det = rotation (r - origin)."""
    from bdnmc_dune import geometry

    origin, rot = geometry.frame_from_card(str(card), gdml_offset)
    return np.asarray(origin, float), np.asarray(rot, float)


def primaries(rows, n, origin, rot, dtype=None):
    """Option B primaries from accepted BdNMC rows (device arrays): kinetic energy (MeV), vertex (mm, ND-LAr frame),
    unit direction and vertex time (ns), each (n,), on the device."""
    import jax.numpy as jnp

    dt = jnp.float64 if dtype is None else dtype
    e4 = jnp.asarray(rows["electron"][:n]).astype(dt)
    v4 = jnp.asarray(rows["vertex"][:n]).astype(dt)
    o, r = jnp.asarray(origin, dt), jnp.asarray(rot, dt)
    pos = (v4[:, :3] - o) @ r.T * 1000.0
    p = e4[:, 1:] @ r.T
    d = p / jnp.linalg.norm(p, axis=1, keepdims=True)
    ke = e4[:, 0] * 1000.0 - M_E_MEV
    return {"ke": ke, "vtx": pos, "dir": d, "t_ns": v4[:, 3] * 1e9}


def run(card, n_trials, config_yaml, seed=None, ref=None, max_events=None, total_pad=100_000, b_batch=64,
        budget_mev=120_000.0, b_dtype="float64", key_seed=0, gdml_offset=(0.0, 0.0, 0.0), n_ref=None, light=None,
        light_samples=1 << 16):
    import bdnmc_jax  # sets 64-bit mode to its precision; option B is set up after it
    from bdnmc_jax import pipeline

    import jax
    import jax.numpy as jnp

    if b_dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    from dunefastsim import charge as ch
    from dunefastsim.charge import device as dv
    from dunefastsim.charge.compare import _sums
    from dunefastsim.transport import cascade as cs
    from dunefastsim.transport import emphysics as em
    from hepsimkernels.device.shapes import bucket  # padded sizes: one compiled shape per power of two

    sync = jax.block_until_ready
    t = {"generator": 0.0, "primaries": 0.0, "option_B": 0.0, "split_and_charge": 0.0, "geant4_light": 0.0,
         "tiles": 0.0, "geant4_tiles": 0.0}

    t0 = time.perf_counter()
    with generator_precision():
        res = pipeline.events(str(card), int(n_trials), seed=seed, stream=True)
        sync([d for d, _ in res["device_rows"]])
    t["generator"] = time.perf_counter() - t0

    sim = ch.make_simulator(config_yaml, total_pad=total_pad)
    cfg = sim.config
    origin, rot = frame(card, gdml_offset)
    jdt = jnp.float64 if b_dtype == "float64" else jnp.float32
    host_tables = em.build_tables()
    fb = cs.make_showers_fn(cs.device_tables(host_tables, jdt),
                            cs.Config(n_cap=16384, m_cap=1 << 20, fill=0.15))
    split = dv.make_event_split(dv.volume_table(cfg), total_pad)
    key = jax.random.PRNGKey(key_seed)
    if light is not None:
        from dunefastsim import light as _light  # noqa: F401 -- light.compat before lumen
        from dunefastsim.light import steps as S

        import lumen

        det = lumen.load(str(light))
        lparams = det.params()
        y0 = S.nominal_yield(lparams)
        tiles_b = None

    t0 = time.perf_counter()
    prims = [primaries(d, n, origin, rot, jdt) for d, n in res["device_rows"] if n > 0]
    prim = {k: jnp.concatenate([p[k] for p in prims]) for k in prims[0]} if prims else None
    n_acc = 0 if prim is None else int(prim["ke"].shape[0])
    n = n_acc if max_events is None else min(int(max_events), n_acc)
    prim = {k: v[:n] for k, v in prim.items()}
    sync(prim)
    t["primaries"] = time.perf_counter() - t0
    ke_host = np.asarray(prim["ke"])  # the host packs showers into buffers by energy

    from dunefastsim.transport.compare import energy_batches

    per = []  # per event: device scalars (ke, e in volumes, charge, photons, overflow, lost, nuclear)
    tile_rows = {}  # event -> (arrivals, error, lit) on the tiles
    for g, idx in enumerate(energy_batches(ke_host, budget_mev, b_batch)):
        pad = b_batch - len(idx)
        ii = jnp.asarray(np.pad(idx, (0, pad)))
        live = jnp.arange(b_batch) < len(idx)
        e = jnp.where(live, prim["ke"][ii], 0.0)
        v = jnp.where(live[:, None], prim["vtx"][ii], 0.0)
        d = jnp.where(live[:, None], prim["dir"][ii], jnp.array([0.0, 0.0, 1.0], jdt))
        t0 = time.perf_counter()
        # keyed streams: each shower from its primary's content and key_seed alone (on the device)
        out = sync(fb(jax.random.fold_in(key, g), e, v, d, cs.primary_keys(key_seed, e, v, d, xp=jnp)))
        t["option_B"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        m_cap = out.de.shape[0]
        lbuf = jnp.zeros(m_cap, jnp.float32) if light is not None else None
        for j, i in enumerate(idx):
            stacked, info = split(out, j, prim["t_ns"][i])
            with ch.jaxtpc_precision():
                q, L = dv.light_stacked(sim, stacked)
            if light is not None:  # this shower's JAXTPC photons back onto its buffer rows
                oi = jnp.where(info.original_index >= 0, info.original_index, m_cap).ravel()
                lbuf = lbuf.at[oi].add(L.ravel().astype(jnp.float32), mode="drop")
            per.append(sync((prim["ke"][i], stacked.de.sum(), q.sum(), L.sum(), info.overflow_mev, out.lost_mev[j],
                             out.nuclear_mev[j])))
        t["split_and_charge"] += time.perf_counter() - t0
        if light is not None:  # every shower of the buffer through lumen in one call, an event axis of b_batch
            t0 = time.perf_counter()
            nb = min(bucket(int(out.n), lo=1024), m_cap)
            valid = (jnp.arange(nb) < out.n) & (out.anc[:nb] < len(idx))
            label = jnp.where(valid, out.anc[:nb], 0).astype(jnp.int32)
            with ch.jaxtpc_precision():
                seg = S.segments(out.pos[:nb], out.dirn[:nb], out.dx[:nb], out.t[:nb],
                                 jnp.where(valid, lbuf[:nb], 0.0) / y0)
                lt = lumen.simulate(det, S.source(lparams, seg, label=label), lparams, samples=light_samples * b_batch,
                                    seed=key_seed + g, events=b_batch, speed="exact")
                arr = np.asarray(lt.arrivals, np.float64)  # (b_batch, tiles)
                err = np.asarray(lt.arrivals_error, np.float64)
            for j, i in enumerate(idx):
                tile_rows[int(i)] = (float(arr[j].sum()), float(np.sqrt((err[j] ** 2).sum())), int((arr[j] > 0).sum()))
            tb = arr[: len(idx)].sum(0)
            tiles_b = tb if tiles_b is None else tiles_b + tb
            t["tiles"] += time.perf_counter() - t0
    rows_b = np.array(jax.device_get(per), np.float64) if per else np.zeros((0, 7))

    report = {"card": str(card), "trials": int(res["trials"]), "seed": res["seed"], "accepted": int(res["accepted"]),
              "se": float(res["se"]), "generator_precision": bdnmc_jax.PRECISION, "backend": jax.default_backend(),
              "events": int(n), "option_B_dtype": b_dtype, "total_pad": total_pad, "config": str(config_yaml),
              "option_B_tables_fingerprint": em.tables_fingerprint(host_tables),
              "seconds": t, "seconds_per_event": {k: v / max(n, 1) for k, v in t.items() if k != "generator"},
              "option_B": _side(rows_b[:, :4]) | {
                  "overflow_mev": float(rows_b[:, 4].sum()), "lost_mev": float(rows_b[:, 5].sum()),
                  "nuclear_over_ke": float(rows_b[:, 6].sum() / max(rows_b[:, 0].sum(), 1e-30)),
                  "per_event": rows_b.round(4).tolist()}}
    if light is not None:
        tl = np.array([tile_rows[i] for i in range(n)], np.float64).reshape(-1, 3)
        report["option_B"]["tiles"] = _tiles(rows_b[:, 1], tl) | {"per_event_arrivals_error_lit": tl.round(3).tolist(),
                                                                   "per_tile": tiles_b.round(2).tolist()}
        report["light"] = {"detector": str(light), "samples_per_shower_slot": light_samples, "speed": "exact",
                           "source": "JAXTPC photons per deposit", "lumen_nominal_yield_per_mev": y0}

    if ref is not None:
        from dunefastsim.transport.compare import primaries as ref_primaries

        rv, rd, rk = ref_primaries(str(ref))
        m = len(rk) if n_ref is None else min(len(rk), int(n_ref))
        rv, rd, rk = rv[:m], rd[:m] / np.linalg.norm(rd[:m], axis=1, keepdims=True), rk[:m]
        pv, pdir, pk = (np.asarray(prim[k]) for k in ("vtx", "dir", "ke"))
        # Pair chain events with reference events by content (the port reproduces a run event by event only on the
        # same kind of device: on GPU it is batch-invariant, on CPU last bits differ between machines and a
        # rejection step then draws differently).
        order = np.argsort(rk)
        pairs = []
        for i in range(n):
            j0 = np.searchsorted(rk[order], pk[i] * (1 - 1e-5))
            for j in order[j0:j0 + 8]:
                if (abs(rk[j] / pk[i] - 1) < 1e-5 and np.abs(rv[j] - pv[i]).max() < 1.0
                        and float(pdir[i] @ rd[j]) > 1 - 1e-8):
                    pairs.append((i, int(j)))
                    break
        pi = np.array([p[0] for p in pairs], int)
        pj = np.array([p[1] for p in pairs], int)
        report["pairing"] = {
            "chain_events": int(n), "reference_events": int(m), "paired": len(pairs),
            "criteria": "KE within 1e-5, vertex within 1 mm, direction within 1.4e-4 rad",
            "max_vertex_mm": float(np.abs(pv[pi] - rv[pj]).max()) if len(pairs) else None,
            "max_ke_rel": float(np.abs(pk[pi] / rk[pj] - 1).max()) if len(pairs) else None}
        g4 = []
        for i in range(m):
            t0 = time.perf_counter()
            lit = ch.light(sim, ch.step_file_deposits(str(ref), i, cfg))
            g4.append((float(rk[i]), *_sums(lit)))
            t["geant4_light"] += time.perf_counter() - t0
        g4 = np.array(g4)
        keys = ("energy_in_volumes_over_ke", "charge_e_per_mev", "photons_per_mev")
        report["geant4"] = _side(g4) | {"per_event": g4.round(4).tolist()}
        if light is not None:  # Geant4's events through JAXTPC's photons and lumen, one per call
            t0 = time.perf_counter()
            _, loader, _ = ch._tools()
            with loader.ParticleStepExtractor(str(ref)) as ex:
                evs = [S.from_step_record(ex.extract_step_arrays(i)) for i in range(m)]
            n_pad = bucket(max(len(e[4]) for e in evs), lo=1024)
            lsim = S.light_simulator(config_yaml, n_pad)
            photon_fn = S.jaxtpc_photon_fn(lsim, n_pad)
            tg, tiles_g = [], None
            with ch.jaxtpc_precision():
                for i, (pos, d, dx, tt, de) in enumerate(evs):
                    Lg = np.asarray(photon_fn(*S.pad_deposits(n_pad, pos, d, dx, tt, de), lsim.default_sim_params)[0])
                    seg = S.segments(pos, d, dx, tt, Lg[: len(de)] / y0, n_pad=n_pad)
                    lt = lumen.simulate(det, S.source(lparams, seg), lparams, samples=light_samples, seed=key_seed + i,
                                        speed="exact")
                    s = S.summary(lt)
                    tg.append((s["arrivals"], s["error"], s["lit"]))
                    a = np.asarray(lt.arrivals, np.float64)
                    tiles_g = a if tiles_g is None else tiles_g + a
            t["geant4_tiles"] = time.perf_counter() - t0
            tg = np.array(tg, np.float64)
            report["geant4"]["tiles"] = _tiles(g4[:, 1], tg) | {"per_event_arrivals_error_lit": tg.round(3).tolist(),
                                                                  "per_tile": tiles_g.round(2).tolist()}
        report["ratio_B_over_G4_same_sample_different_events"] = {
            k: report["option_B"][k] / report["geant4"][k] for k in keys}
        if light is not None:
            report["ratio_B_over_G4_same_sample_different_events"]["tiles_arrivals_per_mev"] = (
                report["option_B"]["tiles"]["arrivals_per_mev"] / report["geant4"]["tiles"]["arrivals_per_mev"])
        if len(pairs) > 1:
            b, g = _side(rows_b[pi, :4]), _side(g4[pj])
            from dunefastsim.paired import paired_report  # the same scatters: pairs are paired units

            report["paired"] = {"option_B": b, "geant4": g, "ratio_B_over_G4": {k: b[k] / g[k] for k in keys},
                                "pairs": [[int(a), int(c)] for a, c in pairs]}
            tot = {"charge": (g4[pj, 2], rows_b[pi, 2]), "photons": (g4[pj, 3], rows_b[pi, 3])}
            if light is not None:
                tot["tile_arrivals"] = (tg[pj, 0], tl[pi, 0])
            report["paired"]["paired_B_over_G4"] = paired_report(g4[pj, 1], rows_b[pi, 1], **tot)
            if light is not None:
                tb_, tg_ = _tiles(rows_b[pi, 1], tl[pi]), _tiles(g4[pj, 1], tg[pj])
                report["paired"]["option_B"]["tiles"], report["paired"]["geant4"]["tiles"] = tb_, tg_
                report["paired"]["ratio_B_over_G4"]["tiles_arrivals_per_mev"] = (tb_["arrivals_per_mev"]
                                                                                 / tg_["arrivals_per_mev"])
                ok = (rows_b[pi, 1] > 1.0) & (g4[pj, 1] > 1.0)
                r = (tl[pi, 0] / rows_b[pi, 1])[ok] / (tg[pj, 0] / g4[pj, 1])[ok]
                report["paired"]["tiles_per_event_ratio_q10_50_90"] = np.quantile(r, [0.1, 0.5, 0.9]).round(4).tolist()
    return report


def _tiles(e_vol, tl):
    """Tile totals of a side: expected arrivals per MeV in the volumes, its Monte Carlo error, per-event quantiles,
    median tiles lit."""  # noqa: D205
    e, a, err = np.asarray(e_vol, np.float64), tl[:, 0], tl[:, 1]
    ok = e > 1.0
    return {"arrivals_per_mev": float(a.sum() / e.sum()), "arrivals_per_mev_mc_error": float(np.sqrt((err**2).sum())
                                                                                           / e.sum()),
            "arrivals_per_mev_per_event_q10_50_90": np.quantile(a[ok] / e[ok], [0.1, 0.5, 0.9]).round(2).tolist(),
            "lit_median": float(np.median(tl[:, 2]))}


def _side(a):
    ke, e, q, L = np.asarray(a, np.float64).T
    ok = e > 1.0
    return {"events": int(len(ke)), "energy_in_volumes_over_ke": float(e.sum() / ke.sum()),
            "charge_e_per_mev": float(q.sum() / e.sum()), "photons_per_mev": float(L.sum() / e.sum()),
            "charge_e_per_mev_per_event_q10_50_90": np.quantile(q[ok] / e[ok], [0.1, 0.5, 0.9]).round(1).tolist()}


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m dunefastsim.ldm.chain")
    p.add_argument("card")
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ref", default=None, help="Geant4 step file simulated from the same generator run")
    p.add_argument("--n-ref", type=int, default=None, help="reference events to compare (default: all in --ref)")
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument("--total-pad", type=int, default=100_000)
    p.add_argument("--b-dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--light", default=None, help="lumen-tpc dune_ndlar (lumen.convert): light on to the ArCLight tiles")
    p.add_argument("--light-samples", type=int, default=1 << 16, help="lumen Monte Carlo photons per shower")
    a = p.parse_args(argv)
    rep = run(a.card, a.trials, a.config, seed=a.seed, ref=a.ref, max_events=a.max_events, total_pad=a.total_pad,
              b_dtype=a.b_dtype, n_ref=a.n_ref, light=a.light, light_samples=a.light_samples)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    drop = ("per_event", "per_event_arrivals_error_lit", "per_tile", "pairs")
    short = {k: ({kk: ({x: y for x, y in vv.items() if x not in drop} if isinstance(vv, dict) else vv)
                  for kk, vv in v.items() if kk not in drop} if isinstance(v, dict) else v) for k, v in rep.items()}
    print(json.dumps(short, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
