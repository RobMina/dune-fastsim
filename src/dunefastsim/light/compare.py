"""Option B against Geant4 through lumen on ND-LAr's ArCLights (plan phase 6, forward only): light per event.

For each event of a Geant4 step-record file, the Geant4 steps and option B's shower of the same primary electron
(same vertex, direction and energy; as :mod:`dunefastsim.charge.compare` pairs them) become lumen
``ScintillationSteps`` (:mod:`dunefastsim.light.steps`), keeping only deposits inside the active boxes of a JAXTPC
config (both sides alike), and run through lumen-tpc's ``dune_ndlar`` at speed "exact" with the same sample count and
seed. Every event is padded to one row count, so lumen compiles once per side shape. The report compares, per event
and in total, the active energy, the expected photon arrivals at the 1400 ArCLight tiles (before the sensor model)
and their ratio to the energy, and the per-tile pattern summed over events.

``--source jaxtpc`` gives lumen JAXTPC's scintillation photons per deposit instead of lumen's yield times the energy
(:func:`dunefastsim.light.steps.jaxtpc_photon_fn`: recombination at each deposit's dE/dx and angle to the field), so
light and charge come from one recombination model; the report then also has JAXTPC's photons and charge per MeV and
the fraction of photons reaching the tiles.

CLI: python -m dunefastsim.light.compare steps.h5 --detector dune_ndlar.lumen --config ndlar.yaml --out light.json
     [--max-events N] [--samples S] [--source yield|jaxtpc]
"""

from __future__ import annotations

import json
import time

import numpy as np


def option_b_events(ref_path, n, seed=0, b_dtype="float64"):
    """Option B's shower of each of the first n primaries of a step-record file: per-event numpy deposits."""
    import jax

    from dunefastsim.transport import cascade as cs
    from dunefastsim.transport import compare as C
    from dunefastsim.transport import emphysics as em

    vtx, direc, ke = C.primaries(ref_path)
    jdt = jax.numpy.float64 if b_dtype == "float64" else jax.numpy.float32
    with jax.enable_x64(True):  # option B's uint64 stream keys; the floats stay in b_dtype
        fb = cs.make_showers_fn(cs.device_tables(em.build_tables(), jdt),
                                cs.Config(n_cap=16384, m_cap=1 << 20, fill=0.15))
        key = jax.random.PRNGKey(seed)
        out = [None] * n
        for g, idx in enumerate(C.energy_batches(ke[:n], 120000.0, 64)):
            pad = 64 - len(idx)
            e, v = np.pad(ke[idx], (0, pad)), np.pad(vtx[idx], ((0, pad), (0, 0)))
            d = np.pad(direc[idx], ((0, pad), (0, 0)), constant_values=1.0)
            dep = fb(jax.random.fold_in(key, g), e, v, d, cs.primary_keys(seed, e, v, d))  # keyed per primary
            evs = cs.split_events(dep, 64)[0]
            for j, i in enumerate(idx):
                out[int(i)] = evs[j]
    return out, ke[:n]


def run(ref_path, detector, config_yaml, max_events=None, samples=1 << 16, seed=0, b_dtype="float64",
        source="yield"):
    import jax
    import yaml

    from dunefastsim import light as _light  # noqa: F401 -- applies light.compat before lumen
    from dunefastsim import charge as ch
    from dunefastsim.charge import _tools
    from dunefastsim.geometry.ndlar import boxes_from_jaxtpc
    from dunefastsim.light import steps as S
    from dunefastsim.transport import compare as C

    import lumen

    with open(config_yaml) as fh:
        boxes = boxes_from_jaxtpc(yaml.safe_load(fh))
    lo, hi = boxes.centres_mm - boxes.half_mm, boxes.centres_mm + boxes.half_mm
    n_all = len(C.primaries(ref_path)[2])
    n = n_all if max_events is None else min(max_events, n_all)

    t0 = time.perf_counter()
    b_events, ke = option_b_events(ref_path, n, seed, b_dtype)
    t_b = time.perf_counter() - t0
    _, loader, _ = _tools()
    sides = {"geant4": [], "option_B": []}
    with loader.ParticleStepExtractor(str(ref_path)) as ex:
        for i in range(n):
            sides["geant4"].append(S.from_step_record(ex.extract_step_arrays(i)))
            sides["option_B"].append(S.from_option_b(b_events[i]))
    del b_events

    det = lumen.load(str(detector))
    params = det.params()
    from hepsimkernels.device.shapes import bucket

    n_pad = bucket(max(len(e[0]) for evs in sides.values() for e in evs), lo=1024)  # one shape for both sides
    if source == "jaxtpc":
        sim = S.light_simulator(config_yaml, n_pad)
        photon_fn = S.jaxtpc_photon_fn(sim, n_pad)
        y0 = S.nominal_yield(params)
    elif source != "yield":
        raise ValueError(f"source: 'yield' or 'jaxtpc', got {source!r}")
    rows = {k: [] for k in sides}
    tiles = {k: np.zeros(0) for k in sides}
    timing = {}
    overflow = {k: 0.0 for k in sides}
    with ch.jaxtpc_precision():
        for side, evs in sides.items():
            t_side, t_first = time.perf_counter(), None
            for i, (pos, d, dx, t, de) in enumerate(evs):
                m = np.asarray(S.inside(pos, lo, hi))
                nq, nl = float("nan"), float("nan")
                if source == "jaxtpc":
                    L, Q, ov = photon_fn(*S.pad_deposits(n_pad, pos, d, dx, t, de), sim.default_sim_params)
                    L = np.asarray(L)[: len(de)]
                    nq, nl = float(np.asarray(Q).sum()), float(L.sum())
                    overflow[side] += float(ov)
                    seg = S.segments(pos, d, dx, t, L / y0, n_pad=n_pad)
                else:
                    seg = S.segments(pos, d, dx, t, de, mask=m, n_pad=n_pad)
                light = lumen.simulate(det, S.source(params, seg), params, samples=samples, seed=seed + i,
                                       speed="exact")
                a = np.asarray(light.arrivals, np.float64)
                if t_first is None:
                    t_first = time.perf_counter() - t_side
                s = S.summary(light)
                rows[side].append((float(ke[i]), float(de.sum()), float(de[m].sum()), s["arrivals"], s["error"],
                                   s["lit"], s["mean_time_ns"], nl, nq))
                tiles[side] = a if not tiles[side].size else tiles[side] + a
            timing[side] = {"first_event_s": t_first,
                            "per_event_s": (time.perf_counter() - t_side - t_first) / max(n - 1, 1)}

    report = {"events": n, "detector": str(detector), "config": str(config_yaml), "samples": samples,
              "speed": "exact", "source": source, "n_pad": n_pad, "option_B_dtype": b_dtype,
              "option_B_seconds": t_b, "timing": timing, "sides": {}}
    if source == "jaxtpc":
        report["lumen_nominal_yield_per_mev"] = y0
        report["jaxtpc_overflow_mev"] = overflow
    cols = ("ke", "de_all", "de_active", "arrivals", "error", "lit", "mean_time_ns", "jaxtpc_photons",
            "jaxtpc_charge")
    for side, r in rows.items():
        a = np.array(r)
        ke_, _, e, L, err, _, tm, nl, nq = a.T
        ok = e > 1.0
        report["sides"][side] = {
            "active_over_ke": float(e.sum() / ke_.sum()),
            "arrivals_per_mev": float(L.sum() / e.sum()),
            "arrivals_per_mev_mc_error": float(np.sqrt((err**2).sum()) / e.sum()),
            "arrivals_per_mev_per_event_q10_50_90": np.quantile(L[ok] / e[ok], [0.1, 0.5, 0.9]).round(2).tolist(),
            "mean_time_ns_median": float(np.nanmedian(tm)),
            "lit_median": float(np.median(a[:, 5])),
            **({"jaxtpc_photons_per_mev": float(nl.sum() / e.sum()), "jaxtpc_charge_e_per_mev": float(nq.sum() / e.sum()),
                "arrivals_per_photon": float(L.sum() / nl.sum())} if source == "jaxtpc" else {}),
            "columns": cols,
            "per_event": a.round(4).tolist(),
        }
    g, b = report["sides"]["geant4"], report["sides"]["option_B"]
    report["ratio_B_over_G4"] = {k: b[k] / g[k] for k in ("active_over_ke", "arrivals_per_mev",
                                                          "jaxtpc_photons_per_mev", "jaxtpc_charge_e_per_mev")
                                 if k in g}
    rg, rb = np.array(rows["geant4"]), np.array(rows["option_B"])
    both = (rg[:, 2] > 1.0) & (rb[:, 2] > 1.0)
    ratio = (rb[both, 3] / rb[both, 2]) / (rg[both, 3] / rg[both, 2])
    report["per_event_ratio_B_over_G4_arrivals_per_mev_q10_50_90"] = np.quantile(ratio, [0.1, 0.5, 0.9]).round(4).tolist()
    from dunefastsim.paired import paired_report  # same primaries on both sides: events are paired units

    extra = {"jaxtpc_photons": (rg[:, 7], rb[:, 7]), "jaxtpc_charge": (rg[:, 8], rb[:, 8])} if source == "jaxtpc" else {}
    report["paired_B_over_G4"] = paired_report(rg[:, 2], rb[:, 2], arrivals=(rg[:, 3], rb[:, 3]), **extra)
    tg, tb = tiles["geant4"], tiles["option_B"]
    bright = tg > 1e-3 * tg.max()
    report["tiles"] = {
        "bright": int(bright.sum()),
        "cosine": float(tg @ tb / np.sqrt((tg @ tg) * (tb @ tb))),
        "share_ratio_B_over_G4_q10_50_90": np.quantile((tb[bright] / tb.sum()) / (tg[bright] / tg.sum()),
                                                       [0.1, 0.5, 0.9]).round(4).tolist(),
        "geant4": tg.round(2).tolist(),
        "option_B": tb.round(2).tolist(),
    }
    return report


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m dunefastsim.light.compare")
    p.add_argument("ref")
    p.add_argument("--detector", required=True, help="lumen-tpc dune_ndlar converted with lumen.convert")
    p.add_argument("--config", required=True, help="JAXTPC detector YAML: its volumes are the active boxes")
    p.add_argument("--out", required=True)
    p.add_argument("--max-events", type=int, default=None)
    p.add_argument("--samples", type=int, default=1 << 16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--b-dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--source", default="yield", choices=["yield", "jaxtpc"],
                   help="lumen's yield x energy, or JAXTPC's photons per deposit (recombination)")
    a = p.parse_args(argv)
    rep = run(a.ref, a.detector, a.config, a.max_events, a.samples, a.seed, a.b_dtype, a.source)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    short = {s: {k: v for k, v in d.items() if k not in ("per_event", "columns")} for s, d in rep["sides"].items()}
    tiles = {k: v for k, v in rep["tiles"].items() if k not in ("geant4", "option_B")}
    print(json.dumps({k: rep[k] for k in ("events", "samples", "source", "option_B_seconds", "timing", "ratio_B_over_G4",
                                          "per_event_ratio_B_over_G4_arrivals_per_mev_q10_50_90")}
                     | {"sides": short, "tiles": tiles}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
