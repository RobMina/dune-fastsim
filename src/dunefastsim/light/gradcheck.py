"""Check lumen's derivatives on ND-LAr (decision 6 (a): gradients w.r.t. detector and response parameters).

For one event of a step-record file (deposits inside a JAXTPC config's active boxes, :mod:`dunefastsim.light.steps`),
the total expected photoelectrons on lumen-tpc's ``dune_ndlar`` ArCLight tiles is a function of each parameter's
scale factor s. For every key and seed the check takes d(total)/ds with ``jax.jvp`` and compares it with central
finite differences at several steps h, drawn at the same seed with ``reference`` = the base values, so that every
random choice is held and the light is a smooth function of s (lumen's own check, tutorial section 4). Then one
``jax.grad`` over all the scale factors at once, compared with the forward derivatives at the same point.

The base point scales each key to 1, or below 1 where a step up would leave the key's range (ArCLight's
``efficiency`` is 1 nominally). ``materials/LAr/RINDEX`` has no derivative in lumen 0.2 (by value only): it is not
checked, and ``jax.grad`` over a whole ``Params`` refuses because of it, so the gradient is taken over scale factors.

``--source jaxtpc`` gives lumen JAXTPC's photons per deposit (``light.steps.jaxtpc_photon_fn``) and adds JAXTPC's
recombination parameters and drift field as keys (``jaxtpc/recomb/<field>``: the EMB model's ``alpha``, ``beta_90``
and ``field_strength_Vcm`` for ND-LAr): their derivatives run through JAXTPC's recombination into lumen's step
energies, the coupled Q/L gradient decision 6 (a) asks for.

Seed 0 of every lumen key is also checked with hepsimlib.testing.gradcheck.check_gradient (its float32 tolerance and
rounding floor, at h = 1/128, random choices held): ``hepsimlib_check`` in the report, ``error`` <= 1 passes. For the
JAXTPC keys the check runs on the deterministic JAXTPC photon total (``jaxtpc_photons.hepsimlib_check``).

CLI: python -m dunefastsim.light.gradcheck steps.h5 --detector dune_ndlar.lumen --config ndlar.yaml --out grad.json
     [--event 0] [--samples 65536] [--seeds 4] [--keys K1,K2,...] [--source yield|jaxtpc]
"""

from __future__ import annotations

import json
import time

import numpy as np

KEYS = ("materials/LAr/SCINTILLATIONYIELD", "materials/LAr/RAYLEIGH", "materials/LAr/ABSLENGTH",
        "sensors/arclight/efficiency", "sensors/arclight/qe")
STEPS = (1 / 16, 1 / 64, 1 / 128)
JAXTPC_KEYS = ("jaxtpc/recomb/alpha", "jaxtpc/recomb/beta_90", "jaxtpc/recomb/field_strength_Vcm")


def values(x):
    """A parameter's values as an array: a Table's ``value`` (its energies are not scaled), else the value."""
    return np.asarray(getattr(x, "value", x), np.float64)


def base_scale(params, key, hmax: float) -> float:
    """1, or the scale below 1 at which 1 + hmax of it stays in the key's range (a value at its upper edge)."""
    if key.startswith("jaxtpc/"):
        return 1.0
    hi = params.info(key).range[1]
    vmax = float(values(params[key]).max())
    return 1.0 if vmax * (1 + hmax) <= hi else 0.9 * hi / vmax / (1 + hmax)


def _hepsimlib_check(fn, x0, slope) -> dict:
    """hepsimlib.testing.gradcheck.check_gradient of a scalar fn(x[0]) at x0 against the forward-mode slope: its
    float32 tolerance and rounding floor at h = 1/128; ``error`` <= 1 passes."""
    from hepsimlib.testing.gradcheck import check_gradient

    rep = check_gradient(fn, np.array([float(x0)]), grad=np.array([float(slope)]), dtype=np.float32, rel_step=1 / 128)
    return {"error": float(rep.error[0]), "passes": bool(rep.error[0] <= 1.0), "fd": float(rep.fd[0]),
            "step": float(rep.step[0])}


def run(ref_path, detector, config_yaml, event=0, samples=1 << 16, seeds=4, keys=KEYS, steps=STEPS, log=print,
        source="yield"):
    import jax
    import jax.numpy as jnp
    import yaml

    from dunefastsim import light as _light  # noqa: F401 -- applies light.compat before lumen
    from dunefastsim import charge as ch
    from dunefastsim.charge import _tools
    from dunefastsim.geometry.ndlar import boxes_from_jaxtpc
    from dunefastsim.light import steps as S

    import lumen

    det = lumen.load(str(detector))
    p0 = det.params()
    methods = {k: str(p0.info(k).method) for k in p0.keys()}
    if source == "jaxtpc":
        sim = S.light_simulator(config_yaml, 4096)
        rp0 = sim.default_sim_params.recomb_params
        for k in JAXTPC_KEYS:
            if hasattr(rp0, k.split("/")[-1]):
                methods[k] = "jax (JAXTPC recombination -> lumen edep, reweight)"
    keys = [k for k in keys if k in methods]
    with open(config_yaml) as fh:
        boxes = boxes_from_jaxtpc(yaml.safe_load(fh))
    lo, hi = boxes.centres_mm - boxes.half_mm, boxes.centres_mm + boxes.half_mm
    _, loader, _ = _tools()
    with loader.ParticleStepExtractor(str(ref_path)) as ex:
        pos, d, dx, t, de = S.from_step_record(ex.extract_step_arrays(int(event)))
    m = np.asarray(S.inside(pos, lo, hi))
    from hepsimkernels.device.shapes import bucket

    n_pad = bucket(len(de), lo=1024)
    if source == "jaxtpc":
        if n_pad != 4096:
            sim = S.light_simulator(config_yaml, n_pad)
        photon_fn = S.jaxtpc_photon_fn(sim, n_pad)
        dep_pad = S.pad_deposits(n_pad, pos, d, dx, t, de)
        y0 = S.nominal_yield(p0)
        seg = None  # built from JAXTPC's photons in each call
    else:
        seg = S.segments(pos, d, dx, t, de, mask=m, n_pad=n_pad)
    log(f"event {event}: {len(de)} steps, {de[m].sum():.1f} MeV active; keys {keys}")

    c0 = {k: base_scale(p0, k, max(steps)) for k in keys}

    def scaled(sc):
        p = p0
        for k, f in sc.items():
            if not k.startswith("jaxtpc/"):
                p = p.scale(k, f)
        return p

    def sim_params(sc):
        sp = sim.default_sim_params
        rp = sp.recomb_params
        rp = rp._replace(**{k.split("/")[-1]: getattr(rp, k.split("/")[-1]) * f for k, f in sc.items()
                            if k.startswith("jaxtpc/recomb/")})
        return sp._replace(recomb_params=rp)

    def total(sc, seed, reference=None):
        p = scaled(sc)
        sg = seg
        if source == "jaxtpc":
            light_q = photon_fn(*dep_pad, sim_params(sc))[0][: len(de)]
            sg = S.segments(pos, d, dx, t, light_q / y0, n_pad=n_pad)
        light = lumen.simulate(det, S.source(p, sg), p, samples=samples, seed=seed, reference=reference,
                               speed="exact")
        return lumen.readout.pe(light, p).sum()

    base = {k: jnp.float32(v) for k, v in c0.items()}
    report = {"event": int(event), "samples": samples, "speed": "exact", "source": source,
              "active_mev": float(de[m].sum()),
              "methods": methods, "base_scale": c0, "keys": {}, "reverse": []}
    with ch.jaxtpc_precision():
        for k in keys:
            rows = []
            for seed in range(seeds):
                f = lambda s: total({**base, k: s}, seed)  # noqa: B023, E731
                t1 = time.perf_counter()
                val, slope = jax.jvp(f, (base[k],), (jnp.float32(1.0),))
                val, slope = float(val), float(slope)
                t_jvp = time.perf_counter() - t1
                ref = scaled(base)
                fds = [(float(total({**base, k: base[k] + h}, seed, ref))
                        - float(total({**base, k: base[k] - h}, seed, ref))) / (2 * h) for h in steps]
                rel = [(fd - slope) / abs(slope) for fd in fds]
                row = {"seed": seed, "value": val, "d_dscale": slope, "fd": fds, "fd_rel": rel, "jvp_s": t_jvp}
                if seed == 0 and not k.startswith("jaxtpc/"):  # hepsimlib's check (JAXTPC keys: below)
                    chain = lambda x: total({**base, k: x[0]}, seed, ref)  # noqa: B023, E731
                    row["hepsimlib_check"] = _hepsimlib_check(chain, base[k], slope)
                rows.append(row)
                log(f"{k} seed {seed}: {val:.5g} pe, d/ds {slope:.5g}; finite differences "
                    + ", ".join(f"h=1/{round(1 / h)} {r:+.1e}" for h, r in zip(steps, rel, strict=True)))
            sl = np.array([r["d_dscale"] for r in rows])
            fd = np.array([r["fd"] for r in rows])  # (seeds, steps)
            sem = lambda a: float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None  # noqa: E731
            report["keys"][k] = {"method": methods[k], "base_scale": c0[k], "seeds": rows,
                                 "d_dscale_mean": float(sl.mean()), "d_dscale_sem": sem(sl),
                                 "fd_mean": fd.mean(0).tolist(), "fd_sem": [sem(fd[:, j]) for j in range(len(steps))],
                                 "fd_rel_at_smallest_h_max": float(max(abs(r["fd_rel"][-1]) for r in rows))}
            if k.startswith("jaxtpc/"):
                # the JAXTPC side alone (deterministic): d(total photons)/ds against finite differences. Over the
                # whole chain the finite differences are noisy here: lumen's reference holds its parameters' random
                # choices but not the source's step energies, so a step's chance of being drawn moves with s; the
                # seed means of derivative and differences are compared instead.
                ph = lambda s: photon_fn(*dep_pad, sim_params({**base, k: s}))[0].sum()  # noqa: B023, E731
                pv, pd = jax.jvp(ph, (base[k],), (jnp.float32(1.0),))
                pfd = [(float(ph(base[k] + h)) - float(ph(base[k] - h))) / (2 * h) for h in steps]
                report["keys"][k]["jaxtpc_photons"] = {"value": float(pv), "d_dscale": float(pd), "fd": pfd,
                                                       "fd_rel": [(x - float(pd)) / abs(float(pd)) for x in pfd]}
                # hepsimlib's check on this deterministic function: a single seed's chain differences are noise
                # (up to +-100 % per seed in v0.0.19's first run), so it is not applied to the chain for these keys.
                report["keys"][k]["jaxtpc_photons"]["hepsimlib_check"] = _hepsimlib_check(
                    lambda x: ph(x[0]), base[k], float(pd))  # noqa: B023
                log(f"{k}: JAXTPC photons {float(pv):.6g}, d/ds {float(pd):.6g}; finite differences "
                    + ", ".join(f"h=1/{round(1 / h)} {(x - float(pd)) / abs(float(pd)):+.1e}"
                                for h, x in zip(steps, pfd, strict=True)))
            log(f"{k}: d/ds over seeds {sl.mean():.5g} +- {sem(sl) or 0:.2g}; finite differences "
                + ", ".join(f"h=1/{round(1 / h)} {fd[:, j].mean():.5g} +- {sem(fd[:, j]) or 0:.2g}"
                            for j, h in enumerate(steps)))
        for seed in range(min(seeds, 2)):
            t1 = time.perf_counter()
            g = jax.grad(total)(base, seed)
            dt = time.perf_counter() - t1
            g = {k: float(v) for k, v in g.items()}
            rel = {k: (g[k] - report["keys"][k]["seeds"][seed]["d_dscale"])
                   / abs(report["keys"][k]["seeds"][seed]["d_dscale"]) for k in keys}
            report["reverse"].append({"seed": seed, "seconds": dt, "grad": g, "rel_to_jvp": rel})
            log(f"jax.grad seed {seed}: {dt:.1f} s; relative to jvp " + ", ".join(f"{k.split('/')[-1]} {r:+.1e}"
                                                                                 for k, r in rel.items()))
    return report


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m dunefastsim.light.gradcheck")
    p.add_argument("ref")
    p.add_argument("--detector", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--event", type=int, default=0)
    p.add_argument("--samples", type=int, default=1 << 16)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--keys", default=None, help="default: lumen's five, plus JAXTPC's recombination with jaxtpc")
    p.add_argument("--source", default="yield", choices=["yield", "jaxtpc"])
    a = p.parse_args(argv)
    keys = a.keys.split(",") if a.keys else list(KEYS) + (list(JAXTPC_KEYS) if a.source == "jaxtpc" else [])
    t0 = time.time()
    rep = run(a.ref, a.detector, a.config, a.event, a.samples, a.seeds, keys,
              log=lambda *x: print(f"[{time.time() - t0:7.1f} s]", *x, flush=True), source=a.source)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: {kk: v[kk] for kk in ("method", "base_scale", "d_dscale_mean", "d_dscale_sem",
                                                "fd_rel_at_smallest_h_max")} for k, v in rep["keys"].items()}
                     | {"reverse": [{x: r[x] for x in ("seed", "seconds", "rel_to_jvp")} for r in rep["reverse"]]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
