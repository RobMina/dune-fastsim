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

CLI: python -m dunefastsim.light.gradcheck steps.h5 --detector dune_ndlar.lumen --config ndlar.yaml --out grad.json
     [--event 0] [--samples 65536] [--seeds 4] [--keys K1,K2,...]
"""

from __future__ import annotations

import json
import time

import numpy as np

KEYS = ("materials/LAr/SCINTILLATIONYIELD", "materials/LAr/RAYLEIGH", "materials/LAr/ABSLENGTH",
        "sensors/arclight/efficiency", "sensors/arclight/qe")
STEPS = (1 / 16, 1 / 64, 1 / 128)


def values(x):
    """A parameter's values as an array: a Table's ``value`` (its energies are not scaled), else the value."""
    return np.asarray(getattr(x, "value", x), np.float64)


def base_scale(params, key, hmax: float) -> float:
    """1, or the scale below 1 at which 1 + hmax of it stays in the key's range (a value at its upper edge)."""
    hi = params.info(key).range[1]
    vmax = float(values(params[key]).max())
    return 1.0 if vmax * (1 + hmax) <= hi else 0.9 * hi / vmax / (1 + hmax)


def run(ref_path, detector, config_yaml, event=0, samples=1 << 16, seeds=4, keys=KEYS, steps=STEPS, log=print):
    import jax
    import jax.numpy as jnp
    import yaml

    from dunefastsim import light as _light  # noqa: F401 -- applies light.compat before lumen
    from dunefastsim.charge import _tools
    from dunefastsim.geometry.ndlar import boxes_from_jaxtpc
    from dunefastsim.light import steps as S

    import lumen

    det = lumen.load(str(detector))
    p0 = det.params()
    known = set(p0.keys())
    keys = [k for k in keys if k in known]
    methods = {k: str(p0.info(k).method) for k in p0.keys()}
    with open(config_yaml) as fh:
        boxes = boxes_from_jaxtpc(yaml.safe_load(fh))
    lo, hi = boxes.centres_mm - boxes.half_mm, boxes.centres_mm + boxes.half_mm
    _, loader, _ = _tools()
    with loader.ParticleStepExtractor(str(ref_path)) as ex:
        pos, d, dx, t, de = S.from_step_record(ex.extract_step_arrays(int(event)))
    m = np.asarray(S.inside(pos, lo, hi))
    seg = S.segments(pos, d, dx, t, de, mask=m, n_pad=max(1024, 1 << int(np.ceil(np.log2(max(len(de), 1))))))
    log(f"event {event}: {len(de)} steps, {de[m].sum():.1f} MeV active; keys {keys}")

    c0 = {k: base_scale(p0, k, max(steps)) for k in keys}

    def scaled(sc):
        p = p0
        for k, f in sc.items():
            p = p.scale(k, f)
        return p

    def total(sc, seed, reference=None):
        p = scaled(sc)
        light = lumen.simulate(det, S.source(p, seg), p, samples=samples, seed=seed, reference=reference,
                               speed="exact")
        return lumen.readout.pe(light, p).sum()

    base = {k: jnp.float32(v) for k, v in c0.items()}
    report = {"event": int(event), "samples": samples, "speed": "exact", "active_mev": float(de[m].sum()),
              "methods": methods, "base_scale": c0, "keys": {}, "reverse": []}
    with jax.enable_x64(False):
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
                rows.append({"seed": seed, "value": val, "d_dscale": slope, "fd": fds, "fd_rel": rel,
                             "jvp_s": t_jvp})
                log(f"{k} seed {seed}: {val:.5g} pe, d/ds {slope:.5g}; finite differences "
                    + ", ".join(f"h=1/{round(1 / h)} {r:+.1e}" for h, r in zip(steps, rel, strict=True)))
            sl = np.array([r["d_dscale"] for r in rows])
            report["keys"][k] = {"method": methods[k], "base_scale": c0[k], "seeds": rows,
                                 "d_dscale_mean": float(sl.mean()),
                                 "d_dscale_sem": float(sl.std(ddof=1) / np.sqrt(len(sl))) if len(sl) > 1 else None,
                                 "fd_rel_at_smallest_h_max": float(max(abs(r["fd_rel"][-1]) for r in rows))}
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
    p.add_argument("--keys", default=",".join(KEYS))
    a = p.parse_args(argv)
    t0 = time.time()
    rep = run(a.ref, a.detector, a.config, a.event, a.samples, a.seeds, a.keys.split(","),
              log=lambda *x: print(f"[{time.time() - t0:7.1f} s]", *x, flush=True))
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: {kk: v[kk] for kk in ("method", "base_scale", "d_dscale_mean", "d_dscale_sem",
                                                "fd_rel_at_smallest_h_max")} for k, v in rep["keys"].items()}
                     | {"reverse": [{x: r[x] for x in ("seed", "seconds", "rel_to_jvp")} for r in rep["reverse"]]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
