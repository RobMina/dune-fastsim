"""Toy fit of ArCLight tile counts (decision 6 (a)): recover detector parameters from per-tile photoelectrons.

The model: for a few Geant4 events (deposits held fixed), the expected photoelectrons on every tile of lumen-tpc's
``dune_ndlar`` as a function of scale factors on parameters (``light.gradcheck``'s keys: lumen's, and JAXTPC's
recombination as ``jaxtpc/recomb/<field>``), lumen at speed "exact" with JAXTPC's photons per deposit as its source,
each event at a fixed seed with lumen's random choices held at the nominal values (``reference``). The fit is
hepsimlib's: a Poisson objective (``hepsimlib.fit.poisson``) with its Jacobian from one ``jax.jvp`` per parameter
(columns), Gauss-Newton (Fisher scoring, ``hepsimlib.fit.gauss_newton``), errors from the Fisher information.

The checks are hepsimlib.testing's:

- ``expected_score_zero``: on Asimov data (the model's own expectation at the truth) the score at the truth is zero;
- ``closure``: Poisson toys of an expectation simulated at the truth with *other* seeds (so the model's Monte Carlo
  noise is not in the data), fitted; pulls (estimate - truth) / error over the toys should have mean 0 and width 1
  within their errors, and a bias there is the cost of the model's finite photon count.

Tiles whose nominal expectation is below ``min_pe`` in an event are left out of that event (a tile the model's
photons miss but a toy hits would make the likelihood infinite).

CLI: python -m dunefastsim.light.toyfit steps.h5 --detector dune_ndlar.lumen --config ndlar.yaml --out fit.json
     [--events 0,1,2,3] [--keys K1,K2] [--truth 0.97,1.05] [--toys 20] [--samples 65536]
"""

from __future__ import annotations

import json
import time

import numpy as np

KEYS = ("materials/LAr/SCINTILLATIONYIELD", "materials/LAr/ABSLENGTH")


def build_model(ref_path, detector, config_yaml, events, keys=KEYS, samples=1 << 16, log=print):
    """(mu(theta, seed0) -> per-tile expected pe of all events, concatenated; jac(theta, seed0) -> (n, k))."""
    import jax
    import jax.numpy as jnp

    from dunefastsim import charge as ch
    from dunefastsim import light as _light  # noqa: F401 -- applies light.compat before lumen
    from dunefastsim.light import steps as S
    from hepsimkernels.device.shapes import bucket

    import lumen

    det = lumen.load(str(detector))
    p0 = det.params()
    y0 = S.nominal_yield(p0)
    _, loader, _ = ch._tools()
    with loader.ParticleStepExtractor(str(ref_path)) as ex:
        evs = [S.from_step_record(ex.extract_step_arrays(int(i))) for i in events]
    n_pad = bucket(max(len(e[4]) for e in evs), lo=1024)
    sim = S.light_simulator(config_yaml, n_pad)
    photon_fn = S.jaxtpc_photon_fn(sim, n_pad)
    pads = [S.pad_deposits(n_pad, *e) for e in evs]
    log(f"{len(evs)} events, {sum(len(e[4]) for e in evs)} steps, pad {n_pad}; keys {list(keys)}")

    def one(theta, i, seed):
        sc = dict(zip(keys, theta, strict=True))
        p = p0
        for k, f in sc.items():
            if not k.startswith("jaxtpc/"):
                p = p.scale(k, f)
        sp = sim.default_sim_params
        rp = sp.recomb_params
        rp = rp._replace(**{k.split("/")[-1]: getattr(rp, k.split("/")[-1]) * f for k, f in sc.items()
                            if k.startswith("jaxtpc/recomb/")})
        pos, d, dx, t, de = evs[i]
        light_q = photon_fn(*pads[i], sp._replace(recomb_params=rp))[0][: len(de)]
        seg = S.segments(pos, d, dx, t, light_q / y0, n_pad=n_pad)
        lt = lumen.simulate(det, S.source(p, seg), p, samples=samples, seed=seed + i, reference=p0, speed="exact")
        return lumen.readout.pe(lt, p)

    def mu(theta, seed0):
        with ch.jaxtpc_precision():
            th = jnp.asarray(theta, jnp.float32)
            return jnp.concatenate([one(th, i, seed0) for i in range(len(evs))])

    def jac(theta, seed0):
        with ch.jaxtpc_precision():
            th = jnp.asarray(theta, jnp.float32)
            cols = []
            for k in range(len(keys)):
                e = jnp.zeros(len(keys), jnp.float32).at[k].set(1.0)
                cols.append(jnp.concatenate([jax.jvp(lambda x, i=i: one(x, i, seed0), (th,), (e,))[1]
                                             for i in range(len(evs))]))
            return jnp.stack(cols, axis=1)

    return mu, jac


def fit_counts(expected, jacobian, data, theta0, max_iter=30):
    """Poisson fit of counts: hepsimlib.fit.poisson + gauss_newton (Fisher scoring); (estimate, errors, FitResult).
    Errors from the Fisher information at the optimum; RuntimeError when Gauss-Newton does not converge."""
    from hepsimlib.fit import covariance, errors, gauss_newton, poisson

    res = gauss_newton(poisson(expected, data, jac=jacobian), np.asarray(theta0, np.float64), max_iter=max_iter)
    if not res.converged:
        raise RuntimeError(f"not converged: {res.message}")
    return res.theta, errors(covariance(res.info)), res


def run(ref_path, detector, config_yaml, events=(0, 1, 2, 3), keys=KEYS, truth=(0.97, 1.05), toys=20,
        samples=1 << 16, model_seed=0, truth_seed=1000, min_pe=1.0, log=print):
    from hepsimlib.fit import poisson
    from hepsimlib.testing.closure import closure, expected_score_zero

    keys, truth = tuple(keys), np.asarray(truth, np.float64)
    mu, jac = build_model(ref_path, detector, config_yaml, events, keys, samples, log)
    nominal = np.ones(len(keys))
    t0 = time.perf_counter()
    mu0 = np.asarray(mu(nominal, model_seed), np.float64)
    keep = mu0 >= min_pe
    log(f"model at nominal: {mu0.sum():.1f} pe on {keep.sum()} kept tile-events of {mu0.size} "
        f"({time.perf_counter() - t0:.1f} s)")

    def expected(theta):
        return np.asarray(mu(theta, model_seed), np.float64)[keep]

    def jacobian(theta):
        return np.asarray(jac(theta, model_seed), np.float64)[keep]

    def fit(data):
        return fit_counts(expected, jacobian, data, nominal)[:2]

    # Asimov: the model's own expectation at the truth; its score at the truth must vanish
    t0 = time.perf_counter()
    asimov = expected(truth)
    obj = poisson(expected, asimov, jac=jacobian)
    terms = obj.terms(truth)
    # the gradient at the truth is already in terms (one Jacobian, not two)
    score = expected_score_zero(obj.value, truth, grad=lambda th: terms.grad, info=terms.info, tol=1e-6)
    est, err = fit(asimov)
    log(f"Asimov: score {'ok' if score.ok else 'FAILED'} {score.grad}, decrement {score.decrement:.3g}, "
        f"fit {est} +- {err} "
        f"({time.perf_counter() - t0:.1f} s)")

    # toys: Poisson draws of an expectation simulated at the truth with other seeds
    mu_truth = np.asarray(mu(truth, truth_seed), np.float64)[keep]

    def simulate(th, rng):
        return rng.poisson(np.maximum(mu_truth, 0.0)).astype(np.float64)

    t0 = time.perf_counter()
    cl = closure(simulate, fit, truth, range(toys), names=keys)
    pulls = (cl.estimates - cl.truth) / cl.errors
    log(f"closure: {len(cl.seeds)} toys in {time.perf_counter() - t0:.1f} s; pull mean {pulls.mean(0)}, "
        f"width {pulls.std(0, ddof=1)}")
    n = len(cl.seeds)
    return {"events": list(map(int, events)), "keys": list(keys), "truth": truth.tolist(), "samples": samples,
            "speed": "exact", "source": "JAXTPC photons per deposit", "min_pe": min_pe,
            "tile_events_kept": int(keep.sum()), "model_pe_at_nominal": float(mu0.sum()),
            "asimov": {"score_ok": bool(score.ok), "score": np.asarray(score.grad).tolist(),
                       "decrement": float(score.decrement),
                       "estimate": np.asarray(est).tolist(), "error": np.asarray(err).tolist()},
            "closure": {"toys": n, "failures": cl.failures, "estimate_mean": cl.estimates.mean(0).tolist(),
                        "error_median": np.median(cl.errors, 0).tolist(), "pull_mean": pulls.mean(0).tolist(),
                        "pull_mean_se": (pulls.std(0, ddof=1) / np.sqrt(n)).tolist(),
                        "pull_width": pulls.std(0, ddof=1).tolist(),
                        "pull_width_se": (pulls.std(0, ddof=1) / np.sqrt(2 * (n - 1))).tolist(),
                        "estimates": cl.estimates.tolist(), "errors": cl.errors.tolist()}}


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m dunefastsim.light.toyfit")
    p.add_argument("ref")
    p.add_argument("--detector", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--events", default="0,1,2,3")
    p.add_argument("--keys", default=",".join(KEYS))
    p.add_argument("--truth", default="0.97,1.05")
    p.add_argument("--toys", type=int, default=20)
    p.add_argument("--samples", type=int, default=1 << 16)
    p.add_argument("--min-pe", type=float, default=1.0)
    a = p.parse_args(argv)
    t0 = time.time()
    rep = run(a.ref, a.detector, a.config, [int(x) for x in a.events.split(",")], a.keys.split(","),
              [float(x) for x in a.truth.split(",")], a.toys, a.samples, min_pe=a.min_pe,
              log=lambda *x: print(f"[{time.time() - t0:7.1f} s]", *x, flush=True))
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "closure"} | {"closure": {
        k: v for k, v in rep["closure"].items() if k not in ("estimates", "errors")}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
