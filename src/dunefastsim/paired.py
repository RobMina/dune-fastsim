"""Paired option B / Geant4 statistics over shared primaries (hepsimbench.paired).

Both arms shower the same primary electrons, so events are paired units and every error is a paired one, from the
spread of the per-event differences: a total (light, charge, energy) is compared with
``hepsimbench.paired.paired_ratio`` (ratio of sums, delta-method error), and a ratio of two totals per arm (light or
charge per MeV) with the delete-one-event jackknife (``hepsimbench.paired.jackknife``).
"""

from __future__ import annotations

import numpy as np


def _ratio(ref, cand) -> dict:
    from hepsimbench.paired import paired_ratio

    q = paired_ratio(np.asarray(ref, float), np.asarray(cand, float))
    return {"ratio": q["ratio"], "ratio_se": q["ratio_se"], "ref": float(q["ref"]), "cand": float(q["cand"])}


def per_unit(num_ref, den_ref, num_cand, den_cand) -> dict:
    """(sum num_cand / sum den_cand) / (sum num_ref / sum den_ref) over paired events, jackknife error."""
    from hepsimbench.paired import jackknife

    a, b, c, d = (np.asarray(x, float) for x in (num_ref, den_ref, num_cand, den_cand))
    n = len(a)

    def stat(mask):
        return (c[mask].sum() / d[mask].sum()) / (a[mask].sum() / b[mask].sum())

    keep = np.ones(n, bool)
    return {"ratio": float(stat(keep)), "ratio_se": jackknife(stat, np.arange(n)) if n > 1 else None}


def paired_report(energy_ref, energy_cand, **totals) -> dict:
    """Paired comparison of option B (cand) with Geant4 (ref) over the same events.

    energy_*: energy in the volumes per event (MeV). totals: name=(ref, cand) per-event totals (light, charge, ...).
    Returns, per name, the ratio of sums and the ratio per MeV, and the energy ratio, each with its paired error."""
    out = {"events": int(len(energy_ref)), "energy": _ratio(energy_ref, energy_cand)}
    for name, (ref, cand) in totals.items():
        out[name] = _ratio(ref, cand) | {"per_mev": per_unit(ref, energy_ref, cand, energy_cand)}
    return out
