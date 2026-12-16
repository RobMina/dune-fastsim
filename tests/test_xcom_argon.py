"""Option B's liquid-argon photon cross sections against NIST XCOM (hepsimkernels.xcom), channel by channel.

The rates are option B's own tables (emphysics.build_tables: sig_compton, sig_pair, sig_photo, interpolated log-log
from their nodes), so a wrong table fails here whatever model filled it. XCOM and option B's models rest on different
databases (XCOM's incoherent scattering functions, its pair and Scofield photoeffect cross sections), so they agree to
a few per cent, not to rounding; the tolerances say how far apart they may be. Option B has no coherent (Rayleigh)
scattering, so the total is compared without XCOM's coherent channel."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hepsimkernels")

from hepsimkernels import xcom  # noqa: E402

from dunefastsim.transport import emphysics as em  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "xcom_MDATX3.018"
BARN_MM2 = 1e-22


@pytest.fixture(scope="module")
def ar():
    d = xcom.parse_xcom(DATA)
    assert d["z"] == 18
    e = d["energy_ev"] / 1e6                                   # MeV
    coh, inc, pho, npair, epair = d["channels"]               # barns / atom
    n = em.N_ATOM_MM3                                          # atoms / mm3 of liquid argon
    return e, {"compton": inc * BARN_MM2 * n, "photo": pho * BARN_MM2 * n, "pair": (npair + epair) * BARN_MM2 * n}


@pytest.fixture(scope="module")
def tables():
    return em.build_tables()


def _ours(tb, k):
    """Option B's rates [1/mm] at photon energies k [MeV], log-log between its table nodes (zero stays zero)."""
    lnk = tb.lnk0 + tb.dlnk * np.arange(len(tb.sig_compton))

    def at(sig):
        return np.exp(np.interp(np.log(k), lnk, np.log(np.maximum(sig, 1e-300)))) * (np.interp(np.log(k), lnk, sig) > 0)

    return {"compton": at(tb.sig_compton), "pair": at(tb.sig_pair), "photo": at(tb.sig_photo)}


@pytest.mark.parametrize("channel,lo,hi,rtol", [("compton", 0.1, 1e5, 0.05), ("pair", 5.0, 1e5, 0.10),
                                                ("photo", 0.01, 1.0, 0.15)])
def test_channel_against_xcom(ar, tables, channel, lo, hi, rtol):
    e, ref = ar
    sel = (e >= lo) & (e <= hi)
    got = _ours(tables, e[sel])[channel]
    worst = np.max(np.abs(got / ref[channel][sel] - 1))
    assert worst < rtol, f"{channel}: worst relative difference {worst:.3f} in [{lo}, {hi}] MeV"


def test_total_without_coherent(ar, tables):
    e, ref = ar
    sel = (e >= 0.1) & (e <= 1e4)
    ours = _ours(tables, e[sel])
    tot = sum(ours.values())
    xc = sum(r[sel] for r in ref.values())
    assert np.max(np.abs(tot / xc - 1)) < 0.05
