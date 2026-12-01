"""Light readout through lumen 0.2 + lumen-tpc (OmarAlterkait, Apache-2.0). Not vendored.

Installed from git without their dependencies (lumen pins ``jax==0.6.2``; dune-fastsim runs on 0.12.0.1, see README),
on Linux (CUDA 12 for full detectors). Importing this module applies :mod:`dunefastsim.light.compat`, which lets lumen
run on JAX 0.12: import it before lumen. lumen-tpc's ``dune_ndlar`` recipe
converts ND-LAr from the TDR production GDML (2x2_sim v1.0.3) with 1400 ArCLight tiles. Its 70 active boxes sit
exactly where DUNE's v2026.03.06 hall geometry (used for charge) puts them, so the detector frame maps to lumen's
world by one offset (:mod:`dunefastsim.light.steps`, which turns deposits into lumen's ``ScintillationSteps``).
"""

from __future__ import annotations

import importlib.util

from dunefastsim.light import compat

DETECTOR = "lumen_tpc:dune_ndlar"
VALUES = "lumen_tpc:dune_ndlar_arclight"
LUMEN_TPC_PIN = "66032a0a71b4369f07661427f8d2fc4d2d81267d"
LUMEN_VERSION = "0.2.0"
LUMEN_PIN = "604f26e4896e3d68c1f75047e820d38918745ef7"  # v0.2.0, what lumen-tpc's pin requires
TALLYMAP_PIN = "f8331df353d97c1f98cc67401b2fe2025c8071f7"  # v0.8.0, lumen v0.2.0's pin

COMPAT_APPLIED = compat.apply() if importlib.util.find_spec("jax") else ()


def status() -> dict:
    """Whether lumen and lumen-tpc import, their versions and JAX devices; never raises."""
    out = {"detector": DETECTOR, "lumen": None, "lumen_tpc": None, "importable": False,
           "jax_compat": list(COMPAT_APPLIED)}
    try:
        import lumen
        import lumen_tpc

        out["lumen"] = getattr(lumen, "__version__", "?")
        out["lumen_tpc"] = getattr(lumen_tpc, "__version__", "?")
        out["importable"] = True
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out
