"""Materials of one ND-LAr module as Geant4 builds them from DUNE's hall GDML, for option B's per-material tables.

The GDML (``nd_hall_with_lar_tms_sand_stt1_v2026.03.06.gdml``, the one the Geant4 references and JAXTPC volumes come
from) gives densities and compositions but no mean excitation energies, so Geant4 computes them (G4IonisParamMat:
the log-average of the elements' I weighted by electron density, as no chemical formula is given) along with the
Sternheimer density-effect parameters (Sternheimer & Peierls 1971, except for a one-element material within a factor
e of its element's nominal density, which takes the element's entry of G4DensityEffectData: here only Silicon). The
constants below were printed by Geant4 11.4.0 (G4GDMLParser, then G4Material and G4IonisParamMat getters) for that
GDML, mass fractions included, so they are Geant4's numbers and not a re-derivation. ``tests/test_ndmaterials.py``
re-derives I and the Sternheimer parameters from the elements and checks them against these.

Two GDML elements are single isotopes, not natural elements: boron is boron-11 (A = 11) and zinc is zinc-64
(A = 63.93). They are registered with hepsimkernels under the GDML element names (as hepsimkernels.gdml.gdml_materials
names them), so atom densities use the GDML's A. Elements within 1 % of the natural A use hepsimkernels' symbols.

``CUTS_KEV`` are Geant4's e- and e+ production thresholds for a 0.5 mm range cut (the reference's setting) per material
(G4RToEConvForElectron / Positron, Geant4 11.4.0). Gamma thresholds are not tabulated: a gamma column derived with them
disagreed with the reference's own print for LAr (4.41638 keV, emphysics.KCUT_REFERENCE) and was removed. For the
GDML's LAr they are 220.884 / 215.250 keV, the thresholds the reference prints (220.878 / 215.258 keV); G4_lAr
(1.396 g/cm3) gives 220.485 / 214.863 keV.

Module contents (volumes and thicknesses per GDML level) are in ``MODULE``: what each 1 m x 1 m column holds between
its walls, from the bucket down to the active volume, for the navigator wiring (B4).
"""

from __future__ import annotations

# GDML elements that are not the natural element: name -> (Z, A g/mol)
GDML_ELEMENTS = {"boron": (5, 11.0), "zinc": (30, 63.93)}

_G10_FRACTIONS = {"C": 0.1577422281, "H": 0.01323736078, "O": 0.3875564111, "Si": 0.2177942, "boron": 0.0131804,
                  "Al": 0.0164358, "Na": 0.0356506, "K": 0.0651874, "zinc": 0.0700308, "Ti": 0.0231848}
_PVT_FRACTIONS = {"C": 0.9147106758, "H": 0.08528932417}

# GDML name -> (density g/cm3, I eV, mass fractions, Sternheimer (C, X0, X1, a, m, delta0)), Geant4 11.4.0
G4_CONSTANTS = {
    "LAr": (1.4, 188.0, {"Ar": 1.0}, (5.2117612, 0.2, 3.0, 0.19545951, 3.0, 0.0)),
    "G10": (1.85, 119.47317, _G10_FRACTIONS, (3.9213786, 0.2, 3.0, 0.1366775, 3.0, 0.0)),
    "FR4": (1.85, 119.47317, _G10_FRACTIONS, (3.9213786, 0.2, 3.0, 0.1366775, 3.0, 0.0)),
    "PVT": (1.023, 64.684474, _PVT_FRACTIONS, (3.2077325, 0.2, 2.0, 0.39209507, 3.0, 0.0)),
    "EJ280WLS": (1.023, 64.684474, _PVT_FRACTIONS, (3.2077325, 0.2, 2.0, 0.39209507, 3.0, 0.0)),
    "PSA": (1.18, 70.961419, {"C": 0.5580644794, "H": 0.07024720909, "O": 0.3716883115},
            (3.2636326, 0.2, 2.0, 0.40168014, 3.0, 0.0)),
    "Silicon": (2.33, 173.0, {"Si": 1.0}, (4.4351, 0.2014, 2.8715, 0.14921, 3.2546, 0.14)),
    "SSteel304": (7.9, 280.33212, {"C": 0.0008, "Mn": 0.02, "P": 0.00045, "S": 0.0003, "Si": 0.0075, "Cr": 0.18,
                                   "Ni": 0.08, "N": 0.001, "Fe": 0.70995},
                  (4.2470428, 0.2, 3.0, 0.15151279, 3.0, 0.0)),
}

# Geant4 production thresholds for a 0.5 mm range cut [keV]: (e-, e+, gamma)
CUTS_KEV = {
    "LAr": (220.8835, 215.24989),
    "G10": (297.42692, 289.31764),
    "FR4": (297.42692, 289.31764),
    "PVT": (226.01613, 221.11802),
    "EJ280WLS": (226.01613, 221.11802),
    "PSA": (242.80882, 237.25136),
    "Silicon": (336.10203, 325.89807),
    "SSteel304": (733.3318, 699.679),
}

PREFIX = "DUNE_ND:"  # hepsimkernels registry names (the kernels cache per name; Mu2e registers its own "G10")

# One module column (GDML volNDBucket, 100 x 314.524 x 100 cm, 35 of them in volArgonCubeDetector75 at x = -300..300
# cm and z = -201.2441..198.7559 cm in 100 cm steps, y = -13.95 cm), outermost first. Full lengths (x, y, z) in cm,
# centres in the mother's frame: (material, size, centres); no centres where the comment says where the copies are.
# Two half-detectors (anode at each x end, cathode between them at x = 0; the second one is rotated).
MODULE = {
    "volArgonColumn": ("LAr", (100.0, 314.524, 100.0), [(0.0, 0.0, 0.0)]),
    "Backplate_lv": ("G10", (0.5, 314.524, 99.0), [(-48.611, 0.0, 0.0), (48.611, 0.0, 0.0)]),
    "FieldcageTop_lv": ("G10", (95.212, 11.8846, 0.635), [(0.0, 151.3197, -49.1825), (0.0, 151.3197, 49.1825)]),
    "FieldcageGap_lv": ("G10", (0.889, 314.524, 0.635), [(sx * 49.3055, 0.0, sz * 49.1825)
                                                         for sx in (-1, 1) for sz in (-1, 1)]),
    "volInnerDetector": ("G10", (95.212, 302.6394, 99.0), [(0.0, -5.9423, 0.0)]),
    "volHalfDetector": ("G10", (47.606, 302.6394, 99.0), [(-23.803, 0.0, 0.0), (23.803, 0.0, 0.0)]),
    "volFieldcage": ("G10", (47.606, 302.6394, 99.0), [(0.0, 0.0, 0.0)]),
    "volLAr": ("LAr", (47.2885, 301.3694, 97.73), [(-0.15875, 0.0, 0.0)]),
    "volTPC": ("LAr", (47.2558, 299.599, 95.6636), [(0.01635, 0.0, 0.0)]),
    "volOpticalDet": ("LAr", (47.2558, 299.599, 1.032), [(0.01635, 0.0, -48.3478), (0.01635, 0.0, 48.3478)]),
    "volTPCPlane": ("LAr", (0.4648, 299.599, 95.6636), [(-23.3955, 0.0, 0.0)]),
    "volTPCActive": ("LAr", (46.791, 299.599, 95.6636), [(0.2324, 0.0, 0.0)]),
    # in volTPCPlane: 20 pixel tiles (10 in y x 2 in z), each a 0.3175 cm FR4 PCB at x = +0.06855 cm and 100 silicon
    # ASICs (0.1422 x 1.6 x 1.6 cm, 18 % of the tile area) at x = -0.1613 cm
    "volTPCPCB": ("FR4", (0.3175, 29.9599, 47.8318), ()),
    "volTPCAsic": ("Silicon", (0.1422, 1.6, 1.6), ()),
    # in volOpticalDet: 10 ArCLight tiles (46.2627 x 29.9599 x 1.032 cm) and 10 FR4 bars (0.3175 cm) at x = -23.327 cm;
    # an ArCLight tile is a 1.0 cm EJ280WLS plate with 0.011 cm PSA (dichroic) films on both faces, three PVT SiPM
    # masks and three FR4 SiPM boards at its x = -22.7 .. -23.1 cm edge
    "volPCBBar": ("FR4", (0.3175, 29.9599, 1.032), ()),
    "volWLS": ("EJ280WLS", (45.7977, 29.9599, 1.0), ()),
    "volDCM": ("PSA", (45.7977, 29.9599, 0.011), ()),
    "volSiPM_Mask": ("PVT", (0.165, 7.825, 1.0), ()),
    "volSiPM_PCB": ("FR4", (0.3, 9.986633, 1.0), ()),
    # on top of the columns (volArgonCubeDetector75, centre y = 157.2566 cm): 7 gratings (volgrating, rotated; the
    # rotation is read with the navigator wiring), each with a 2.54 cm SSteel304 plate (GDML Volume478811)
    "volgrating_plate": ("SSteel304", (2.54, 502.4882, 99.0092), ()),
}


def _register_elements():
    from hepsimkernels import materials as mats

    for sym, za in GDML_ELEMENTS.items():
        have = mats.ELEMENTS.setdefault(sym, za)
        if tuple(have) != za:
            raise ValueError(f"element {sym!r} is registered with (Z, A) = {have}, the GDML's is {za}")


def get(name: str):
    """The hepsimkernels Material of GDML material ``name`` (registered as DUNE_ND:<name>; idempotent)."""
    from hepsimkernels import materials as mats

    rho, mee, fractions, stern = G4_CONSTANTS[name]
    _register_elements()
    key = PREFIX + name
    m = mats.Material(key, rho, mee, dict(fractions), sternheimer=stern)
    try:
        return mats.get(key)
    except KeyError:
        mats.register(m)
        return mats.get(key)


def cuts_mev(name: str):
    """(e-, e+) production thresholds [MeV] of a 0.5 mm range cut in GDML material ``name``."""
    return tuple(c * 1e-3 for c in CUTS_KEV[name])
