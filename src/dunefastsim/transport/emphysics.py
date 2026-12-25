"""Host-side (NumPy) electromagnetic physics for option B in liquid argon: cross sections and sampling tables.

Electrons and positrons come from ``hepsimkernels`` (Geant4 11.3.2-matched kernels, validated in mu2e-fastsim against
Geant4 and NIST ESTAR): Moller/Bhabha restricted loss and delta cross sections (``eioni``), restricted radiative loss
and photon cross sections (``ebrem``: Seltzer-Berger up to 1 GeV, G4eBremsstrahlungRelModel with the LPM effect above,
from v0.0.20). Written here, from published formulas:

- bremsstrahlung above 1 GeV up to v0.0.19, kept as ``build_tables(brem_high="tsai")``: Tsai's complete-screening
  cross section (Y.-S. Tsai, Rev. Mod. Phys. 46 (1974) 815, eq. 3.83) with the Coulomb correction and the
  Ter-Mikaelian dielectric factor 1 / (1 + k_p^2 / k^2); Tsai's radiation length (``radiation_length_mm``);
- photons: by default (``photon_xs="gammasec"``, v0.0.19) Geant4 option 0's total cross sections from
  ``hepsimkernels.gammasec``; the formulas below are option B's earlier photon tables (``photon_xs="legacy"``):
- Compton scattering on free electrons: Klein-Nishina;
- pair production in the nuclear and electron fields: Bethe-Heitler with the Butcher-Messel screening functions
  Phi1, Phi2, the Davies-Bethe-Maximon Coulomb correction above 50 MeV and the electron-field term xi(Z) (the form
  of Geant4's G4BetheHeitlerModel sampling, Butcher & Messel, Nucl. Phys. 20 (1960) 15);
- photoelectric absorption is not tabulated: photons below the tracking cut are absorbed where they are.

Units: MeV, mm. Sampling tables are inverse CDFs on (ln E node, CDF node) grids, linear in both directions, so a
sample is a smooth function of the energy and the uniform number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ME = 0.51099895  # MeV
RE_MM = 2.8179403262e-12  # classical electron radius, mm
LAMBDAE_MM = 3.8615926796e-10  # reduced Compton wavelength, mm
ALPHA = 1.0 / 137.035999
N_A = 6.02214076e23
MIGDAL = 4.0 * np.pi * RE_MM * LAMBDAE_MM ** 2  # mm^3: k_p^2 = MIGDAL n_e E_tot^2

# Liquid argon as the Geant4 reference has it (v0.0.20): DUNE's hall GDML material "LAr", 1.400 g/cm3, with the mean
# excitation energy and Sternheimer density-effect parameters (C, X0, X1, a, m, delta0) Geant4 11.4.0 computes for it
# (dunefastsim.transport.ndmaterials, which lar_material returns). Up to v0.0.19 option B used G4_lAr (1.396 g/cm3,
# the NIST table's C = 5.2146, a = 0.19559): 0.3 % less matter per mm than the reference.
Z_AR, A_AR = 18, 39.948
RHO_LAR = 1.4
I_LAR_EV = 188.0
STERNHEIMER_LAR = (5.2117612, 0.2, 3.0, 0.19545951, 3.0, 0.0)

# Photoelectric effect in argon as Geant4's option-0 physics computes it (G4LivermorePhotoElectricModel, Geant4 11.4.0,
# ComputeCrossSectionPerAtom), from G4EMLOW 8.8 livermore/phot_epics2014 (EPICS2014) for Z = 18: the last-shell rows
# of pe-high-18.dat and pe-low-18.dat (sigma = sum_i a_i / E^(i+1), barn and MeV, above 59.5662 keV and above
# 6.30957 keV) and pe-cs-18.dat (sigma E^3 in barn MeV^3 from the K edge to 6.6 keV; Geant4 splines it, linear here
# on its 28 nodes). Geant4 clamps the energy below at the last shell's binding energy (14.43 eV).
PE_AR_HIGH = (0.0595662, (0.00176596, 0.00233442, 0.00115495, 0.00047547, -3.32075e-05, 8.61093e-07))
PE_AR_LOW = (0.00630957, (1.19022, -0.155437, 0.0105813, -0.000100674, 6.7825e-07, -1.75352e-09))
PE_AR_EMIN = 1.443e-05
PE_AR_KEDGE = 0.0031776
PE_AR_SIGMA_E3 = np.array([
    (0.0031776, 0.00280166),
    (0.00331131, 0.00292244),
    (0.00334965, 0.00295718),
    (0.00335, 0.00295749),
    (0.00338844, 0.00297437),
    (0.00358922, 0.00306119),
    (0.0036, 0.00306578),
    (0.0036789, 0.00309253),
    (0.00380189, 0.00313332),
    (0.00384592, 0.00314775),
    (0.00389045, 0.00316221),
    (0.00416869, 0.00325059),
    (0.0042658, 0.00328061),
    (0.00436516, 0.00331073),
    (0.00446684, 0.00334116),
    (0.00467735, 0.00340282),
    (0.00484172, 0.00344782),
    (0.0049545, 0.00347814),
    (0.00506991, 0.00350852),
    (0.00512861, 0.00352103),
    (0.005188, 0.00353358),
    (0.00562341, 0.00362276),
    (0.0057544, 0.00364868),
    (0.00588844, 0.00367457),
    (0.00595662, 0.0036876),
    (0.0060256, 0.00370068),
    (0.00630957, 0.00375344),
    (0.00660693, 0.0037962)])
N_ATOM_MM3 = RHO_LAR * N_A / A_AR * 1e-3  # atoms per mm^3
N_E_MM3 = Z_AR * N_ATOM_MM3

T_SB_MAX = 1000.0  # hepsimkernels.ebrem's Seltzer-Berger limit (ebrem_rel above)


def lar_material():
    """Option B's liquid argon: the GDML's LAr as Geant4 builds it (ndmaterials "LAr", registered as DUNE_ND:LAr)."""
    from dunefastsim.transport import ndmaterials

    return ndmaterials.get("LAr")


def material(name):
    """A table material by its hepsimkernels name: a module material of dunefastsim.transport.ndmaterials
    ("DUNE_ND:<GDML name>", liquid argon "DUNE_ND:LAr"), else a material registered in hepsimkernels.materials (e.g.
    "G4_lAr", option B's liquid argon up to v0.0.19)."""
    from dunefastsim.transport import ndmaterials

    if name.startswith(ndmaterials.PREFIX):
        return ndmaterials.get(name[len(ndmaterials.PREFIX):])
    from hepsimkernels import materials as mats

    try:
        return mats.get(name)
    except KeyError:
        raise KeyError(f"material {name!r}: neither {ndmaterials.PREFIX}<GDML name> nor a hepsimkernels material") \
            from None


def atoms(mat):
    """((Z, atoms per mm^3), ...) of a hepsimkernels Material's elements, in its fraction order. For liquid argon this
    is ((18, N_ATOM_MM3),) to the last bit."""
    from hepsimkernels import materials as mats

    out = []
    for sym, w in mat.fractions.items():
        z, a = mats.ELEMENTS[sym]
        out.append((z, mat.rho * N_A / a * 1e-3 * w))
    return tuple(out)


def _sum(terms):
    """Sum of a non-empty sequence of arrays, the first one unchanged (one element: its term to the last bit)."""
    terms = list(terms)
    total = terms[0]
    for t in terms[1:]:
        total = total + t
    return total


# --------------------------------------------------------------------------------------------------------- Coulomb
def coulomb_fc(z=Z_AR):
    """Davies-Bethe-Maximon Coulomb correction f_c(Z)."""
    a2 = (ALPHA * z) ** 2
    return a2 * (1.0 / (1.0 + a2) + 0.20206 - 0.0369 * a2 + 0.0083 * a2 ** 2 - 0.002 * a2 ** 3)


# Tsai's L_rad, L'_rad for Z = 1..4 (Rev. Mod. Phys. 46 (1974) 815, table B.2; Thomas-Fermi-Dirac above Z = 4)
_LRAD_LIGHT = {1: (5.31, 6.144), 2: (4.79, 5.621), 3: (4.74, 5.805), 4: (4.71, 5.924)}


def _lrad(z):
    if z in _LRAD_LIGHT:
        return _LRAD_LIGHT[z]
    return np.log(184.15 * z ** (-1 / 3)), np.log(1194.0 * z ** (-2 / 3))


def radiation_length_g_cm2(z=Z_AR, a=A_AR):
    """Tsai's radiation length: 1/X0 = 4 alpha r_e^2 N_A/A [Z^2 (L_rad - f_c) + Z L'_rad]."""
    l_rad, l_rad_p = _lrad(z)
    re_cm = RE_MM / 10.0
    inv = 4 * ALPHA * re_cm ** 2 * N_A / a * (z * z * (l_rad - coulomb_fc(z)) + z * l_rad_p)
    return 1.0 / inv


# ---------------------------------------------------------------------------- brem above 1 GeV (Tsai, brem_high="tsai")
def tsai_dsigma_dk(k, t, z=Z_AR, n_e=N_E_MM3):
    """Complete-screening bremsstrahlung dsigma/dk per atom [mm^2/MeV] with the dielectric factor of a medium of n_e
    electrons per mm^3; k < T."""
    k = np.asarray(k, float)
    etot = t + ME
    y = k / etot
    l_rad, l_rad_p = _lrad(z)
    body = ((4 / 3 - 4 / 3 * y + y * y) * (z * z * (l_rad - coulomb_fc(z)) + z * l_rad_p)
            + (1 - y) * (z * z + z) / 9.0)
    kp2 = MIGDAL * n_e * etot ** 2
    return 4 * ALPHA * RE_MM ** 2 * body / k * (k * k / (k * k + kp2))


def _ln_integral(f, a, b, n=400):
    """Integral of f(k) dk from a to b (arrays broadcast) on a log grid (trapezoid in ln k)."""
    u = np.linspace(0.0, 1.0, n)
    k = a[..., None] * (b[..., None] / a[..., None]) ** u
    v = f(k) * k
    return np.trapezoid(v, np.log(k), axis=-1)


def tsai_xsec_per_mm(t, kmin, atoms=None):
    """Photons above kmin per mm (T array). atoms: ((Z, atoms per mm^3), ...) of the medium (default liquid argon)."""
    atoms = ((Z_AR, N_ATOM_MM3),) if atoms is None else atoms
    n_e = _sum([z * n for z, n in atoms])
    t = np.atleast_1d(np.asarray(t, float))
    kmin = np.broadcast_to(np.asarray(kmin, float), t.shape)
    tot = _sum([n * _ln_integral(lambda k, z=z: tsai_dsigma_dk(k, t[..., None], z, n_e), np.minimum(kmin, t), t)
                for z, n in atoms])
    return np.where(t > kmin, tot, 0.0)


def tsai_dedx_restricted(t, kcut, atoms=None):
    """Radiative loss to photons below kcut [MeV/mm] (T array). atoms: as tsai_xsec_per_mm."""
    atoms = ((Z_AR, N_ATOM_MM3),) if atoms is None else atoms
    n_e = _sum([z * n for z, n in atoms])
    t = np.atleast_1d(np.asarray(t, float))
    kmax = np.minimum(kcut, t)
    kmin = np.full_like(t, 1e-6)
    return _sum([n * _ln_integral(lambda k, z=z: k * tsai_dsigma_dk(k, t[..., None], z, n_e), kmin, kmax)
                 for z, n in atoms])


# ------------------------------------------------------------------------------------------------------- Compton
def photoelectric_xsec_per_atom_barn(k):
    """Photoelectric cross section of argon [barn per atom] at photon energy k [MeV] (G4LivermorePhotoElectricModel,
    EPICS2014). Above the K edge only: below it (3.18 keV) photons are absorbed where they are anyway."""
    k = np.maximum(np.asarray(k, float), PE_AR_EMIN)
    x1 = 1.0 / k

    def par(c):
        return x1 * (c[0] + x1 * (c[1] + x1 * (c[2] + x1 * (c[3] + x1 * (c[4] + x1 * c[5])))))

    tab = x1 ** 3 * np.interp(k, PE_AR_SIGMA_E3[:, 0], PE_AR_SIGMA_E3[:, 1])
    return np.where(k >= PE_AR_HIGH[0], par(PE_AR_HIGH[1]), np.where(k >= PE_AR_LOW[0], par(PE_AR_LOW[1]), tab))


def klein_nishina_xsec_per_electron(k):
    """Total Klein-Nishina cross section per free electron [mm^2]."""
    x = np.asarray(k, float) / ME
    l12 = np.log1p(2 * x)
    return 2 * np.pi * RE_MM ** 2 * ((1 + x) / x ** 2 * (2 * (1 + x) / (1 + 2 * x) - l12 / x)
                                    + l12 / (2 * x) - (1 + 3 * x) / (1 + 2 * x) ** 2)


def klein_nishina_deps(eps, k):
    """dsigma/d(eps) up to a constant, eps = k'/k in [1/(1+2 kappa), 1]."""
    x = k / ME
    cost = 1.0 - (1.0 - eps) / (x * eps)
    sin2 = np.clip(1.0 - cost * cost, 0.0, 1.0)
    return (1.0 / eps + eps) * (1.0 - eps * sin2 / (1.0 + eps * eps))


# ---------------------------------------------------------------------------------------------- pair (Bethe-Heitler)
def _phi12(delta):
    d = np.asarray(delta, float)
    big = 21.12 - 4.184 * np.log(d + 0.952)
    phi1 = np.where(d <= 1.0, 20.867 - 3.242 * d + 0.625 * d * d, big)
    phi2 = np.where(d <= 1.0, 20.209 - 1.930 * d - 0.086 * d * d, big)
    return phi1, phi2


def pair_deps_per_atom(eps, k, z=Z_AR):
    """dsigma/d(eps) per atom [mm^2] for the electron energy fraction eps (total energy eps k)."""
    eps = np.asarray(eps, float)
    k = np.asarray(k, float)
    z3 = z ** (1 / 3)
    fz = 8.0 / 3.0 * np.log(z) + np.where(k > 50.0, 8.0 * coulomb_fc(z), 0.0)
    xi = np.log(1440.0 / z3 ** 2) / (np.log(183.0 / z3) - coulomb_fc(z))
    e1 = np.clip(eps * (1.0 - eps), 1e-300, None)
    delta = 136.0 * ME / (z3 * k * e1)
    phi1, phi2 = _phi12(delta)
    val = ((eps * eps + (1 - eps) ** 2) * (phi1 - fz / 2) + (2.0 / 3.0) * e1 * (phi2 - fz / 2))
    return ALPHA * RE_MM ** 2 * z * (z + xi) * np.clip(val, 0.0, None)


def pair_xsec_per_mm(k, n=801):
    k = np.atleast_1d(np.asarray(k, float))
    out = np.zeros_like(k)
    for i, kk in enumerate(k):
        if kk <= 2 * ME * 1.0001:
            continue
        e0 = ME / kk
        eps = np.linspace(e0, 1 - e0, n)
        out[i] = N_ATOM_MM3 * np.trapezoid(pair_deps_per_atom(eps, kk), eps)
    return out


# Total pair cross section as Geant4's option 0 computes it below 30 GeV (G4PairProductionRelModel::
# ComputeParametrizedXSectionPerAtom, Geant4 11.4.0; the same fit as G4BetheHeitlerModel): sigma = (Z + 1)(F1 Z +
# F2 Z^2 + F3) with F_i fifth-order polynomials in ln(E / m_e) [microbarn], E clamped at 1.5 MeV and the result
# multiplied by ((E - 2 m_e) / (1.5 MeV - 2 m_e))^2 below it. Above 30 GeV Geant4 integrates its Coulomb-corrected
# Bethe-Heitler cross section (with LPM above 100 GeV): option B keeps its own there, scaled to join at 30 GeV.
PAIR_G4_A = (8.7842e+2, -1.9625e+3, 1.2949e+3, -2.0028e+2, 1.2575e+1, -2.8333e-1)
PAIR_G4_B = (-1.0342e+1, 1.7692e+1, -8.2381, 1.3063, -9.0815e-2, 2.3586e-3)
PAIR_G4_C = (-4.5263e+2, 1.1161e+3, -8.6749e+2, 2.1773e+2, -2.0467e+1, 6.5372e-1)
PAIR_G4_EMAX = 30000.0  # MeV


def pair_xsec_g4_barn(k, z=Z_AR):
    """Geant4's parametrised pair cross section per atom [barn] at photon energy k [MeV]."""
    k = np.asarray(k, float)
    x = np.log(np.maximum(k, 1.5) / ME)

    def poly(c):
        return sum(ci * x ** i for i, ci in enumerate(c))

    xs = (z + 1.0) * (poly(PAIR_G4_A) * z + poly(PAIR_G4_B) * z * z + poly(PAIR_G4_C)) * 1e-6
    xs = np.where(k < 1.5, xs * ((k - 2 * ME) / (1.5 - 2 * ME)) ** 2, xs)
    return np.where(k > 2 * ME, np.maximum(xs, 0.0), 0.0)


def pair_xsec_table_per_mm(k):
    """Option B's pair cross section [1/mm] (v0.0.9): Geant4's parametrisation below 30 GeV, option B's screened
    Bethe-Heitler integral (pair_xsec_per_mm) above, scaled to join (up to v0.0.8 the integral everywhere, 2-3 %
    above Geant4 from 10 to 100 MeV)."""
    k = np.atleast_1d(np.asarray(k, float))
    g4 = N_ATOM_MM3 * 1e-22 * pair_xsec_g4_barn(k)
    hi = k >= PAIR_G4_EMAX
    if not hi.any():
        return g4
    join = N_ATOM_MM3 * 1e-22 * pair_xsec_g4_barn(PAIR_G4_EMAX) / pair_xsec_per_mm(PAIR_G4_EMAX)[0]
    out = g4.copy()
    out[hi] = join * pair_xsec_per_mm(k[hi])
    return out


# ------------------------------------------------------------------------------------------------------- tables
@dataclass
class HostTables:
    """Everything the cascade needs, float64 NumPy. e+- quantities have a leading axis (0: e-, 1: e+)."""

    lnt0: float
    dlnt: float
    t_nodes: np.ndarray  # (NT,)
    dedx: np.ndarray  # (2, NT) restricted ionisation + radiative loss [MeV/mm]
    rng: np.ndarray  # (2, NT) restricted CSDA range [mm]
    sig_brem: np.ndarray  # (2, NT) photons above kcut [1/mm]
    sig_delta: np.ndarray  # (2, NT) deltas above tcut [1/mm]
    sig_annih: np.ndarray  # (2, NT) two-photon annihilation in flight [1/mm] (row 0, e-: zero)
    brem_q: np.ndarray  # (2, NT, NC) x = ln(k/kcut)/ln(T/kcut) at CDF nodes
    delta_q: np.ndarray  # (2, NT, NC) x = ln(w/tcut)/ln(wmax/tcut) at CDF nodes
    lam1: np.ndarray  # (2, NT) first transport mean free path [mm] (hepsimkernels.emsc_mixed, Mott-corrected)
    msc_k: np.ndarray  # (2, NT) screened-Rutherford prefactor n K Z / (beta^2 p^2) [1/mm] (emsc_mixed._parts)
    msc_s: np.ndarray  # (2, NT) screening s in u = 1 - cos theta
    msc_ue: np.ndarray  # (2, NT) largest u of scattering on atomic electrons (transfers above tcut are deltas)
    msc_env: np.ndarray  # (2, NT) upper bound of the Mott factor (1 for e+)
    mott_coef: np.ndarray  # (5, 6) G4ScreeningMottCrossSection fit for Z = 18 (e- Mott / Rutherford)
    msc_ffa: float  # nuclear form factor constant f_A = 6.937e-6 A^0.54 [MeV^-2] (hard collisions above 100 MeV)
    wentzel_lnq: np.ndarray  # (NQ,) ln <1 - cos> nodes of the Wentzel screening table
    wentzel_lna: np.ndarray  # (NQ,) ln A with <1 - cos>_Wentzel(A) = q
    lnk0: float
    dlnk: float
    k_nodes: np.ndarray  # (NK,)
    sig_compton: np.ndarray  # (NK,) [1/mm]
    sig_pair: np.ndarray  # (NK,) [1/mm]
    sig_photo: np.ndarray  # (NK,) photoelectric [1/mm]
    sig_pnuc: np.ndarray  # (NK,) photonuclear [1/mm] (photonuclear_ar, v0.0.10)
    compton_q: np.ndarray  # (NK, NC) eps = k'/k
    pair_q: np.ndarray  # (NK, NC) electron total-energy fraction
    tcut: float
    kcut: float
    x0_mm: float
    material: str = "DUNE_ND:LAr"  # hepsimkernels name of the material (emphysics.material resolves it)
    msc_z: float = 18.0  # nuclear charge of the mixed scattering's one-element stand-in (Z for one element)

    def as_dict(self):
        return dict(self.__dict__)


def _inverse_cdf(x, pdf, c_nodes):
    """Quantiles of a density sampled at increasing x (rows), at CDF values c_nodes."""
    cdf = np.concatenate([np.zeros(pdf.shape[:-1] + (1,)),
                          np.cumsum(0.5 * (pdf[..., 1:] + pdf[..., :-1]) * np.diff(x, axis=-1), axis=-1)], axis=-1)
    tot = cdf[..., -1:]
    cdf = np.where(tot > 0, cdf / np.where(tot > 0, tot, 1.0), np.linspace(0, 1, x.shape[-1]))
    cdf = np.maximum.accumulate(cdf + 1e-15 * np.arange(x.shape[-1]), axis=-1)
    cdf /= cdf[..., -1:]
    out = np.empty(pdf.shape[:-1] + (len(c_nodes),))
    for idx in np.ndindex(pdf.shape[:-1]):
        out[idx] = np.interp(c_nodes, cdf[idx], x[idx] if x.ndim > 1 else x)
    return out


def wentzel_mean(a):
    """<1 - cos theta> of the Wentzel distribution p(mu) ~ 1 / (1 - mu + 2A)^2 on [-1, 1]."""
    a = np.asarray(a, float)
    return 2.0 * a * ((1.0 + a) * np.log1p(1.0 / a) - 1.0)


def wentzel_table(nq=601, qmin=1e-10, qmax=0.999):
    """ln q -> ln A table: the screening A whose Wentzel distribution has <1 - cos> = q (bisection in ln A). Nodes
    are log-spaced in q up to 0.5 and log-spaced in 1 - q above (A grows fast as q -> 1)."""
    q = np.concatenate([np.geomspace(qmin, 0.5, nq), 1.0 - np.geomspace(0.5, 1.0 - qmax, nq // 2)[1:]])
    nq = len(q)
    lo, hi = np.full(nq, -60.0), np.full(nq, 12.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = wentzel_mean(np.exp(mid)) - q
        lo, hi = np.where(f < 0, mid, lo), np.where(f < 0, hi, mid)
    return np.log(q), 0.5 * (lo + hi)


KCUT_REFERENCE = 0.00441638  # MeV: the reference's gamma production threshold in LAr (500 um range cut, its log)


def tables_fingerprint(tables) -> str:
    """sha256 of a HostTables' content (hepsimlib.library.fingerprint.content_fingerprint): which tables made a run,
    for its report. Equal tables give equal fingerprints across processes and machines (host arrays only)."""
    from hepsimlib.library.fingerprint import content_fingerprint

    return content_fingerprint(tables)


def radiation_length_mm(mat):
    """Radiation length [mm] of a hepsimkernels Material: Tsai's per element, 1/X0 = sum_i w_i / X0_i in g/cm^2."""
    from hepsimkernels import materials as mats

    els = [(mats.ELEMENTS[sym], w) for sym, w in mat.fractions.items()]
    if len(els) == 1:
        (z, a), _ = els[0]
        return radiation_length_g_cm2(z, a) / mat.rho * 10.0
    inv = sum(w / radiation_length_g_cm2(z, a) for (z, a), w in els)
    return 1.0 / inv / mat.rho * 10.0


def _msc_stand_in(mat, z_, s_, k_, t_nodes, pos):
    """One-element stand-in for the mixed scattering of a compound (the device samples one screened-Rutherford
    element): prefactor sum_i k_i, nuclear charge Z = sum_i k_i Z_i / sum_i k_i (so nuclear and electron rates add up
    over the elements), screening ln s = sum_i w_i ln s_i with w_i = k_i (Z_i + 1) (the first transport cross section
    at small screening), the Mott fit and envelope of round(Z) and the form-factor constant of the A^0.54 average
    weighted by nuclear rates. One element: its own values. Returns (k, s, Z, env)."""
    from hepsimkernels import emsc_mixed as emsc

    if len(z_) == 1:
        return k_[0], s_[0], float(z_[0]), emsc.mott_envelope(z_, t_nodes, pos)[0]
    z = np.asarray(z_, float)[:, None]
    k = k_.sum(axis=0)
    zeff = (k_ * z).sum(axis=0) / k
    w = k_ * (z + 1.0)
    s = np.exp((w * np.log(s_)).sum(axis=0) / w.sum(axis=0))
    zm = float(np.round(np.median(zeff)))
    return k, s, float(np.median(zeff)), emsc.mott_envelope([zm], t_nodes, pos)[0]


def build_tables(tcut=0.22, kcut=0.1, t_min=0.05, t_max=1e5, nt=241, k_min=0.002, nk=281, nc=129,
                 nx=129, photon_xs="gammasec", material=None, photoelectric=None, brem_high="ebrem_rel"):
    """Tables for liquid argon (or ``material``) with delta production cut ``tcut`` and photon cut ``kcut`` (MeV).

    The Geant4 reference (DUNE ND production edep-sim settings, 500 um range cut) prints its LAr thresholds: e- 220.878
    keV, e+ 215.258 keV, gamma 4.41638 keV. tcut 0.22 MeV sets where the fluctuated restricted loss ends, so it
    matters for the dE/dx spread (0.35 MeV gave a 10-20 % wider fixed-length spread). kcut sets which bremsstrahlung
    photons fly instead of depositing along the track. It stays at 0.1 MeV: the reference's 4.42 keV
    (``KCUT_REFERENCE``, with photons tracked down to 4 keV, ``Config.k_track``) left deposited fraction, depth and
    radial containment unchanged against Geant4 (1 GeV electrons, 2026-11-22) and cost 30 % more time. Photon tables
    run from k_min (2 keV) with Klein-Nishina Compton, Bethe-Heitler pair and the Livermore photoelectric effect (no
    Rayleigh scattering), so a lower kcut / k_track is a setting away.

    photon_xs "gammasec" (default, v0.0.19): Compton and conversion rates as Geant4's option 0 computes them
    (hepsimkernels.gammasec: G4KleinNishinaCompton's Storm-Israel per-atom cross section, G4PairProductionRelModel's);
    "legacy": the free-electron Klein-Nishina total and option B's own pair table (up to v0.0.18), liquid argon only.

    material (B4, v0.0.20): a hepsimkernels Material (default option B's liquid argon, the GDML's LAr; the module
    materials are dunefastsim.transport.ndmaterials.get(<GDML name>)). Ionisation, bremsstrahlung, multiple
    scattering, annihilation, Compton and conversion rates take the material's elements; pair energy sharing samples
    the elements' Bethe-Heitler mixture; the mixed scattering of a compound is a one-element stand-in
    (_msc_stand_in). photoelectric: a function (Z, k MeV) -> barn per atom for elements other
    than argon (argon: option B's Livermore fit), e.g. from hepsimkernels.photoelectric; a material with other elements
    needs one. Photonuclear absorption is argon's only (photonuclear_ar): zero on other nuclei. With the material
    G4_lAr (1.396 g/cm3, NIST density effect) the tables are meant to be v0.0.19's; that is not tested. v0.0.20's
    liquid argon is the GDML's (1.400 g/cm3, Geant4's computed density effect), so its tables changed. A material
    outside ndmaterials is registered with hepsimkernels.materials under its name (the tables carry the name), so a name
    holds one set of constants per process: a variant needs its own name.

    brem_high "ebrem_rel" (default, v0.0.20): above 1 GeV bremsstrahlung is Geant4's second model,
    G4eBremsstrahlungRelModel with the LPM effect, as hepsimkernels.ebrem hands it over (with the process tables'
    continuity factor at 1 GeV); "tsai": option B's own complete-screening Tsai cross section there (up to v0.0.19)."""
    if brem_high not in ("ebrem_rel", "tsai"):
        raise ValueError(f"brem_high must be 'ebrem_rel' or 'tsai', not {brem_high!r}")
    from hepsimkernels import ebrem, eioni
    from hepsimkernels import emsc_mixed as emsc

    mat = lar_material() if material is None else material
    from dunefastsim.transport import ndmaterials
    from hepsimkernels import materials as mats

    els = atoms(mat)
    n_e = _sum([z * n for z, n in els])
    if photoelectric is None and any(z != Z_AR for z, _ in els):
        raise ValueError(f"material {mat.name!r} has elements other than argon: pass photoelectric=(Z, k) -> barn")
    # The tables carry the material's name, and device_tables resolves it (material), so a name stands for one set of
    # constants per process: an ndmaterials name must be ndmaterials' own material, and any other is registered with
    # hepsimkernels (once validated), where the same name with other constants is an error (a variant needs its own
    # name).
    if mat.name.startswith(ndmaterials.PREFIX):
        if ndmaterials.get(mat.name[len(ndmaterials.PREFIX):]) != mat:  # (the argument `material` shadows material())
            raise ValueError(f"material {mat.name!r}: an {ndmaterials.PREFIX} name with constants other than "
                             "ndmaterials' (give the variant its own name)")
    elif mat.name in mats.BY_NAME and mats.BY_NAME[mat.name] != mat:
        raise ValueError(f"material {mat.name!r} is registered with other constants (give the variant its own name)")
    t_nodes = np.geomspace(t_min, t_max, nt)
    lnt0, dlnt = np.log(t_min), np.log(t_max / t_min) / (nt - 1)
    # the nodes ebrem computes: all of them (above 1 GeV it hands the tracks to ebrem_rel), or, with brem_high
    # "tsai", those up to its Seltzer-Berger limit
    sb = t_nodes <= (np.inf if brem_high == "ebrem_rel" else T_SB_MAX)
    k_top = max(t_max, T_SB_MAX) if brem_high == "ebrem_rel" else T_SB_MAX
    c_nodes = np.linspace(0.0, 1.0, nc)
    x = np.linspace(0.0, 1.0, nx)

    dedx = np.zeros((2, nt))
    sig_b = np.zeros((2, nt))
    sig_d = np.zeros((2, nt))
    brem_q = np.zeros((2, nt, nc))
    delta_q = np.zeros((2, nt, nc))
    for ip, pos in enumerate((False, True)):
        ion = eioni.dedx_restricted(mat, t_nodes, tcut, positron=pos)
        rad = np.zeros(nt)
        rad[sb] = ebrem.dedx_restricted(mat, t_nodes[sb], kcut, positron=pos)
        if not sb.all():
            rad[~sb] = tsai_dedx_restricted(t_nodes[~sb], kcut, els)
        dedx[ip] = ion + rad
        sig_d[ip] = eioni.xsec_per_mm(mat, t_nodes, tcut, positron=pos)
        sig_b[ip, sb] = ebrem.xsec_per_mm(mat, t_nodes[sb], kcut, positron=pos)
        if not sb.all():
            sig_b[ip, ~sb] = tsai_xsec_per_mm(t_nodes[~sb], kcut, els)
        # brem photon energy: CDF from sigma(> k) on k = kcut (T/kcut)^x. ebrem: sigma(> k) on a global log k grid
        # (one vectorised call per k), interpolated in ln k per T node.
        tsb = t_nodes[sb & (t_nodes > kcut * 1.001)]
        kg = np.geomspace(kcut, T_SB_MAX, 241)  # up to 1 GeV as before; above, the same ln k step up to t_max
        if k_top > T_SB_MAX:
            dl = np.log(T_SB_MAX / kcut) / 240
            kg = np.append(kg, T_SB_MAX * np.exp(dl * np.arange(1, int(np.ceil(np.log(k_top / T_SB_MAX) / dl)) + 1)))
        sig_kg = np.array([ebrem.xsec_per_mm(mat, tsb, kk, positron=pos) for kk in kg])  # (NKg, NTsb)
        for i, t in enumerate(t_nodes):
            if t <= kcut * 1.001:
                brem_q[ip, i] = c_nodes
                continue
            ks = kcut * (t / kcut) ** x
            if sb[i]:
                j = int(np.searchsorted(tsb, t))
                col = sig_kg[:, j]
                ok = kg < t
                above = np.interp(np.log(ks), np.log(np.append(kg[ok], t)), np.append(col[ok], 0.0))
            else:
                above = np.array([tsai_xsec_per_mm([t], kk, els)[0] for kk in ks[:-1]] + [0.0])
            cdf = 1.0 - above / max(above[0], 1e-300)
            cdf = np.maximum.accumulate(cdf + 1e-12 * np.arange(nx))
            brem_q[ip, i] = np.interp(c_nodes, cdf / cdf[-1], x)
        # delta energy: CDF from sigma(> w) on w = tcut (wmax/tcut)^x
        wmax = eioni.max_secondary(t_nodes, positron=pos)
        for i, t in enumerate(t_nodes):
            if wmax[i] <= tcut * 1.001:
                delta_q[ip, i] = c_nodes
                continue
            ws = tcut * (wmax[i] / tcut) ** x
            above = np.array([eioni.xsec_per_mm(mat, [t], w, positron=pos)[0] for w in ws[:-1]] + [0.0])
            cdf = 1.0 - above / max(above[0], 1e-300)
            cdf = np.maximum.accumulate(cdf + 1e-12 * np.arange(nx))
            delta_q[ip, i] = np.interp(c_nodes, cdf / cdf[-1], x)

    lam1 = np.stack([1.0 / np.maximum(emsc.transport_xsec(mat, t_nodes, 2.0, tcut, positron=pos), 1e-300)
                     for pos in (False, True)])
    # mixed multiple scattering (v0.0.7): screened-Rutherford pieces of hepsimkernels.emsc_mixed per species and energy
    # (one element, or a compound's one-element stand-in), so the device can split soft and hard collisions at any u_c
    msc_k, msc_s, msc_ue, msc_env = (np.zeros((2, nt)) for _ in range(4))
    for ip, pos in enumerate((False, True)):
        z_, a_, s_, k_, ue_ = emsc._parts(mat, t_nodes, tcut, pos)
        msc_k[ip], msc_s[ip], z_ip, msc_env[ip] = _msc_stand_in(mat, z_, s_, k_, t_nodes, pos)
        if ip == 0:
            # the electrons' stand-in Z sets msc_z and the Mott coefficients for both species (one element: the same
            # Z; a compound's positron envelope keeps its own round(Z))
            msc_z = z_ip
        msc_ue[ip] = ue_
    ez, en, ea = emsc.elements(mat)
    if len(ez) == 1:
        msc_ffa = float(emsc.FORM_FACTOR * float(ea[0]) ** 0.54)
    else:
        wn = np.asarray(en) * np.asarray(ez, float) ** 2
        msc_ffa = float(emsc.FORM_FACTOR * (wn * np.asarray(ea, float) ** 0.54).sum() / wn.sum())
    # positron annihilation in flight (v0.0.8): Heitler per atomic electron (G4eeToTwoGammaModel, as option 0)
    from hepsimkernels import eannihil

    sig_a = np.zeros((2, nt))
    sig_a[1] = n_e * eannihil.xsec_per_electron(t_nodes)
    mott_coef = np.asarray(emsc.mott_coefficients()[int(round(msc_z))], float)
    w_lnq, w_lna = wentzel_table()
    # restricted CSDA range: R(T) = integral of dT / dedx from 0 (a 1/dedx extrapolation below t_min)
    rng = np.zeros((2, nt))
    for ip in range(2):
        inv = 1.0 / np.maximum(dedx[ip], 1e-12)
        rng[ip, 0] = t_nodes[0] * inv[0]
        rng[ip, 1:] = rng[ip, 0] + np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(t_nodes))

    k_nodes = np.geomspace(k_min, t_max, nk)
    lnk0, dlnk = np.log(k_min), np.log(t_max / k_min) / (nk - 1)
    if photon_xs == "gammasec":
        from hepsimkernels import gammasec

        sig_c = gammasec.compton_rate_per_mm(mat, k_nodes)
        sig_p = gammasec.conv_rate_per_mm(mat, k_nodes)
    elif photon_xs == "legacy":
        if mat is not lar_material():
            raise ValueError("photon_xs 'legacy' is liquid argon's only")
        sig_c = N_E_MM3 * klein_nishina_xsec_per_electron(k_nodes)
        sig_p = pair_xsec_table_per_mm(k_nodes)
    else:
        raise ValueError(f"photon_xs: 'gammasec' or 'legacy', got {photon_xs!r}")
    def pe_barn(z):
        return photoelectric_xsec_per_atom_barn(k_nodes) if z == Z_AR else np.asarray(photoelectric(z, k_nodes), float)

    sig_ph = _sum([n * 1e-22 * pe_barn(z) for z, n in els])  # barn = 1e-22 mm^2
    from dunefastsim.transport import photonuclear_ar

    sig_pn = _sum([n * 1e-25 * photonuclear_ar.xsec_mb(k_nodes) if z == Z_AR else np.zeros(nk)
                   for z, n in els])  # mb = 1e-25 mm^2
    compton_q = np.zeros((nk, nc))
    pair_q = np.zeros((nk, nc))
    for i, k in enumerate(k_nodes):
        emin = 1.0 / (1.0 + 2.0 * k / ME)
        eps = emin + (1.0 - emin) * np.linspace(0.0, 1.0, 1025)
        compton_q[i] = _inverse_cdf(eps, klein_nishina_deps(eps, k), c_nodes)
        if k > 2 * ME * 1.0001:
            e0 = ME / k
            ep = np.linspace(e0, 1 - e0, 1025)
            pdf = (pair_deps_per_atom(ep, k, els[0][0]) if len(els) == 1
                   else _sum([n * pair_deps_per_atom(ep, k, z) for z, n in els]))
            pair_q[i] = _inverse_cdf(ep, pdf, c_nodes)
        else:
            pair_q[i] = 0.5
    x0_mm = radiation_length_mm(mat)
    if not mat.name.startswith(ndmaterials.PREFIX):
        mats.register(mat)  # only once the tables are built, so a failed build leaves nothing registered
    return HostTables(lnt0, dlnt, t_nodes, dedx, rng, sig_b, sig_d, sig_a, brem_q, delta_q, lam1, msc_k, msc_s, msc_ue,
                      msc_env, mott_coef, msc_ffa, w_lnq, w_lna, lnk0, dlnk,
                      k_nodes, sig_c, sig_p, sig_ph, sig_pn, compton_q, pair_q, float(tcut), float(kcut), float(x0_mm),
                      mat.name, float(msc_z))
