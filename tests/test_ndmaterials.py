"""B4: the ND-LAr module materials (Geant4 11.4.0's constants for DUNE's GDML) and option B's tables per material.

The constants in ndmaterials were printed by Geant4; here they are re-derived from the elements the way Geant4 derives
them (mean excitation energy, Sternheimer 1971 density effect, mass fractions from the GDML's atom counts), so a typo
or a wrong rule fails. The tables are built for every module material in both dtypes, and showers run in them."""

import numpy as np
import pytest

pytest.importorskip("hepsimkernels")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from dunefastsim.transport import cascade as cs  # noqa: E402
from dunefastsim.transport import emphysics as em  # noqa: E402
from dunefastsim.transport import ndmaterials as nm  # noqa: E402

# Geant4 11.4.0's element mean excitation energies [eV] (G4NistManager::GetMeanIonisationEnergy) and the GDML's
# element A [g/mol], as Geant4 printed them for this GDML
G4_ELEMENT_I = {1: 19.2, 5: 76.0, 6: 81.0, 7: 82.0, 8: 95.0, 11: 149.0, 13: 166.0, 14: 173.0, 15: 173.0, 16: 180.0,
                18: 188.0, 19: 190.0, 22: 233.0, 24: 257.0, 25: 272.0, 26: 286.0, 28: 311.0, 30: 330.0}
GDML_A = {"H": 1.00791, "C": 12.0107, "N": 14.0671, "O": 15.999, "Na": 22.99, "Al": 26.9815, "Si": 28.0855,
          "P": 30.973, "S": 32.065, "Ar": 39.948, "K": 39.0983, "Ti": 47.867, "Cr": 51.9961, "Mn": 54.938,
          "Fe": 55.845, "Ni": 58.6934, "boron": 11.0, "zinc": 63.93}
SMALL = dict(nt=61, nk=61, nc=33, nx=33)
NAMES = ("LAr", "G10", "PVT", "PSA", "Silicon", "SSteel304")


def _z(sym):
    from hepsimkernels import materials as mats

    nm.get("G10")  # registers the GDML elements
    return mats.ELEMENTS[sym][0]


def toy_photoelectric(z, k):
    """Argon's fit scaled by (Z / 18)^4.5: a stand-in for hepsimkernels.photoelectric in tests (no G4EMLOW here)."""
    return em.photoelectric_xsec_per_atom_barn(k) * (z / 18.0) ** 4.5


@pytest.mark.parametrize("name", [n for n in nm.G4_CONSTANTS if n != "Silicon"])
def test_mean_excitation_energy_is_geant4s_rule(name):
    """No chemical formula: ln I = sum_i n_i Z_i ln I_i / sum_i n_i Z_i (G4IonisParamMat), electron-density weights."""
    rho, mee, fr, _ = nm.G4_CONSTANTS[name]
    w = {s: f * _z(s) / GDML_A[s] for s, f in fr.items()}
    ln_i = sum(w[s] * np.log(G4_ELEMENT_I[_z(s)]) for s in fr) / sum(w.values())
    assert np.isclose(np.exp(ln_i), mee, rtol=2e-7), (name, np.exp(ln_i), mee)


@pytest.mark.parametrize("name", [n for n in nm.G4_CONSTANTS if n != "Silicon"])
def test_density_effect_is_sternheimer_1971(name):
    """hepsimkernels' Sternheimer 1971 (solid branch, from the material's I and electron density) gives Geant4's
    parameters; Silicon takes G4DensityEffectData's G4_Si (one element at its nominal density), as hepsimkernels'."""
    from hepsimkernels import materials as mats

    rho, mee, fr, stern = nm.G4_CONSTANTS[name]
    nm.get(name)
    computed = mats.Material("test:" + name, rho, mee, dict(fr)).density_params()
    assert np.allclose(computed, stern, rtol=2e-5, atol=1e-7), (name, computed, stern)


def test_silicon_is_g4_si():
    from hepsimkernels import materials as mats

    assert nm.G4_CONSTANTS["Silicon"][3] == mats.SILICON.sternheimer


@pytest.mark.parametrize("name,formula", [("PVT", {"C": 9, "H": 10}), ("EJ280WLS", {"C": 9, "H": 10}),
                                          ("PSA", {"C": 4, "H": 6, "O": 2})])
def test_mass_fractions_from_atom_counts(name, formula):
    tot = sum(n * GDML_A[s] for s, n in formula.items())
    for s, n in formula.items():
        assert np.isclose(nm.G4_CONSTANTS[name][2][s], n * GDML_A[s] / tot, rtol=1e-8)


def test_g10_is_epoxy_and_glass():
    """GDML G10 = 0.206 epoxy (C6 H6 O1, by atoms) + 0.794 glass (mass fractions), as Geant4 combined them."""
    ep = {"C": 6 * GDML_A["C"], "H": 6 * GDML_A["H"], "O": 1 * GDML_A["O"]}
    tot = sum(ep.values())
    glass = {"Si": 0.2743, "boron": 0.0166, "Al": 0.0207, "Na": 0.0449, "K": 0.0821, "zinc": 0.0882, "Ti": 0.0292,
             "O": 0.444}
    want = {s: 0.206 * v / tot for s, v in ep.items()}
    for s, v in glass.items():
        want[s] = want.get(s, 0.0) + 0.794 * v
    fr = nm.G4_CONSTANTS["G10"][2]
    assert set(fr) == set(want)
    for s in fr:
        assert np.isclose(fr[s], want[s], rtol=1e-8), s


def test_cuts_lar_match_reference_print():
    """The reference prints e- 220.878 keV, e+ 215.258 keV in LAr: the GDML LAr's (1.400 g/cm3), not G4_lAr's."""
    e, p = nm.CUTS_KEV["LAr"]
    assert abs(e - 220.878) < 0.01 and abs(p - 215.258) < 0.01


def test_lar_atoms_unchanged():
    assert em.atoms(em.lar_material()) == ((18, em.N_ATOM_MM3),)


def test_option_b_lar_is_the_gdml_lar():
    """v0.0.20: option B's liquid argon is the reference's (the GDML's LAr), and emphysics' constants say so."""
    m = em.lar_material()
    assert m is nm.get("LAr") and m.name == "DUNE_ND:LAr"
    assert (m.rho, m.I_eV, m.sternheimer) == (em.RHO_LAR, em.I_LAR_EV, em.STERNHEIMER_LAR) == (1.4, 188.0, nm.G4_CONSTANTS["LAr"][3])
    assert em.material("DUNE_ND:LAr") is m
    with pytest.raises(KeyError):
        em.material("DUNE_ND_TEST:not a material")


def test_dune_nd_name_with_other_constants_is_refused():
    """A DUNE_ND: name stands for ndmaterials' own material: a variant under that name would build tables the device
    could not resolve to the same constants."""
    import dataclasses

    with pytest.raises(ValueError, match="its own name"):
        em.build_tables(material=dataclasses.replace(nm.get("LAr"), rho=1.39), **SMALL)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_material_outside_ndmaterials_reaches_the_device(dtype):
    """Tables for a material outside ndmaterials (G4_lAr, option B's liquid argon up to v0.0.19) carry its name;
    build_tables registers it with hepsimkernels, so device_tables resolves it (and its fluctuation constants are
    its own, not the GDML LAr's)."""
    from hepsimkernels import materials as mats

    g4lar = mats.Material("G4_lAr", 1.396, 188.0, {"Ar": 1.0}, sternheimer=(5.2146, 0.2, 3.0, 0.19559, 3.0, 0.0))
    h = em.build_tables(material=g4lar, **SMALL)
    assert h.material == "G4_lAr" and em.material("G4_lAr") is g4lar
    t = cs.device_tables(h, dtype)
    assert t.mc[0].dtype == dtype
    t_lar = cs.device_tables(em.build_tables(**SMALL), dtype)
    assert any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(t.mc, t_lar.mc))


@pytest.mark.parametrize("name,x0_cm,tol", [("Silicon", 9.365, 3e-3), ("SSteel304", 1.770, 5e-3),
                                            ("PVT", 42.91, 3e-3), ("LAr", 13.96, 3e-3)])
def test_radiation_length(name, x0_cm, tol):
    """PDG: Si 21.82 g/cm2, polyvinyltoluene 43.90 g/cm2 (1.023 g/cm3), LAr 19.55 g/cm2 (1.400 g/cm3); 304 steel
    13.98 g/cm2 (7.9 g/cm3) from the elements' PDG values (Fe 13.84, Cr 14.94, Ni 12.68, Mn 13.65, Si 21.82 g/cm2)
    by mass fraction."""
    assert np.isclose(em.radiation_length_mm(nm.get(name)) / 10.0, x0_cm, rtol=tol)


def test_compound_needs_photoelectric():
    with pytest.raises(ValueError, match="photoelectric"):
        em.build_tables(material=nm.get("G10"), **SMALL)


@pytest.fixture(scope="module")
def tables():
    return {n: em.build_tables(material=nm.get(n), photoelectric=toy_photoelectric, tcut=nm.cuts_mev(n)[0], **SMALL)
            for n in NAMES}


def test_tables_finite_and_ordered(tables):
    for n, h in tables.items():
        for k, v in h.as_dict().items():
            if isinstance(v, np.ndarray):
                assert np.all(np.isfinite(v)), (n, k)
        assert h.material == nm.PREFIX + n
        assert np.all(h.dedx > 0) and np.all(np.diff(h.rng, axis=-1) > 0), n
    # denser material, shorter range; more photoelectric in steel than in plastic
    r = {n: np.interp(10.0, tables[n].t_nodes, tables[n].rng[0]) for n in NAMES}
    assert r["SSteel304"] < r["Silicon"] < r["G10"] < r["LAr"] < r["PVT"], r
    assert tables["SSteel304"].sig_photo[0] > 100 * tables["PVT"].sig_photo[0]
    assert np.all(tables["G10"].sig_pnuc == 0.0) and np.any(tables["LAr"].sig_pnuc > 0)


def test_stand_in_transport_cross_section(tables):
    """The compound's one-element scattering keeps the elements' first transport cross section (all angles, nuclei
    and electrons) to 3 %: sum_i k_i [Z_i g(2 / s_i) + g(u_e / s_i)] against k [Z g(2 / s) + g(u_e / s)]."""
    from hepsimkernels import emsc_mixed as emsc

    for n in ("G10", "PSA", "SSteel304"):
        h = tables[n]
        mat = nm.get(n)
        for ip, pos in enumerate((False, True)):
            z_, a_, s_, k_, ue_ = emsc._parts(mat, h.t_nodes, h.tcut, pos)
            z = np.asarray(z_, float)[:, None]
            exact = (k_ * (z * emsc._g(2.0 / s_) + emsc._g(ue_ / s_))).sum(axis=0)
            stand = h.msc_k[ip] * (h.msc_z * emsc._g(2.0 / h.msc_s[ip]) + emsc._g(ue_ / h.msc_s[ip]))
            assert np.allclose(stand, exact, rtol=0.03), (n, pos, np.max(np.abs(stand / exact - 1)))


@pytest.mark.parametrize("dtype,tol", [(jnp.float64, 1e-8), (jnp.float32, 2e-4)])
def test_showers_conserve_energy_in_every_material(tables, dtype, tol):
    cfg = cs.Config(n_cap=4096, m_cap=1 << 16)
    depth = {}
    for n in NAMES:
        tb = cs.device_tables(tables[n], dtype)
        assert float(tb.msc_z) == pytest.approx(tables[n].msc_z, rel=1e-6)
        dep = cs.to_numpy(cs.make_shower_fn(tb, cfg)(jax.random.PRNGKey(4), 300.0, jnp.zeros(3),
                                                     jnp.array([0.0, 0, 1])))
        assert dep["lost_mev"] == 0.0 and dep["peak"] < cfg.n_cap, n
        total = dep["de"].sum(dtype=np.float64) + dep["nuclear_mev"]
        assert np.isclose(total, 300.0, rtol=tol), (n, total)
        assert np.all(dep["de"] >= 0) and np.all(np.isfinite(dep["positions_mm"])), n
        depth[n] = np.average(dep["positions_mm"][:, 2], weights=dep["de"])
    assert depth["SSteel304"] < depth["Silicon"] < depth["LAr"] < depth["PVT"], depth
