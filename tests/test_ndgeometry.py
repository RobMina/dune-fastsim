"""Option B in a geometry (v0.0.23): transport.ndgeometry on a synthetic column GDML (also written in cm with
placements by reference, as DUNE's is), tables of several materials and of one, and showers stepping across volume
boundaries, in float32 and float64. DUNE's hall GDML is not redistributed: it is not read here (README, "Option B in
the module columns")."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("hepsimkernels")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from dunefastsim.transport import cascade as cs  # noqa: E402
from dunefastsim.transport import emphysics as em  # noqa: E402
from dunefastsim.transport import ndgeometry as ng  # noqa: E402
from dunefastsim.transport import ndmaterials as nm  # noqa: E402

SMALL = dict(nt=61, nk=61, nc=33, nx=33)
ELEMENTS = {"H": (1, 1.00794), "C": (6, 12.0107), "O": (8, 15.9994), "Si": (14, 28.0855), "Ar": (18, 39.948),
            "Br": (35, 79.904)}
MATERIALS = {"G4_Galactic": (1e-25, {"H": 1.0}), "LAr": (1.4, {"Ar": 1.0}), "G10": (1.7, {"Si": 0.28, "O": 0.4,
             "C": 0.28, "H": 0.04}), "FR4": (1.85, {"Si": 0.28, "O": 0.4, "C": 0.28, "H": 0.04}),
             "Silicon": (2.33, {"Si": 1.0})}
# one column (mm, its own frame): liquid argon holding a G10 wall, an FR4 board, and a 2 x 2 grid of silicon chips
# named as DUNE's pixel ASICs on the board's -x face (an array: ndgeometry.ARRAYS)
ASIC_YZ = [(y, z) for y in (-50.0, 50.0) for z in (-50.0, 50.0)]
COLUMN = [
    ("volArgonColumn", "LAr", (500, 500, 500), (0, 0, 0), None),
    ("Wall", "G10", (5, 500, 500), (-400, 0, 0), "volArgonColumn"),
    ("Board", "FR4", (2, 200, 200), (300, 0, 0), "volArgonColumn"),
] + [("volTPCAsic", "Silicon", (1, 10, 10), (297, y, z), "volArgonColumn") for y, z in ASIC_YZ]
ORIGIN, PITCH, SHAPE = np.array([-500.0, 0.0, 0.0]), np.array([1000.0, 1000.0, 1000.0]), (2, 1, 1)
DTYPES = [jnp.float64, jnp.float32]


def _gdml(path, column=COLUMN, cm=False):
    """The world GDML of two columns: in mm with inline positions, or (cm=True) in cm with every placement by
    reference to a defined position."""
    root = ET.Element("gdml")
    define = ET.SubElement(root, "define") if cm else None
    u = 0.1 if cm else 1.0
    lunit = "cm" if cm else "mm"

    def place(pv, pos, key):
        if cm:
            ET.SubElement(define, "position", name=key, unit="cm", **{a: repr(q * u) for a, q in zip("xyz", pos)})
            ET.SubElement(pv, "positionref", ref=key)
        else:
            ET.SubElement(pv, "position", unit="mm", **dict(zip("xyz", map(str, pos))))

    mats = ET.SubElement(root, "materials")
    for name, (z, a) in ELEMENTS.items():
        e = ET.SubElement(mats, "element", name=name + "0x1", Z=str(z))
        ET.SubElement(e, "atom", unit="g/mole", value=str(a))
    for name, (rho, fr) in MATERIALS.items():
        m = ET.SubElement(mats, "material", name=name + "0x2", state="solid")
        ET.SubElement(m, "D", unit="g/cm3", value=str(rho))
        for el, w in fr.items():
            ET.SubElement(m, "fraction", n=str(w), ref=el + "0x1")
    solids, structure = ET.SubElement(root, "solids"), ET.SubElement(root, "structure")
    ET.SubElement(solids, "box", name="world", lunit=lunit, x=repr(1e5 * u), y=repr(1e5 * u), z=repr(1e5 * u))
    vols = {}
    for k, (name, mat, half, pos, mother) in enumerate(column):
        if name not in vols:  # one logical volume per name, placed once per entry
            ET.SubElement(solids, "box", name="s_" + name, lunit=lunit, x=repr(2 * half[0] * u),
                          y=repr(2 * half[1] * u), z=repr(2 * half[2] * u))
            v = ET.Element("volume", name=name + "0x3")
            ET.SubElement(v, "materialref", ref=mat + "0x2")
            ET.SubElement(v, "solidref", ref="s_" + name)
            vols[name] = v
        if mother is not None:
            p = ET.SubElement(vols[mother], "physvol")
            ET.SubElement(p, "volumeref", ref=name + "0x3")
            place(p, pos, f"pos{k}")
    for name in reversed(list(vols)):
        structure.append(vols[name])
    world = ET.SubElement(structure, "volume", name="World0x3")
    ET.SubElement(world, "materialref", ref="G4_Galactic0x2")
    ET.SubElement(world, "solidref", ref="world")
    for c in range(2):
        p = ET.SubElement(world, "physvol")
        ET.SubElement(p, "volumeref", ref="volArgonColumn0x3")
        place(p, (-500 + 1000 * c, 0, 0), f"col{c}")
    ET.SubElement(ET.SubElement(root, "setup"), "world", ref="World0x3")
    ET.ElementTree(root).write(path)
    return path


def toy_photoelectric(z, k):
    """Argon's fit scaled by (Z / 18)^4.5: a stand-in for hepsimkernels.photoelectric (no G4EMLOW here)."""
    return em.photoelectric_xsec_per_atom_barn(k) * (z / 18.0) ** 4.5


@pytest.fixture(scope="module")
def cell(tmp_path_factory):
    d = tmp_path_factory.mktemp("ndgeometry")
    return ng.cell_gdml(_gdml(d / "world.gdml"), d / "cell.gdml")


@pytest.fixture(scope="module")
def host(cell):
    return ng.from_cell(cell, ORIGIN, PITCH, SHAPE, device=False)


@pytest.fixture(scope="module")
def device(cell):
    return ng.from_cell(cell, ORIGIN, PITCH, SHAPE, device=True)


@pytest.fixture(scope="module")
def host_tables(host):
    return ng.tables(host, photoelectric=toy_photoelectric, **SMALL)


@pytest.mark.parametrize("which", ["host", "device"])
def test_cell_keeps_every_volume_and_the_chips_are_an_array(cell, host, device, which):
    """The cell has the column, the wall, the board and the four chips, each its own volume (the chips as an array);
    its materials are ndmaterials names. Each chip's centre is that chip, between them is the column's argon, as in
    the column read flat."""
    geo = host if which == "host" else device
    names = [s.split("|")[0] for s in geo.labels]
    assert {"volArgonColumn", "Wall", "Board"} <= set(names) and names.count("volTPCAsic") == 4
    assert set(geo.material_names) == {"LAr", "G10", "FR4", "Silicon"} and geo.arrays == ("volTPCAsic",)
    local = np.r_[[[297.0, y, z] for y, z in ASIC_YZ], [[297.0, 0.0, 0.0], [-400.0, 0.0, 0.0]]]
    cell_, lab = (np.asarray(a) for a in geo.lattice.locate(local + [500.0, 0.0, 0.0]))    # the second column
    assert list(cell_) == [1] * 6 and len(set(lab[:4])) == 4
    assert [names[i] for i in lab] == ["volTPCAsic"] * 4 + ["volArgonColumn", "Wall"]
    assert [geo.material_names[m] for m in np.asarray(geo.material(lab))] == ["Silicon"] * 4 + ["LAr", "G10"]
    np.testing.assert_array_equal(lab, ng._nested(cell).locate(local))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_grid_gives_the_same_path_per_volume(cell, device, dtype):
    """Lines walked through both columns with the outer nest searched through the grid (the default) and box by box
    (grid_mm=None): the same path length per cell and label (the grid only splits steps), no lane stalls."""
    plain = ng.from_cell(cell, ORIGIN, PITCH, SHAPE, device=True, grid_mm=None)
    assert type(device.lattice.nav.outer).__name__ == "GridNestedNavigator"
    rng = np.random.default_rng(5)
    n = 256
    x0 = rng.uniform([-1000.0, -500.0, -500.0], [1000.0, 500.0, 500.0], (n, 3))
    x0[: n // 4] = [[297.0, y, z] for y, z in ASIC_YZ] * (n // 16) + np.array([-500.0, 0.0, 0.0])  # on the chips
    u = rng.normal(size=(n, 3))
    u[n // 8: n // 4] = [1.0, 0.0, 0.0]  # straight through the board and the chips
    u = (u / np.linalg.norm(u, axis=1, keepdims=True)).astype(dtype)
    nl = 2 * len(device.labels) + 1
    out = {}
    for name, geo in (("grid", device), ("plain", plain)):
        step = jax.jit(lambda a, b, s, geo=geo: geo.lattice.next_boundary(a, b, s))
        x, left = x0.astype(dtype), np.full(n, 2500.0, dtype)
        acc = np.zeros((n, nl))
        for it in range(2000):
            if not np.any(left > 0):
                break
            c, lab, d = (np.asarray(a) for a in step(x, u, np.maximum(left, 0).astype(dtype)))
            d = np.where(left > 0, d, 0)
            np.add.at(acc, (np.arange(n), np.where(c >= 0, c * len(device.labels) + lab, nl - 1)), d.astype(float))
            x = (x + u * d[:, None]).astype(dtype)
            left = (left - d).astype(dtype)
        assert not np.any(left > 0), (name, it)
        out[name] = acc
    assert np.count_nonzero(out["plain"][:, :-1].sum(axis=0)) >= 6
    tol = dict(rtol=1e-9, atol=1e-6) if dtype == np.float64 else dict(rtol=1e-3, atol=0.5)
    np.testing.assert_allclose(out["grid"], out["plain"], **tol)


def test_next_boundary_stops_at_the_board_and_at_a_chip(host):
    """From the first column's centre along +x the argon ends at the board's face 298 mm away (beside the chips) or
    at a chip's face 296 mm away; the step from there enters the chip."""
    x = np.array([[-500.0, 150.0, 0.0], [-500.0, 50.0, -50.0]])
    u = np.array([[1.0, 0.0, 0.0]] * 2)
    cell_, lab, dist = host.next_boundary(x, u)
    assert all(host.labels[i].startswith("volArgonColumn|") for i in lab) and list(cell_) == [0, 0]
    np.testing.assert_allclose(dist, [298.0, 296.0], rtol=1e-12)
    _, lab, _ = host.next_boundary(x + u * dist[:, None], u)
    assert host.labels[lab[0]].startswith("Board|") and host.labels[lab[1]].startswith("volTPCAsic|")


def test_one_material_list_is_the_one_material_tables():
    """device_tables([h]) is device_tables(h): option B without a geometry runs the same program as before."""
    h = em.build_tables(**SMALL)
    a, b = cs.device_tables(h), cs.device_tables([h])
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert not cs._multi(b)


def test_tables_of_several_materials_need_the_same_grids(host_tables):
    other = em.build_tables(material=nm.get("G10"), photoelectric=toy_photoelectric, nt=41, nk=61, nc=33, nx=33)
    with pytest.raises(ValueError, match="same grids"):
        cs.device_tables([host_tables[0], other])


@pytest.mark.parametrize("dtype", DTYPES, ids=["float64", "float32"])
def test_lookups_by_material_equal_each_materials_own_tables(host_tables, dtype):
    """Every table lookup with a material per lane gives, lane by lane, what that material's own tables give."""
    multi = cs.device_tables(host_tables, dtype)
    singles = [cs.device_tables(h, dtype) for h in host_tables]
    rng = np.random.default_rng(3)
    n = 257
    mi = jnp.asarray(rng.integers(0, len(host_tables), n), jnp.int32)
    pos = jnp.asarray(rng.random(n) < 0.5)
    lnt = jnp.asarray(np.log(10 ** rng.uniform(-1, 4, n)), dtype)
    u = jnp.asarray(rng.random(n), dtype)
    r = jnp.asarray(10 ** rng.uniform(-2, 3, n), dtype)
    got = {
        "brem": cs._e_tab(multi.sig_brem, pos, lnt, multi.lnt0, multi.dlnt, mi),
        "range": cs._range_inverse(multi, pos, r, mi),
        "compton": cs._lin(multi.sig_compton, multi.lnk0, multi.dlnk, lnt, mi),
        "brem_q": cs._lin2(multi.brem_q, multi.lnt0, multi.dlnt, lnt, u, mi, pos.astype(jnp.int32)),
        "compton_q": cs._lin2(multi.compton_q, multi.lnk0, multi.dlnk, lnt, u, mi),
        "tcut": cs._pick(multi.tcut, mi),
    }
    for m, tb in enumerate(singles):
        sel = np.asarray(mi) == m
        want = {
            "brem": cs._e_tab(tb.sig_brem, pos, lnt, tb.lnt0, tb.dlnt),
            "range": cs._range_inverse(tb, pos, r),
            "compton": cs._lin(tb.sig_compton, tb.lnk0, tb.dlnk, lnt),
            "brem_q": jnp.where(pos, cs._lin2(tb.brem_q[1], tb.lnt0, tb.dlnt, lnt, u),
                                cs._lin2(tb.brem_q[0], tb.lnt0, tb.dlnt, lnt, u)),
            "compton_q": cs._lin2(tb.compton_q, tb.lnk0, tb.dlnk, lnt, u),
            "tcut": jnp.broadcast_to(tb.tcut, (n,)),
        }
        for k in got:
            rtol = 0 if k != "range" else (1e-12 if dtype == jnp.float64 else 1e-6)
            np.testing.assert_allclose(np.asarray(got[k])[sel], np.asarray(want[k])[sel], rtol=rtol, atol=0, err_msg=k)


@pytest.mark.parametrize("dtype", DTYPES, ids=["float64", "float32"])
def test_showers_in_the_geometry_conserve_energy_and_stay_in_their_volumes(device, host, host_tables, dtype):
    """Declared check C3: per primary, deposits + escaped + nuclear + lost = primary energy (1e-6 float64, 2e-4
    float32); every deposit's volume has a material and holds the deposit (also for an electron running 1 mm beside
    the chips, parallel to them, where a displaced step could cross into them); one primary aimed through the G10
    wall deposits in it; one started outside the columns escapes whole."""
    tb = cs.device_tables(host_tables, dtype)
    cfg = cs.Config(n_cap=2048, m_cap=1 << 17)
    e = np.array([200.0, 500.0, 300.0, 50.0, 30.0])
    # detector frame (cell 0 centred at x -500): primary 1 crosses cell 1's board along x; primary 4 starts in cell 0
    # at column-frame x 295, 1 mm beside the chips' -x faces (column x 296-298, detector -204 to -202), 15 mm before
    # the first row of chips (y -55 to -45), and runs along y past them
    v = np.array([[-700.0, 0.0, 0.0], [300.0, 10.0, -20.0], [-500.0, 100.0, 50.0], [0.0, 0.0, 2000.0],
                  [-205.0, -70.0, 50.0]])
    d = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    out = cs.make_showers_fn(tb, cfg, geometry=device)(jax.random.PRNGKey(0), e, v, d, cs.primary_keys(0, e, v, d))
    evs, info = cs.split_events(out, len(e))
    tol = 1e-6 if dtype == jnp.float64 else 2e-4
    for i, ev in enumerate(evs):
        total = ev["de"].astype(np.float64).sum() + ev["escaped_mev"] + ev["nuclear_mev"] + ev["lost_mev"]
        np.testing.assert_allclose(total, e[i], rtol=tol, err_msg=f"primary {i}")
        assert ev["lost_mev"] == 0.0
    cell_, lab = device.decode_vol(np.concatenate([ev["vol"] for ev in evs]))
    assert np.all(cell_ >= 0) and np.all(host.material(lab) >= 0)
    pos = np.concatenate([ev["positions_mm"] for ev in evs]).astype(np.float64)
    dx = np.concatenate([ev["dx"] for ev in evs])
    hc, hl = host.lattice.locate(pos)
    ok = dx > 0.01  # a deposit midway along a step lies inside the step's volume
    assert np.array_equal(hc[ok], cell_[ok]) and np.array_equal(hl[ok], lab[ok])
    wall = host.label_ids("Wall")
    _, lab0 = device.decode_vol(evs[0]["vol"])
    assert evs[0]["de"][np.isin(lab0, wall)].sum() > 0
    assert len(evs[3]["de"]) == 0 and evs[3]["escaped_mev"] == pytest.approx(e[3], rel=tol)
    p4 = evs[4]["positions_mm"].astype(np.float64)        # primary 4 deposits beside the first row of chips
    beside = (np.abs(p4[:, 0] + 204.0) < 6.0) & (p4[:, 1] > -56.0) & (p4[:, 1] < -44.0) & (np.abs(p4[:, 2] - 50) < 6)
    assert beside.any(), "primary 4 never ran beside the chips"


def test_cell_in_cm_with_references_is_the_mm_cell(tmp_path, host):
    """A world written as DUNE's is (lengths in cm, placements by reference) gives the mm cell's volumes."""
    cm = ng.from_cell(ng.cell_gdml(_gdml(tmp_path / "cm.gdml", cm=True), tmp_path / "cell.gdml"), ORIGIN, PITCH, SHAPE,
                      device=False)
    assert cm.labels == host.labels and cm.material_names == host.material_names
    x = np.random.default_rng(4).uniform([-1000, -500, -500], [1000, 500, 500], (20000, 3))
    for a, b in zip(cm.lattice.locate(x), host.lattice.locate(x)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dtype", DTYPES, ids=["float64", "float32"])
def test_one_material_geometry(tmp_path, host_tables, dtype):
    """A column of liquid argon only: tables of one material, showers that stay and conserve energy."""
    path = ng.cell_gdml(_gdml(tmp_path / "w.gdml", column=COLUMN[:1]), tmp_path / "cell.gdml")
    geo = ng.from_cell(path, ORIGIN, PITCH, SHAPE, device=True)
    assert geo.material_names == ("LAr",) and type(geo.lattice.nav).__name__ == "GridNestedNavigator"
    assert geo.uncut_mm == ng.GRID_MARGIN_MM - 1.0 and geo.lattice.nav.margin == ng.GRID_MARGIN_MM
    tb = cs.device_tables(ng.tables(geo, photoelectric=toy_photoelectric, **SMALL), dtype)
    e, v, d = np.array([100.0]), np.array([[-500.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]])
    out = cs.make_showers_fn(tb, cs.Config(n_cap=1024, m_cap=1 << 16), geometry=geo)(
        jax.random.PRNGKey(1), e, v, d, cs.primary_keys(0, e, v, d))
    with pytest.raises(ValueError, match="uncut step"):   # charged steps longer than the grid's margin: refused
        cs.make_showers_fn(tb, cs.Config(n_cap=1024, m_cap=1 << 16, s_max=ng.GRID_MARGIN_MM), geometry=geo)(
            jax.random.PRNGKey(1), e, v, d, cs.primary_keys(0, e, v, d))
    with pytest.raises(ValueError, match="material"):  # tables of the full column's materials for argon alone: refused
        cs.make_showers_fn(cs.device_tables(host_tables, dtype), cs.Config(n_cap=1024, m_cap=1 << 16), geometry=geo)(
            jax.random.PRNGKey(1), e, v, d, cs.primary_keys(0, e, v, d))
    (ev,), _ = cs.split_events(out, 1)
    total = ev["de"].astype(np.float64).sum() + ev["escaped_mev"] + ev["nuclear_mev"] + ev["lost_mev"]
    np.testing.assert_allclose(total, e[0], rtol=1e-6 if dtype == jnp.float64 else 2e-4)


def test_build(tmp_path):
    """build: the column's lattice from its placements (names with pointer suffixes), the cell cached under a hash of
    the input, every name in arrays required."""
    pytest.importorskip("bdnmc_dune")
    world = _gdml(tmp_path / "w.gdml", cm=True)
    geo = ng.build(world, device=False, arrays=("volTPCAsic",), cache_dir=tmp_path / "cache", offset_mm=(0, 0, 0))
    np.testing.assert_allclose(geo.lattice.pitch, [1000.0, 1000.0, 1000.0])
    assert geo.arrays == ("volTPCAsic",) and len(list((tmp_path / "cache").glob("cell_*.gdml"))) == 1
    assert not list((tmp_path / "cache").glob("*.part"))
    with pytest.raises(ValueError, match="volPixelPlane"):
        ng.build(world, device=False, arrays=("volTPCAsic", "volPixelPlane"), cache_dir=tmp_path / "cache",
                 offset_mm=(0, 0, 0))

