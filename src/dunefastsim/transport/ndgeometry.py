"""ND-LAr's module columns as option B's geometry (v0.0.23): hep-simkernels' exact nested navigator on a box lattice.

DUNE's hall GDML places 35 identical module columns (``volArgonColumn``, 100 x 314.524 x 100 cm of liquid argon with
the field cage, pixel planes and light detectors inside) on a 7 x 1 x 5 grid in ``volArgonCubeDetector75``. Option B
reads one column with ``hepsimkernels.csg.read_gdml_nested`` (its material volumes, each with its mother), in the
column's own frame, and repeats it with ``hepsimkernels.lattice.BoxLattice``: a lane pays for one column's volumes,
not 35. On the device the column is a ``csg_jax.DeviceNestedNavigator``; ``Geometry`` gives the cascade the volume a
step is in, its material index and the distance to the next boundary.

Every volume of the column is kept, the 4000 pixel ASICs and 480 SiPM silicon pieces included. Their regular arrays
(``ARRAYS``: the pixel planes on each anode, the ASICs on each pixel plane, the SiPM masks in each ArCLight and the two
SiPMs in each mask) are box lattices in their mothers (``hepsimkernels.lattice.nested_arrays``), so a lane pays for one
element of each array, not for all of them, with the same volumes and labels as the column read flat. Steps in an
array's lattice box also stop at its cell faces. On the device the rest of the column (about 600 boxes) is searched
through a uniform grid of candidate lists (``csg_jax.GridNestedNavigator``, ``GRID_MM`` cells): a lane tests the boxes
listed for its grid cell. The lists reach GRID_MARGIN_MM beyond each grid cell, so a step of up to ``Geometry.uncut_mm``
never ends on a grid face (every charged step: cascade.Config.s_max is below it); only longer steps (photon free paths)
also stop at the grid cell's faces. Everything outside the columns (the gratings above them, the cryostat, the hall) is
outside the geometry: a particle that leaves the columns is gone (``Deposits.escaped_mev``).

The GDML gives lengths in cm, placements by reference and materials without MEE: the cell is rewritten in mm with
inline placements (``hepsimkernels.gdml.in_mm``), and hepsimkernels.csg gives the materials Geant4's I.

Frame: dunefastsim.geometry.ndlar's detector frame (the centre of the union of the volTPCActive boxes is the
origin), in mm, the frame of the JAXTPC configs and of ``transport.compare``.

The GDML is not redistributed (geometry/inputs.json): ``build`` takes its path. Reading the column needs bdnmc-dune's
GDML reader for the placements (the [ldm] extra), as ``geometry.ndlar.boxes_from_gdml`` does.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COLUMN = "volArgonColumn"
ARRAYS = ("volPixelPlane", "volTPCAsic", "volSiPM_Mask", "volSiPM")  # regular arrays of identical daughters
WORLD = "dunefastsim_cell"
GRID_MM = 200.0  # grid cell of the column's outer nest on the device (GridNestedNavigator); None: every box per lane
GRID_MARGIN_MM = 12.0  # the grid lists every box within this of a grid cell: steps up to GRID_MARGIN_MM - 1 are not cut
SMAX_MM = 10000.0  # longest distance asked of the navigator (a step never leaves its cell, at most ~3.5 m across)
BARN_MM2 = 1e-22


def _base(name: str) -> str:
    """A GDML name without its pointer suffix (name0x1234...)."""
    return re.sub(r"0x[0-9a-fA-F]+$", "", name)


def _column_name(names, column, where):
    """The one GDML volume name whose base (without pointer suffix) is ``column``."""
    full = [n for n in names if _base(n) == column]
    if len(full) != 1:
        raise ValueError(f"{where}: {column} names {len(full)} volumes, not one")
    return full[0]


def cell_gdml(gdml_path, out_path, column: str = COLUMN) -> Path:
    """Write a GDML whose world is one ``column`` (with all its daughters) at the origin, in a void world box of the
    column's size: the cell of the lattice, for csg.NestedNavigator.from_gdml(path, (WORLD,)). Keeps the materials and
    the solids the volumes use (with the solids those refer to), in mm with every placement inline (gdml.in_mm)."""
    from hepsimkernels import gdml as hg

    root = ET.parse(gdml_path).getroot()
    structure = root.find("structure")
    vols = {v.get("name"): v for v in structure.findall("volume")}
    top = _column_name(vols, column, gdml_path)
    keep = []

    def walk(name):
        if name in keep:
            return
        for p in vols[name].findall("physvol"):
            walk(p.find("volumeref").get("ref"))
        keep.append(name)  # daughters before their mother, as GDML wants

    walk(top)
    solids = {s.get("name"): s for s in root.find("solids")}
    need, todo = set(), [vols[n].find("solidref").get("ref") for n in keep]
    while todo:
        s = todo.pop()
        if s in need:
            continue
        need.add(s)
        todo += [e.get("ref") for e in solids[s].iter() if e.get("ref") in solids]
    box = solids[vols[top].find("solidref").get("ref")]
    if box.tag != "box":
        raise ValueError(f"{column}'s solid is a {box.tag}, not a box: the lattice cell must be one")
    void = next((m.get("name") for m in root.find("materials").findall("material")
                 if re.search("vacuum|galactic|air", m.get("name"), re.I)), None)
    if void is None:
        raise ValueError(f"{gdml_path}: no void material (vacuum, galactic or air) for the cell's world")

    out = ET.Element("gdml")
    for tag in ("define", "materials"):
        if root.find(tag) is not None:
            out.append(root.find(tag))
    sol = ET.SubElement(out, "solids")
    for s in root.find("solids"):
        if s.get("name") in need:
            sol.append(s)
    wbox = ET.SubElement(sol, "box", {k: box.get(k) for k in ("x", "y", "z", "lunit") if box.get(k) is not None})
    wbox.set("name", WORLD + "_box")
    st = ET.SubElement(out, "structure")
    for n in keep:
        st.append(vols[n])
    w = ET.SubElement(st, "volume", {"name": WORLD})
    ET.SubElement(w, "materialref", {"ref": void})
    ET.SubElement(w, "solidref", {"ref": WORLD + "_box"})
    pv = ET.SubElement(w, "physvol", {"name": WORLD + "_column"})
    ET.SubElement(pv, "volumeref", {"ref": top})
    ET.SubElement(ET.SubElement(out, "setup", {"name": "Default", "version": "1.0"}), "world", {"ref": WORLD})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(hg.in_mm(out)).write(out_path)
    return out_path


def column_lattice(gdml_path, column: str = COLUMN, offset_mm=None):
    """(origin, pitch, shape) of the columns' placements in the detector frame (mm): a full regular grid of
    unrotated copies, else ValueError. offset_mm: the frame's origin in the world (default: geometry.ndlar's, the
    centre of the volTPCActive union of this GDML)."""
    from bdnmc_dune import gdml  # dependency (the [ldm] extra), not vendored

    from dunefastsim.geometry import ndlar

    geom = gdml.load(str(gdml_path))
    off = ndlar.boxes_from_gdml(str(gdml_path)).offset_mm() if offset_mm is None else np.asarray(offset_mm, float)
    names = [v.get("name") for v in ET.parse(gdml_path).getroot().find("structure").findall("volume")]
    full = _column_name(names, column, gdml_path)
    centres = []
    for _, rot, pos in geom.instances(full):
        if not np.allclose(rot, np.eye(3), atol=1e-9):
            raise ValueError(f"{column}: a placement is rotated; the lattice shifts cells without rotation")
        centres.append(np.asarray(pos, float) - off)
    c = np.array(centres)
    axes = [np.unique(np.round(c[:, a], 6)) for a in range(3)]
    shape = tuple(len(v) for v in axes)
    if int(np.prod(shape)) != len(c):
        raise ValueError(f"{column}: {len(c)} placements do not fill a {shape} grid")
    size = 2.0 * np.asarray(geom.box_half(full), float)
    pitch = np.array([np.diff(v).mean() if len(v) > 1 else size[a] for a, v in enumerate(axes)])
    for a, v in enumerate(axes):
        if len(v) > 1 and not np.allclose(np.diff(v), pitch[a], atol=1e-6):
            raise ValueError(f"{column}: uneven spacing along axis {a}: {np.diff(v)}")
        if pitch[a] < size[a] - 1e-6:            # a gap between columns (pitch > size) is outside the geometry
            raise ValueError(f"{column}: pitch {pitch[a]} mm along axis {a} is less than the column's {size[a]} mm")
    return np.array([v[0] for v in axes]), pitch, shape


def photoelectric_barn(directory=None):
    """(Z, k MeV) -> photoelectric cross section per atom [barn] from hepsimkernels.photoelectric (Livermore,
    EPICS2017; directory: its data, default $G4LEDATA/epics2017/phot), for build_tables' ``photoelectric``."""
    from hepsimkernels import photoelectric as pe

    cache = {}

    def xs(z, k):
        z = int(round(float(z)))
        if z not in cache:
            cache[z] = pe.load([z], directory)[z]
        return pe.xs_per_atom(cache[z], k) / BARN_MM2

    return xs


@dataclass(frozen=True, eq=False)
class Geometry:
    """The columns for the cascade: ``next_boundary(x, d)`` -> (cell, label, distance mm), ``material(label)`` -> the
    index into ``material_names`` (-1: no material), ``labels`` (label -> 'volume|material'), and a deposit's ``vol``
    = cell * n_labels + label (``decode_vol``)."""

    lattice: object
    material_names: tuple  # ndmaterials names, in the navigator's material order: the tables' order
    labels: tuple
    smax: float = SMAX_MM
    arrays: tuple = ()  # the ARRAYS names the column has, built as lattices
    uncut_mm: float = float("inf")  # steps up to this long never end on a grid face (the grid's margin less 1 mm,
    # at least 2 push)

    @property
    def n_labels(self) -> int:
        return len(self.labels)

    def next_boundary(self, x, u):
        return self.lattice.next_boundary(x, u, self.smax)

    def material(self, label):
        return self.lattice.material(label)

    def label_ids(self, volume: str) -> np.ndarray:
        """Labels of the volumes named ``volume`` (e.g. volTPCActive)."""
        return np.array([i for i, s in enumerate(self.labels) if s.split("|")[0] == volume], np.int64)

    def decode_vol(self, vol):
        """(cell, label) of deposits' ``vol`` (cell -1: outside)."""
        vol = np.asarray(vol)
        return np.where(vol >= 0, vol // self.n_labels, -1), np.where(vol >= 0, vol % self.n_labels, 0)


def _nested(cell_path):
    from hepsimkernels import csg

    return csg.NestedNavigator.from_gdml(str(cell_path), (WORLD,))


def build(gdml_path, device: bool = True, arrays=ARRAYS, cache_dir=None, offset_mm=None,
          grid_mm=GRID_MM) -> Geometry:
    """The columns of ``gdml_path`` as a Geometry: on the device (jax.numpy, traceable) or, device=False, on the host
    (NumPy, for checks). Every name in ``arrays`` must be in the column (a typo would fall back to the costlier flat
    navigation). The cell GDML is kept in ``cache_dir`` (default: none kept), named by a hash of the input's bytes,
    the column, dunefastsim's version, hep-simkernels' GDML rewriter and this module's code, and written atomically (a parallel job or a
    crash never leaves a partial file under that name). grid_mm: see ``from_cell``."""
    import os
    import tempfile

    import hepsimkernels.gdml as hg

    import dunefastsim

    gdml_path = Path(gdml_path)
    tag = hashlib.sha256()
    for part in (gdml_path.read_bytes(), COLUMN.encode(), dunefastsim.__version__.encode(),
                 Path(hg.__file__).read_bytes(), Path(__file__).read_bytes()):   # cell_gdml's code too
        tag.update(hashlib.sha256(part).digest())
    origin, pitch, shape = column_lattice(gdml_path, offset_mm=offset_mm)
    with tempfile.TemporaryDirectory(prefix="dunefastsim-cell-") as tmp:
        cell = Path(cache_dir or tmp) / f"cell_{tag.hexdigest()[:16]}.gdml"
        if not cell.exists():
            cell.parent.mkdir(parents=True, exist_ok=True)
            fd, part = tempfile.mkstemp(dir=cell.parent, prefix=cell.stem + ".", suffix=".part")
            os.close(fd)
            part = Path(part)
            try:
                cell_gdml(gdml_path, part)
                os.replace(part, cell)
            finally:
                part.unlink(missing_ok=True)
        geo = from_cell(cell, origin, pitch, shape, device, arrays, grid_mm)
    missing = [a for a in arrays if a not in geo.arrays]
    if missing:
        raise ValueError(f"{gdml_path}: no {missing} in {COLUMN} (arrays to build as lattices)")
    return geo


def from_cell(cell_path, origin, pitch, shape, device: bool = True, arrays=ARRAYS, grid_mm=GRID_MM) -> Geometry:
    """A Geometry from a cell GDML (``cell_gdml``'s output, world WORLD) repeated on a lattice: cell (i, j, k)
    centred at origin + (i, j, k) * pitch (mm, detector frame), shape cells per axis. The names in ``arrays`` that the
    column has are built as lattices in their mothers (hepsimkernels.lattice.nested_arrays; its rules, or ValueError).
    On the device, with grid_mm (mm, scalar or per axis), the nest without the arrays is searched through a uniform
    grid of that cell over the column (hepsimkernels.csg_jax.GridNestedNavigator, margin GRID_MARGIN_MM: the same
    labels; steps longer than ``uncut_mm`` = GRID_MARGIN_MM - 1 also stop at its cell faces, 1 mm covering twice the
    push of float32 positions up to 4e4 mm; every volume of that nest must be a box, else ValueError); grid_mm=None
    tests every volume per lane. The host (device=False) has no grid."""
    from hepsimkernels.lattice import BoxLattice, nested_arrays

    from dunefastsim.transport import ndmaterials as nm

    nav = _nested(cell_path)
    names = tuple(_base(k) for k in nav.materials)
    unknown = [n for n in names if n not in nm.CUTS_KEV]
    if unknown:
        raise ValueError(f"column materials {unknown} are not in ndmaterials: add them (constants and cuts) first")
    have = tuple(a for a in arrays if any(v[5] == a for v in nav.volumes))
    if device:
        import jax.numpy as jnp

        inner = nested_arrays(nav, have, xp=jnp)
        if grid_mm is not None:
            from hepsimkernels.csg_jax import GridNestedNavigator

            # Without arrays nested_arrays gives the plain nest, which the grid then wraps whole.
            if hasattr(inner, "outer"):
                inner.outer = GridNestedNavigator(inner.outer, grid_mm, margin=GRID_MARGIN_MM)
            else:
                inner = GridNestedNavigator(inner, grid_mm, margin=GRID_MARGIN_MM)
        lat = BoxLattice(inner, origin, pitch, shape, xp=jnp)
    else:
        lat = BoxLattice(nested_arrays(nav, have), origin, pitch, shape)
    uncut = GRID_MARGIN_MM - 1.0 if (device and grid_mm is not None) else float("inf")
    return Geometry(lat, names, tuple(nav.labels), arrays=have, uncut_mm=uncut)


def tables(geometry: Geometry, photoelectric=None, **build_kw):
    """emphysics.build_tables for every material of the geometry, in its material order (for
    cascade.device_tables(list)). Delta cuts: liquid argon keeps build_tables' tcut (0.22 MeV unless build_kw sets
    it), so option B in the columns and in infinite argon use the same argon tables; every other material takes its
    reference electron production cut (ndmaterials.cuts_mev). The bremsstrahlung photon cut (kcut, 0.1 MeV unless
    build_kw sets it) is the same in every material. photoelectric: (Z, k) -> barn for elements other than argon
    (default photoelectric_barn(): Livermore EPICS2017)."""
    from dunefastsim.transport import emphysics as em
    from dunefastsim.transport import ndmaterials as nm

    pe = photoelectric_barn() if photoelectric is None else photoelectric
    kw = dict(build_kw)
    lar_tcut = kw.pop("tcut", 0.22)
    return [em.build_tables(material=nm.get(n), tcut=lar_tcut if n == "LAr" else nm.cuts_mev(n)[0],
                            photoelectric=pe, **kw) for n in geometry.material_names]
