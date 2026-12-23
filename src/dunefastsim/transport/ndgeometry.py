"""ND-LAr's module columns as option B's geometry (v0.0.22): hep-simkernels' exact nested navigator on a box lattice.

DUNE's hall GDML places 35 identical module columns (``volArgonColumn``, 100 x 314.524 x 100 cm of liquid argon with
the field cage, pixel planes and light detectors inside) on a 7 x 1 x 5 grid in ``volArgonCubeDetector75``. Option B
reads one column with ``hepsimkernels.csg.read_gdml_nested`` (its material volumes, each with its mother), in the
column's own frame, and repeats it with ``hepsimkernels.lattice.BoxLattice``: a lane pays for one column's volumes,
not 35. On the device the column is a ``csg_jax.DeviceNestedNavigator``; ``Geometry`` gives the cascade the volume a
step is in, its material index and the distance to the next boundary.

What is left out (``EXCLUDE``, recorded in the README): the 4000 pixel ASICs of a column (silicon, 1.422 x 16 x 16 mm,
18 % of the anode area: about 0.3 % X0 averaged over the anode) and the 480 SiPM silicon pieces of its light
detectors. The navigator tests every volume of the column for every lane, so these 4480 small volumes would cost 8.6
times the rest; left out, their space is the argon of their mother volume. Everything outside the columns (the
gratings above them, the cryostat, the hall) is outside the geometry: a particle that leaves the columns is gone
(``Deposits.escaped_mev``).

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
EXCLUDE = ("volTPCAsic", "volSiPM", "volSiPM_Sens")
WORLD = "dunefastsim_cell"
SMAX_MM = 10000.0  # longest distance asked of the navigator (a step never leaves its cell, at most ~3.5 m across)
BARN_MM2 = 1e-22


def _base(name: str) -> str:
    """A GDML name without its pointer suffix (name0x1234...)."""
    return re.sub(r"0x[0-9a-fA-F]+$", "", name)


def cell_gdml(gdml_path, out_path, column: str = COLUMN, exclude=EXCLUDE) -> Path:
    """Write a GDML whose world is one ``column`` (with its daughters, less the volumes named in ``exclude``) at the
    origin, in a void world box of the column's size: the cell of the lattice, for csg.NestedNavigator.from_gdml(path,
    (WORLD,)). Keeps the defines and materials, and the solids the kept volumes use (with the solids those refer to)."""
    root = ET.parse(gdml_path).getroot()
    structure = root.find("structure")
    vols = {v.get("name"): v for v in structure.findall("volume")}
    by_base = {}
    for n in vols:
        by_base.setdefault(_base(n), []).append(n)
    if len(by_base.get(column, [])) != 1:
        raise ValueError(f"{gdml_path}: {column} names {len(by_base.get(column, []))} volumes, not one")
    top = by_base[column][0]
    drop = set(exclude)
    keep = []

    def walk(name):
        if name in keep:
            return
        for p in vols[name].findall("physvol"):
            ref = p.find("volumeref").get("ref")
            if _base(ref) not in drop:
                walk(ref)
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
        v = vols[n]
        for p in list(v.findall("physvol")):
            if _base(p.find("volumeref").get("ref")) in drop:
                v.remove(p)
        st.append(v)
    w = ET.SubElement(st, "volume", {"name": WORLD})
    ET.SubElement(w, "materialref", {"ref": void})
    ET.SubElement(w, "solidref", {"ref": WORLD + "_box"})
    pv = ET.SubElement(w, "physvol", {"name": WORLD + "_column"})
    ET.SubElement(pv, "volumeref", {"ref": top})
    ET.SubElement(ET.SubElement(out, "setup", {"name": "Default", "version": "1.0"}), "world", {"ref": WORLD})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(out).write(out_path)
    return out_path


def column_lattice(gdml_path, column: str = COLUMN, offset_mm=None):
    """(origin, pitch, shape) of the columns' placements in the detector frame (mm): a full regular grid of
    unrotated copies, else ValueError. offset_mm: the frame's origin in the world (default: geometry.ndlar's, the
    centre of the volTPCActive union of this GDML)."""
    from bdnmc_dune import gdml  # dependency (the [ldm] extra), not vendored

    from dunefastsim.geometry import ndlar

    geom = gdml.load(str(gdml_path))
    off = ndlar.boxes_from_gdml(str(gdml_path)).offset_mm() if offset_mm is None else np.asarray(offset_mm, float)
    centres = []
    for _, rot, pos in geom.instances(column):
        if not np.allclose(rot, np.eye(3), atol=1e-9):
            raise ValueError(f"{column}: a placement is rotated; the lattice shifts cells without rotation")
        centres.append(np.asarray(pos, float) - off)
    c = np.array(centres)
    axes = [np.unique(np.round(c[:, a], 6)) for a in range(3)]
    shape = tuple(len(v) for v in axes)
    if int(np.prod(shape)) != len(c):
        raise ValueError(f"{column}: {len(c)} placements do not fill a {shape} grid")
    size = 2.0 * np.asarray(geom.box_half(column), float)
    pitch = np.array([np.diff(v).mean() if len(v) > 1 else size[a] for a, v in enumerate(axes)])
    for a, v in enumerate(axes):
        if len(v) > 1 and not np.allclose(np.diff(v), pitch[a], atol=1e-6):
            raise ValueError(f"{column}: uneven spacing along axis {a}: {np.diff(v)}")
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


def build(gdml_path, device: bool = True, exclude=EXCLUDE, cache_dir=None, offset_mm=None) -> Geometry:
    """The columns of ``gdml_path`` as a Geometry: on the device (jax.numpy, traceable) or, device=False, on the host
    (NumPy, for checks). The cell GDML is written to ``cache_dir`` (default: a new temporary directory),
    named by the input's name and size and the excluded volumes."""
    gdml_path = Path(gdml_path)
    tag = hashlib.sha256(f"{gdml_path.name}|{gdml_path.stat().st_size}|{','.join(sorted(exclude))}".encode())
    if cache_dir is None:
        import tempfile

        cache_dir = tempfile.mkdtemp(prefix="dunefastsim-cell-")
    cell = Path(cache_dir) / f"cell_{tag.hexdigest()[:16]}.gdml"
    if not cell.exists():
        cell_gdml(gdml_path, cell, exclude=exclude)
    origin, pitch, shape = column_lattice(gdml_path, offset_mm=offset_mm)
    return from_cell(cell, origin, pitch, shape, device)


def from_cell(cell_path, origin, pitch, shape, device: bool = True) -> Geometry:
    """A Geometry from a cell GDML (``cell_gdml``'s output, world WORLD) repeated on a lattice: cell (i, j, k)
    centred at origin + (i, j, k) * pitch (mm, detector frame), shape cells per axis."""
    from hepsimkernels.lattice import BoxLattice

    from dunefastsim.transport import ndmaterials as nm

    nav = _nested(cell_path)
    names = tuple(_base(k) for k in nav.materials)
    unknown = [n for n in names if n not in nm.CUTS_KEV]
    if unknown:
        raise ValueError(f"column materials {unknown} are not in ndmaterials: add them (constants and cuts) first")
    if device:
        import jax.numpy as jnp
        from hepsimkernels import csg_jax

        lat = BoxLattice(csg_jax.DeviceNestedNavigator(nav), origin, pitch, shape, xp=jnp)
    else:
        lat = BoxLattice(nav, origin, pitch, shape)
    return Geometry(lat, names, tuple(nav.labels))


def tables(geometry: Geometry, photoelectric=None, **build_kw):
    """emphysics.build_tables for every material of the geometry, in its material order (for
    cascade.device_tables(list)). Delta cuts: liquid argon keeps build_tables' tcut (0.22 MeV unless build_kw sets
    it), so option B in the columns and in infinite argon use the same argon tables; every other material takes its
    reference production cut (ndmaterials.cuts_mev). photoelectric: (Z, k) -> barn for elements other than argon
    (default photoelectric_barn(): Livermore EPICS2017)."""
    from dunefastsim.transport import emphysics as em
    from dunefastsim.transport import ndmaterials as nm

    pe = photoelectric_barn() if photoelectric is None else photoelectric
    kw = dict(build_kw)
    lar_tcut = kw.pop("tcut", 0.22)
    return [em.build_tables(material=nm.get(n), tcut=lar_tcut if n == "LAr" else nm.cuts_mev(n)[0],
                            photoelectric=pe, **kw) for n in geometry.material_names]
