"""Builds the inspection model (scene.Scene) of a 3D file: B-rep CAD (STEP, IGES, BREP) through OpenCascade, IFC
through IfcOpenShell, meshes through trimesh. Every part instance becomes a part of its own with a stable id."""
import math
import os

import numpy as np

from ..errors import ConversionError
from ..formats import FORMATS
from .scene import GREY, Part, Scene

LINEAR_DEFLECTION = 0.0005  # relative to the bounding-box diagonal: fine enough to measure on
ANGULAR_DEFLECTION = 0.3
MIN_HOLE_SPAN = 1.5 * math.pi  # a cylinder that goes at least this far round is a hole or a pin, not a fillet
HIDDEN_IFC = ("IfcSpace", "IfcOpeningElement", "IfcVirtualElement", "IfcAnnotation")


def build(ext: str, path: str) -> Scene:
    module = FORMATS[ext][1]
    scene = {"brep": _brep, "ifc": _ifc, "mesh": _mesh}[module](ext, path)
    if not scene.parts:
        raise ConversionError("The model contains no triangulable geometry")
    return scene


# --- B-rep ---------------------------------------------------------------------------------------------------------

def _brep(ext: str, path: str) -> Scene:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.TDF import TDF_LabelSequence
    from OCP.TopLoc import TopLoc_Location

    from .. import brep

    doc = brep._read(ext, path)
    shapes, colors = brep._tools(doc)
    free = TDF_LabelSequence()
    shapes.GetFreeShapes(free)
    box = Bnd_Box()
    for i in range(1, free.Length() + 1):
        BRepBndLib.Add_s(shapes.GetShape_s(free.Value(i)), box, False)
    if box.IsVoid():
        raise ConversionError("The file contains no geometry")
    deflection = box.CornerMin().Distance(box.CornerMax()) * LINEAR_DEFLECTION
    walker = _BrepWalker(shapes, colors, deflection)
    for i in range(1, free.Length() + 1):
        label = free.Value(i)
        walker.walk(label, TopLoc_Location(), [], brep._color(colors, label))
    pmi = _pmi(doc, _length_factor(path)) if ext in brep.STEP_EXTS else []
    return Scene.from_meshes(walker.parts, walker.meshes, {"kind": "cad", "unit": "mm", "pmi": pmi})


class _BrepWalker:
    """Walks the XCAF assembly tree; each prototype shape is triangulated once and placed for every instance."""

    def __init__(self, shapes, colors, deflection: float):
        self.shapes, self.colors, self.deflection = shapes, colors, deflection
        self.parts: list[Part] = []
        self.meshes: list[tuple[np.ndarray, np.ndarray]] = []
        self.prototypes: dict[int, tuple] = {}

    def walk(self, label, location, path: list[str], color: str, depth: int = 0) -> None:
        from OCP.TDF import TDF_Label, TDF_LabelSequence

        from .. import brep

        name = brep._name(label)
        color = brep._color(self.colors, label) or color
        if self.shapes.IsAssembly_s(label) and depth < 30:
            components = TDF_LabelSequence()
            self.shapes.GetComponents_s(label, components)
            for i in range(1, components.Length() + 1):
                component, ref = components.Value(i), TDF_Label()
                if not self.shapes.GetReferredShape_s(component, ref):
                    continue
                inner = location.Multiplied(self.shapes.GetLocation_s(component))
                child_color = brep._color(self.colors, component) or color
                self.walk(ref, inner, path + [name] if name else path, child_color, depth + 1)
            return
        vertices, faces, holes = self._prototype(label)
        matrix = _matrix(location)
        placed = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        number = len(self.parts) + 1
        self.parts.append(Part(id=f"P{number}", name=name or f"Part {number}", type="part",
                               path=" / ".join(path), color=_rgb(color) if color else GREY,
                               holes=[_place_hole(h, matrix) for h in holes]))
        self.meshes.append((placed * 0.001, faces))  # OpenCascade works in mm after import

    def _prototype(self, label) -> tuple:
        tag = label.Tag()
        if tag not in self.prototypes:
            from OCP.BRepMesh import BRepMesh_IncrementalMesh

            shape = self.shapes.GetShape_s(label)
            BRepMesh_IncrementalMesh(shape, self.deflection, False, ANGULAR_DEFLECTION, True)
            vertices, faces = _triangles(shape)
            self.prototypes[tag] = (vertices, faces, _holes(shape))
        return self.prototypes[tag]


def _matrix(location) -> np.ndarray:
    trsf = location.Transformation()
    m = np.eye(4)
    for r in range(3):
        for c in range(4):
            m[r, c] = trsf.Value(r + 1, c + 1)
    return m


def _rgb(color: str) -> tuple:
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _triangles(shape) -> tuple[np.ndarray, np.ndarray]:
    """The triangulation of all faces of `shape`, in the shape's own coordinates (mm)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    vertices, faces, base = [], [], 0
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        explorer.Next()
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is None:
            continue
        trsf = location.Transformation()
        nodes = np.array([(p.X(), p.Y(), p.Z()) for p in
                          (triangulation.Node(i).Transformed(trsf) for i in range(1, triangulation.NbNodes() + 1))])
        tris = np.array([triangulation.Triangle(i).Get() for i in range(1, triangulation.NbTriangles() + 1)]) - 1
        if face.Orientation() == TopAbs_REVERSED:
            tris = tris[:, ::-1]
        vertices.append(nodes)
        faces.append(tris + base)
        base += len(nodes)
    if not faces:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return weld(np.concatenate(vertices), np.concatenate(faces))


def weld(vertices: np.ndarray, faces: np.ndarray, digits: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Joins vertices at the same place (faces are triangulated one by one, so each has its own copy of the shared
    edges), which makes closed solids closed meshes; drops triangles that collapse."""
    _, first, inverse = np.unique(np.round(vertices, digits), axis=0, return_index=True, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return vertices[first], faces[keep]


def _holes(shape) -> list[dict]:
    """Cylindrical holes (and pins) of a part, in its own coordinates (mm): cylinder faces that share an axis and a
    radius are joined, those that go round less than MIN_HOLE_SPAN (fillets) are left out."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    groups: dict[tuple, dict] = {}
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        explorer.Next()
        surface = BRepAdaptor_Surface(face, True)
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = surface.Cylinder()
        axis = cylinder.Axis()
        direction = np.array([axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()])
        origin = np.array([axis.Location().X(), axis.Location().Y(), axis.Location().Z()])
        umin, umax, vmin, vmax = BRepTools.UVBounds_s(face)
        point, normal = gp_Pnt(), gp_Vec()
        BRepGProp_Face(face).Normal((umin + umax) / 2, (vmin + vmax) / 2, point, normal)
        p = np.array([point.X(), point.Y(), point.Z()])
        radial = p - origin - np.dot(p - origin, direction) * direction
        inward = float(np.dot([normal.X(), normal.Y(), normal.Z()], -radial)) > 0
        flip = -1 if direction[np.argmax(np.abs(direction))] < 0 else 1
        direction = direction * flip
        start, end = sorted((vmin * flip, vmax * flip))
        foot = origin - np.dot(origin, direction) * direction  # the axis point nearest the origin: same for one axis
        key = (round(cylinder.Radius(), 3), *np.round(direction, 4), *np.round(foot, 2), inward)
        group = groups.setdefault(key, {"radius": cylinder.Radius(), "direction": direction, "origin": foot,
                                        "span": 0.0, "start": start, "end": end, "hole": inward})
        group["span"] += umax - umin
        group["start"], group["end"] = min(group["start"], start), max(group["end"], end)
    holes = []
    for g in groups.values():
        if g["span"] < MIN_HOLE_SPAN - 1e-6:
            continue
        o, d = g["origin"], g["direction"]
        holes.append({"kind": "hole" if g["hole"] else "pin", "diameter": 2 * g["radius"],
                      "depth": g["end"] - g["start"], "start": (o + d * g["start"]).tolist(),
                      "end": (o + d * g["end"]).tolist()})
    return holes


def _place_hole(hole: dict, matrix: np.ndarray) -> dict:
    """A hole of a prototype at the place of one instance, in mm."""
    place = lambda p: (matrix[:3, :3] @ np.array(p) + matrix[:3, 3]).round(4).tolist()  # noqa: E731
    return {**hole, "start": place(hole["start"]), "end": place(hole["end"]),
            "diameter": round(hole["diameter"], 4), "depth": round(hole["depth"], 4)}


def _length_factor(path: str) -> float:
    """Millimetres per length unit of a STEP file."""
    import mmap
    import re

    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if m := re.search(rb"CONVERSION_BASED_UNIT\s*\(\s*'(\w+)'", data):
            return {b"INCH": 25.4, b"FOOT": 304.8}.get(m.group(1).upper(), 1.0)
        if m := re.search(rb"SI_UNIT\s*\(\s*(\.\w+\.|\$)\s*,\s*\.METRE\.\)", data):
            return {b".MILLI.": 1.0, b".CENTI.": 10.0, b".DECI.": 100.0, b"$": 1000.0}.get(m.group(1).upper(), 1.0)
    return 1.0


def _pmi(doc, factor: float) -> list[dict]:
    """Semantic PMI of a STEP AP242 file: dimensions, geometric tolerances with their datums, and datums. OpenCascade
    hands over tolerances in mm but the values of length dimensions in the unit of the file, so these are converted
    with ``factor`` (mm per file unit). Ranges are left out: OpenCascade 7.9 reads them wrongly."""
    from OCP.TDF import TDF_AttributeIterator, TDF_LabelSequence
    from OCP.XCAFDoc import XCAFDoc_Datum, XCAFDoc_Dimension, XCAFDoc_DocumentTool, XCAFDoc_GeomTolerance

    def attribute(label, kind):
        iterator = TDF_AttributeIterator(label)
        while iterator.More():
            if isinstance(iterator.Value(), kind):
                return iterator.Value().GetObject()
            iterator.Next()
        return None

    def labels(getter) -> list:
        sequence = TDF_LabelSequence()
        getter(sequence)
        return [sequence.Value(i) for i in range(1, sequence.Length() + 1)]

    tool = XCAFDoc_DocumentTool.DimTolTool_s(doc.Main())
    out: list[dict] = []
    for label in labels(tool.GetDimensionLabels):
        if (dimension := attribute(label, XCAFDoc_Dimension)) is None:
            continue
        kind = _enum_name(dimension.GetType())
        if kind in ("DimensionPresentation", "CommonLabel"):  # shown text only, no value
            continue
        angular = "Angular" in kind
        entry = {"kind": "dimension", "type": kind, "unit": "deg" if angular else "mm",
                 "value": round(dimension.GetValue() * (1 if angular else factor), 4)}
        if dimension.IsDimWithPlusMinusTolerance():
            entry.update(tolerance_lower=dimension.GetLowerTolValue(), tolerance_upper=dimension.GetUpperTolValue())
        out.append(entry)
    for label in labels(tool.GetGeomToleranceLabels):
        if (tolerance := attribute(label, XCAFDoc_GeomTolerance)) is None:
            continue
        entry = {"kind": "tolerance", "type": _enum_name(tolerance.GetType()), "unit": "mm",
                 "value": round(tolerance.GetValue(), 4)}
        modifier = _enum_name(tolerance.GetMaterialRequirementModifier())
        if modifier != "None":
            entry["material_condition"] = {"M": "MMC", "L": "LMC"}.get(modifier, modifier)
        datums = [attribute(d, XCAFDoc_Datum) for d in
                  labels(lambda sequence, label=label: tool.GetDatumOfTolerLabels_s(label, sequence))]
        names = [d.GetName().ToCString() for d in datums if d is not None and d.GetName() is not None]
        if names:
            entry["datums"] = names
        out.append(entry)
    datums = sorted({d.GetName().ToCString() for d in (attribute(label, XCAFDoc_Datum)
                                                        for label in labels(tool.GetDatumLabels))
                     if d is not None and d.GetName() is not None})
    out += [{"kind": "datum", "name": name} for name in datums]
    return out


def _enum_name(value) -> str:
    """"XCAFDimTolObjects_DimensionType_Location_LinearDistance" -> "Location_LinearDistance"."""
    text = getattr(value, "name", str(value))
    return text.split("_", 2)[-1] if text.startswith("XCAFDimTolObjects_") else text


# --- IFC -----------------------------------------------------------------------------------------------------------

def _ifc(ext: str, path: str) -> Scene:
    import ifcopenshell.geom
    import ifcopenshell.util.element as element_util

    from .. import ifc

    model = ifc._open(path)
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)  # placement baked in; coordinates in metres
    iterator = ifcopenshell.geom.iterator(settings, model, min(4, os.cpu_count() or 1))
    parts, meshes = [], []
    containers: dict[int, str] = {}
    if iterator.initialize():
        while True:
            shape = iterator.get()
            geometry = shape.geometry
            if len(geometry.faces):
                element = model.by_id(shape.id)
                color, opacity = _ifc_style(geometry)
                parts.append(Part(id=shape.guid, name=_ifc_name(element), type=shape.type,
                                  storey=_storey(element, element_util, containers),
                                  material=_material(element, element_util), color=color, opacity=opacity,
                                  hidden=shape.type in HIDDEN_IFC))
                parts[-1].path = parts[-1].storey
                meshes.append(weld(np.array(geometry.verts).reshape(-1, 3), np.array(geometry.faces).reshape(-1, 3)))
            if not iterator.next():
                break
    storeys = [{"name": s.Name or "", "elevation": _elevation(s, model)} for s in model.by_type("IfcBuildingStorey")]
    return Scene.from_meshes(parts, meshes, {"kind": "building", "unit": "m", "schema": model.schema,
                                             "storeys": sorted(storeys, key=lambda s: s["elevation"])})


def _ifc_style(geometry) -> tuple[tuple, float]:
    if not geometry.materials:
        return GREY, 1.0
    style = geometry.materials[int(np.bincount(np.clip(geometry.material_ids, 0, None)).argmax())]
    transparency = style.transparency if style.has_transparency else 0.0
    opacity = 1.0 - transparency if transparency == transparency else 1.0  # NaN: not set
    return tuple(float(c) for c in style.diffuse.components), max(0.1, opacity)


def _storey(element, element_util, cache: dict) -> str:
    """The storey an element is in (contained in, or aggregated into, also through a space it sits in), else its
    building or site."""
    spatial = element_util.get_container(element) or element_util.get_aggregate(element)
    for _ in range(6):
        if spatial is None or spatial.is_a("IfcBuildingStorey"):
            break
        if spatial.is_a("IfcSpatialStructureElement") and not spatial.is_a("IfcSpace"):
            break  # a building or site: no storey above it
        spatial = element_util.get_container(spatial) or element_util.get_aggregate(spatial)
    if spatial is None:
        return ""
    if spatial.id() not in cache:
        cache[spatial.id()] = spatial.Name or getattr(spatial, "LongName", None) or spatial.is_a()
    return cache[spatial.id()]


def _ifc_name(element) -> str:
    """Name and long name, as rooms carry their number in one and their use in the other ("A103 Kitchen")."""
    name, long_name = element.Name or "", getattr(element, "LongName", None) or ""
    return f"{name} {long_name}".strip() if long_name and long_name != name else name


def _material(element, element_util) -> str:
    """The material, or the materials of a layer set, constituent set or profile set, joined with ' / '."""
    material = element_util.get_material(element, should_skip_usage=True)
    if material is None:
        return ""
    if material.is_a("IfcMaterial"):
        return material.Name or ""
    names = [m.Name for m in element_util.get_materials(element) if getattr(m, "Name", None)]
    return " / ".join(dict.fromkeys(names))


def _elevation(storey, model) -> float:
    """The storey's height above the project origin in metres (its placement, else its Elevation attribute)."""
    import ifcopenshell.util.placement as placement
    import ifcopenshell.util.unit as unit_util

    try:
        if storey.ObjectPlacement:
            return round(float(placement.get_local_placement(storey.ObjectPlacement)[2, 3])
                         * unit_util.calculate_unit_scale(model), 4)
    except Exception:
        pass
    return round(float(storey.Elevation or 0) * unit_util.calculate_unit_scale(model), 4)


# --- meshes --------------------------------------------------------------------------------------------------------

def _mesh(ext: str, path: str) -> Scene:
    import trimesh

    from .. import mesh

    loaded = mesh.load(ext, path)
    to_z_up = np.eye(4) if ext in mesh.Z_UP else trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0])
    parts, meshes = [], []
    for node in loaded.graph.nodes_geometry:
        transform, geometry_name = loaded.graph[node]
        geometry = loaded.geometry[geometry_name]
        if not isinstance(geometry, trimesh.Trimesh) or len(geometry.faces) == 0:
            continue
        number = len(parts) + 1
        color = GREY
        try:
            rgba = geometry.visual.main_color
            color = tuple(float(c) / 255 for c in rgba[:3])
        except Exception:
            pass
        parts.append(Part(id=f"P{number}", name=str(node if node != geometry_name or number > 1 else geometry_name),
                          type="mesh", color=color))
        vertices = trimesh.transform_points(geometry.vertices, to_z_up @ transform)
        meshes.append((vertices, geometry.faces))
    # Mesh files carry no unit: their numbers are kept as they are ("file units")
    return Scene.from_meshes(parts, meshes, {"kind": "mesh", "unit": "file units"})
