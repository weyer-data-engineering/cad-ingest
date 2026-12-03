"""The element tables of a 3D model (operation "extract" with "tables"), for questions a client answers with SQL:
IFC elements with their storey, material and type, and all their property and quantity values; CAD parts with sizes,
volumes and holes, and the PMI of STEP AP242 files. Part ids are those of the inspection model, so a row names the
part that a view highlights or a measurement measures."""
import numpy as np

from ..formats import FORMATS

MAX_ROWS = 200_000  # per table: a few large models have millions of property values


def tables(ext: str, path: str, scene=None) -> tuple[list[dict], list[str]]:
    """(tables, warnings). B-rep tables come from the inspection model (`scene`, built if None)."""
    module = FORMATS[ext][1]
    if module == "ifc":
        return _ifc(path)
    if module == "brep":
        if scene is None:
            from .build import build

            scene = build(ext, path)
        return _brep(scene)
    return [], []


def _table(name: str, description: str, columns: list[tuple[str, str]], rows: list[list], warnings: list[str]) -> dict:
    if len(rows) > MAX_ROWS:
        warnings.append(f"Table {name} was cut to {MAX_ROWS} of {len(rows)} rows")
        rows = rows[:MAX_ROWS]
    return {"name": name, "description": description, "columns": [{"name": n, "type": t} for n, t in columns],
            "rows": rows}


def _value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return value if np.isfinite(value) else None
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)[:1000]
    return str(value)[:1000]


# --- IFC -----------------------------------------------------------------------------------------------------------

def _ifc(path: str) -> tuple[list[dict], list[str]]:
    import ifcopenshell.util.element as element_util

    from .. import ifc
    from .build import _elevation, _ifc_name, _material, _storey

    model = ifc._open(path)
    warnings: list[str] = []
    elements, properties, containers = [], [], {}
    products = [p for p in model.by_type("IfcProduct") if p.is_a("IfcElement") or p.is_a("IfcSpace")]
    for element in products:
        guid = element.GlobalId
        element_type = element_util.get_type(element)
        elements.append([guid, element.is_a(), _value(getattr(element, "PredefinedType", None)), _ifc_name(element),
                         _value(getattr(element, "ObjectType", None)), element_type.Name if element_type else None,
                         _storey(element, element_util, containers), _material(element, element_util) or None,
                         _value(getattr(element, "Tag", None)), _value(element.Description)])
        if len(properties) > MAX_ROWS:
            continue
        for pset, values in element_util.get_psets(element).items():
            for name, value in values.items():
                if name == "id" or isinstance(value, dict) or value in (None, ""):
                    continue
                number = value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
                properties.append([guid, pset, name, _value(value), number])
    storeys = sorted(([s.GlobalId, s.Name, _elevation(s, model)] for s in model.by_type("IfcBuildingStorey")),
                     key=lambda row: row[2])
    out = [
        _table("elements", "Building elements and spaces: one row per element; id is the IFC GlobalId",
               [("id", "TEXT"), ("ifc_type", "TEXT"), ("predefined_type", "TEXT"), ("name", "TEXT"),
                ("object_type", "TEXT"), ("type_name", "TEXT"), ("storey", "TEXT"), ("material", "TEXT"),
                ("tag", "TEXT"), ("description", "TEXT")], elements, warnings),
        _table("properties", "Property and quantity values of the elements (property sets and quantity sets "
               "including those of their types); number is set for numeric values",
               [("id", "TEXT"), ("set", "TEXT"), ("property", "TEXT"), ("value", "TEXT"), ("number", "REAL")],
               properties, warnings),
        _table("storeys", "Storeys with their elevation in metres",
               [("id", "TEXT"), ("name", "TEXT"), ("elevation_m", "REAL")], storeys, warnings),
    ]
    return [t for t in out if t["rows"]], warnings


# --- CAD -----------------------------------------------------------------------------------------------------------

def _brep(scene) -> tuple[list[dict], list[str]]:
    from .measure import _properties

    warnings: list[str] = []
    parts, holes = [], []
    for i, p in enumerate(scene.parts):
        props = _properties(scene, i)
        size = (props["max"] - props["min"]) * 1000
        center = props["center"] * 1000
        count = sum(1 for h in p.holes if h["kind"] == "hole")
        parts.append([p.id, p.name, p.path or None, "#%02x%02x%02x" % tuple(round(c * 255) for c in p.color),
                      *(round(float(v), 3) for v in size), *(round(float(v), 3) for v in center),
                      round(props["volume"] * 1e9, 3) if props["volume"] is not None else None,
                      round(props["area"] * 1e6, 3), count])
        for h in p.holes:
            holes.append([p.id, h["kind"], h["diameter"], h["depth"], *h["start"],
                          *(round(e - s, 4) for s, e in zip(h["start"], h["end"]))])
    pmi = [[e["kind"], e.get("type") or e.get("name"), e.get("value"), e.get("unit"), e.get("tolerance_lower"),
            e.get("tolerance_upper"), e.get("material_condition"), ", ".join(e.get("datums", [])) or None]
           for e in scene.info.get("pmi", [])]
    out = [
        _table("parts", "One row per part instance, sizes and position in mm, volume in mm³, area in mm²; id as in "
               "the views and measurements of the model",
               [("id", "TEXT"), ("name", "TEXT"), ("assembly", "TEXT"), ("colour", "TEXT"), ("size_x", "REAL"),
                ("size_y", "REAL"), ("size_z", "REAL"), ("center_x", "REAL"), ("center_y", "REAL"),
                ("center_z", "REAL"), ("volume", "REAL"), ("area", "REAL"), ("holes", "INTEGER")], parts, warnings),
        _table("holes", "Cylindrical bores (kind hole) and pins (kind pin) per part, in mm: start point and axis "
               "vector (axis length = depth)",
               [("part_id", "TEXT"), ("kind", "TEXT"), ("diameter", "REAL"), ("depth", "REAL"), ("x", "REAL"),
                ("y", "REAL"), ("z", "REAL"), ("axis_x", "REAL"), ("axis_y", "REAL"), ("axis_z", "REAL")],
               holes, warnings),
        _table("pmi", "Product manufacturing information of the STEP file: dimensions, geometric tolerances with "
               "their datums, and datums",
               [("kind", "TEXT"), ("type", "TEXT"), ("value", "REAL"), ("unit", "TEXT"), ("tolerance_lower", "REAL"),
                ("tolerance_upper", "REAL"), ("material_condition", "TEXT"), ("datums", "TEXT")], pmi, warnings),
    ]
    return [t for t in out if t["rows"]], warnings
