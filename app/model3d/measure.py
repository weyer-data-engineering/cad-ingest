"""Measurements on an inspection model: sizes and quantities of parts, distances, clashes and clearances, holes, wall
thickness, sections and mass. Results are plain dicts in the units of the model: mm for CAD (lengths in mm, areas in
mm², volumes in mm³), m for buildings (m, m², m³); mesh files keep their own units. Measured on the triangulated
surface, which follows curved faces to within about 0.05 % of the model size."""
import math
from collections import Counter, defaultdict

import numpy as np

from .scene import Scene
from .select import select

MAX_PARTS_LISTED = 200
MAX_PAIRS = 200_000  # candidate pairs whose boxes touch, checked exactly
MAX_CLASHES = 100
THICKNESS_SAMPLES = 400
RAY_CHUNK = 8
# kg/m³ by words in the material name, for mass without a given density; checked in order
DENSITIES = (("stainless", 7900), ("edelstahl", 7900), ("1.4301", 7900), ("1.4404", 7900), ("steel", 7850),
             ("stahl", 7850), ("s235", 7850), ("s355", 7850), ("aluminium", 2700), ("aluminum", 2700),
             ("copper", 8960), ("kupfer", 8960), ("brass", 8500), ("messing", 8500), ("cast iron", 7200),
             ("guss", 7200), ("reinforced concrete", 2500), ("stahlbeton", 2500), ("concrete", 2400),
             ("beton", 2400), ("brick", 1800), ("ziegel", 1800), ("mauerwerk", 1800), ("masonry", 1800),
             ("gypsum", 1000), ("gips", 1000), ("glass", 2500), ("glas", 2500), ("timber", 500), ("wood", 500),
             ("holz", 500), ("pvc", 1400), ("polyethylene", 950), ("pe-hd", 950), ("insulation", 30),
             ("dämm", 30), ("daemm", 30))


class MeasureError(ValueError):
    """A measurement that cannot be made as asked."""


class Units:
    def __init__(self, scene: Scene):
        kind = scene.info.get("kind")
        self.factor = 1000.0 if kind == "cad" else 1.0  # model metres -> output length unit
        self.length = {"cad": "mm", "building": "m"}.get(kind, "file units")
        self.area = f"{self.length}²" if self.length != "file units" else "file units²"
        self.volume = f"{self.length}³" if self.length != "file units" else "file units³"

    def len(self, metres) -> float:
        return _round(float(metres) * self.factor)

    def vec(self, metres) -> list[float]:
        return [_round(float(v) * self.factor) for v in metres]

    def describe(self) -> dict:
        return {"length": self.length, "area": self.area, "volume": self.volume}


def _round(value: float, digits: int = 5) -> float:
    if value == 0 or not math.isfinite(value):
        return value
    return round(value, max(0, digits - 1 - int(math.floor(math.log10(abs(value))))))


def measure(scene: Scene, request: dict) -> dict:
    action = request.get("measure", "overview")
    handler = {"overview": overview, "parts": parts, "distance": distance, "clashes": clashes, "holes": holes,
               "thickness": thickness, "section": section, "mass": mass}.get(action)
    if handler is None:
        raise MeasureError(f"Unknown measurement '{action}' (known: overview, parts, distance, clashes, holes, "
                           "thickness, section, mass)")
    result = handler(scene, request, Units(scene))
    return {"measure": action, "units": Units(scene).describe(), **result}


def _chosen(scene: Scene, selectors, what: str, required: bool = False) -> list[int]:
    if not selectors:
        if required:
            raise MeasureError(f"'{what}' needs selectors of the parts to measure")
        return [i for i, p in enumerate(scene.parts) if not p.hidden]
    selection = select(scene, list(selectors))
    if not selection.indices:
        raise MeasureError(f"{what}: nothing matches {', '.join(repr(s) for s in selection.unmatched)}")
    return selection.indices


# --- sizes and quantities ------------------------------------------------------------------------------------------

def _properties(scene: Scene, i: int) -> dict:
    vertices, faces = scene.mesh(i)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = float(np.linalg.norm(cross, axis=1).sum() / 2)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    closed = bool(len(counts)) and bool(np.all(counts == 2))
    volume = abs(float(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()) / 6) \
        if closed else None
    centre = triangles.mean(axis=1)
    return {"min": vertices.min(axis=0), "max": vertices.max(axis=0), "area": area, "volume": volume,
            "closed": closed, "center": (centre * np.linalg.norm(cross, axis=1)[:, None]).sum(axis=0)
            / max(np.linalg.norm(cross, axis=1).sum(), 1e-30)}


def _part_row(scene: Scene, i: int, u: Units, props: dict | None = None) -> dict:
    p = scene.parts[i]
    props = props or _properties(scene, i)
    row = {"id": p.id, "name": p.name, "type": p.type}
    for key in ("path", "storey", "material"):
        if getattr(p, key) and not (key == "path" and p.path == p.storey):
            row[key] = getattr(p, key)
    if scene.info.get("files") and len(scene.info["files"]) > 1:
        row["file"] = scene.info["files"][p.file]
    row["size"] = u.vec(props["max"] - props["min"])
    row["min"], row["max"] = u.vec(props["min"]), u.vec(props["max"])
    row["area"] = _round(props["area"] * u.factor ** 2)
    if props["volume"] is not None:
        row["volume"] = _round(props["volume"] * u.factor ** 3)
    else:
        row["volume"] = None
        row["note"] = "surface not closed: no volume"
    return row


def overview(scene: Scene, request: dict, u: Units) -> dict:
    lo, hi = scene.bounds()
    shown = [p for p in scene.parts if not p.hidden]
    result = {"files": scene.info.get("files"), "kind": scene.info.get("kind"), "parts": len(scene.parts),
              "size": u.vec(hi - lo), "min": u.vec(lo), "max": u.vec(hi),
              "types": dict(Counter(p.type for p in scene.parts).most_common(40)),
              "triangles": int(len(scene.faces))}
    if scene.info.get("storeys"):
        counts = Counter(p.storey for p in shown)
        result["storeys"] = [{"name": s["name"], "elevation": u.len(s["elevation"]), "parts": counts.get(s["name"], 0)}
                             for s in scene.info["storeys"]]
    if scene.info.get("kind") == "cad":
        assemblies = Counter(p.path for p in scene.parts if p.path)
        result["assemblies"] = dict(assemblies.most_common(30))
        result["holes"] = sum(1 for p in scene.parts for h in p.holes if h["kind"] == "hole")
        if scene.info.get("pmi"):
            result["pmi"] = dict(Counter(f"{e['kind']} {e.get('type', '')}".strip() for e in scene.info["pmi"]))
    return {k: v for k, v in result.items() if v is not None}


def parts(scene: Scene, request: dict, u: Units) -> dict:
    chosen = _chosen(scene, request.get("parts"), "parts")
    rows, volume, area, open_parts = [], 0.0, 0.0, 0
    by_type: dict[str, dict] = defaultdict(lambda: {"count": 0, "volume": 0.0, "area": 0.0})
    for i in chosen:
        props = _properties(scene, i)
        area += props["area"]
        t = by_type[scene.parts[i].type]
        t["count"] += 1
        t["area"] += props["area"]
        if props["volume"] is None:
            open_parts += 1
        else:
            volume += props["volume"]
            t["volume"] += props["volume"]
        if len(rows) < int(request.get("limit") or MAX_PARTS_LISTED):
            rows.append(_part_row(scene, i, u, props))
    lo, hi = scene.bounds(chosen)
    result = {"count": len(chosen), "size": u.vec(hi - lo), "min": u.vec(lo), "max": u.vec(hi),
              "total_area": _round(area * u.factor ** 2), "total_volume": _round(volume * u.factor ** 3),
              "by_type": {k: {"count": v["count"], "volume": _round(v["volume"] * u.factor ** 3),
                              "area": _round(v["area"] * u.factor ** 2)} for k, v in by_type.items()},
              "parts": rows}
    if open_parts:
        result["note"] = f"{open_parts} parts have no closed surface; their volume is not in total_volume"
    if len(chosen) > len(rows):
        result["listed"] = len(rows)
    return result


# --- distances and clashes -----------------------------------------------------------------------------------------

class _Geometry:
    """FCL collision objects and manifold solids of parts, built on first use."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.objects: dict[int, object] = {}
        self.solids: dict[int, object] = {}
        self.boxes = np.array([scene.bounds([i]) for i in range(len(scene.parts))]) if scene.parts else np.zeros((0, 2, 3))

    def fcl(self, i: int):
        import fcl

        if i not in self.objects:
            vertices, faces = self.scene.mesh(i)
            model = fcl.BVHModel()
            model.beginModel(len(vertices), len(faces))
            model.addSubModel(vertices.astype(np.float64), faces.astype(np.int32))
            model.endModel()
            self.objects[i] = fcl.CollisionObject(model, fcl.Transform())
        return self.objects[i]

    def solid(self, i: int, origin: np.ndarray):
        """A manifold solid of part i relative to `origin`, None if its surface is not closed."""
        import manifold3d

        key = (i, tuple(np.round(origin, 6)))
        if key not in self.solids:
            vertices, faces = self.scene.mesh(i)
            try:
                mesh = manifold3d.Mesh(vert_properties=(vertices - origin).astype(np.float32),
                                       tri_verts=faces.astype(np.uint32))
                mesh.merge()
                solid = manifold3d.Manifold(mesh)
                self.solids[key] = solid if solid.status() == manifold3d.Error.NoError and not solid.is_empty() \
                    else None
            except Exception:
                self.solids[key] = None
        return self.solids[key]

    def distance(self, i: int, j: int) -> tuple[float, np.ndarray, np.ndarray]:
        import fcl

        request = fcl.DistanceRequest(enable_nearest_points=True, enable_signed_distance=True)
        result = fcl.DistanceResult()
        d = fcl.distance(self.fcl(i), self.fcl(j), request, result)
        return max(float(d), 0.0), np.array(result.nearest_points[0]), np.array(result.nearest_points[1])

    def collide(self, i: int, j: int) -> bool:
        import fcl

        return fcl.collide(self.fcl(i), self.fcl(j), fcl.CollisionRequest(), fcl.CollisionResult()) > 0


def _pairs(boxes: np.ndarray, a: list[int], b: list[int] | None, gap: float) -> list[tuple[int, int]]:
    """Pairs of parts (one from a, one from b, or two from a) whose boxes grown by `gap` overlap: sweep along x."""
    group_a = np.array(a)
    group_b = np.array(b) if b is not None else group_a
    lo_a, hi_a = boxes[group_a, 0] - gap, boxes[group_a, 1] + gap
    lo_b, hi_b = boxes[group_b, 0], boxes[group_b, 1]
    order = np.argsort(lo_b[:, 0])
    starts = lo_b[order, 0]
    pairs = []
    for k, i in enumerate(group_a):
        reach = np.searchsorted(starts, hi_a[k, 0], side="right")
        candidates = order[:reach]
        candidates = candidates[hi_b[candidates, 0] >= lo_a[k, 0]]
        overlap = np.all((lo_b[candidates] <= hi_a[k]) & (hi_b[candidates] >= lo_a[k]), axis=1)
        for j in group_b[candidates[overlap]]:
            if i != j and (b is not None or i < j):
                pairs.append((int(i), int(j)))
        if len(pairs) > MAX_PAIRS:
            raise MeasureError("Too many parts lie close together; choose fewer parts")
    return pairs


def distance(scene: Scene, request: dict, u: Units) -> dict:
    a = _chosen(scene, request.get("parts"), "parts", required=True)
    b = _chosen(scene, request.get("to"), "to", required=True)
    if set(a) & set(b):
        raise MeasureError("'parts' and 'to' must choose different parts")
    geometry = _Geometry(scene)
    boxes = geometry.boxes
    # Box distances give lower bounds: check the closest pairs first and stop when no box can be closer
    lo_a, hi_a = boxes[a, 0], boxes[a, 1]
    best = (math.inf, None, None, None, None)
    gaps = []
    for k, j in enumerate(b):
        gap = np.maximum(0, np.maximum(lo_a - boxes[j, 1], boxes[j, 0] - hi_a))
        gaps.append(np.linalg.norm(gap, axis=1))
    gaps = np.array(gaps)  # (len(b), len(a))
    for flat in np.argsort(gaps, axis=None)[:5000]:
        kb, ka = np.unravel_index(flat, gaps.shape)
        if gaps[kb, ka] >= best[0]:
            break
        d, p, q = geometry.distance(a[ka], b[kb])
        if d < best[0]:
            best = (d, a[ka], b[kb], p, q)
    d, i, j, p, q = best
    if i is None:
        raise MeasureError("The distance could not be measured")
    result = {"distance": u.len(d), "between": [_short(scene, i), _short(scene, j)],
              "points": [u.vec(p), u.vec(q)]}
    if d == 0:
        result["note"] = "the parts touch or overlap"
        if geometry.collide(i, j):
            result["note"] = "the parts overlap; see measure 'clashes' for the overlap"
    if len(a) == 1 and len(b) == 1:
        ca, cb = (boxes[i, 0] + boxes[i, 1]) / 2, (boxes[j, 0] + boxes[j, 1]) / 2
        result["center_distance"] = u.len(np.linalg.norm(cb - ca))
        result["center_offset"] = u.vec(cb - ca)
    return result


def _short(scene: Scene, i: int) -> dict:
    p = scene.parts[i]
    row = {"id": p.id, "name": p.name, "type": p.type}
    if p.storey:
        row["storey"] = p.storey
    if scene.info.get("files") and len(scene.info["files"]) > 1:
        row["file"] = scene.info["files"][p.file]
    return row


def clashes(scene: Scene, request: dict, u: Units) -> dict:
    """Parts that overlap by more than `tolerance`, and with `clearance` also parts closer than that."""
    a = _chosen(scene, request.get("parts"), "parts")
    b = _chosen(scene, request.get("to"), "to") if request.get("to") else None
    tolerance = float(request.get("tolerance") or 0) / u.factor  # overlaps up to this depth are fitting, not clashes
    clearance = float(request.get("clearance") or 0) / u.factor
    if b is not None:
        b = [j for j in b if j not in set(a)]
    geometry = _Geometry(scene)
    pairs = _pairs(geometry.boxes, a, b, clearance)
    found, near, touching, unknown = [], [], 0, 0
    for i, j in pairs:
        if geometry.collide(i, j):
            overlap = _overlap(geometry, i, j)
            if overlap is None:  # an open surface (a duct without end caps): only where the two boxes overlap
                unknown += 1
                lo = np.maximum(geometry.boxes[i, 0], geometry.boxes[j, 0])
                hi = np.minimum(geometry.boxes[i, 1], geometry.boxes[j, 1])
                found.append({"parts": [_short(scene, i), _short(scene, j)], "depth": None,
                              "overlap_min": u.vec(lo), "overlap_max": u.vec(hi), "estimate": True})
                continue
            depth, volume, lo, hi = overlap
            if depth <= tolerance or volume <= 0:
                touching += 1
                continue
            found.append({"parts": [_short(scene, i), _short(scene, j)], "depth": u.len(depth),
                          "overlap_volume": _round(volume * u.factor ** 3), "overlap_min": u.vec(lo),
                          "overlap_max": u.vec(hi), "_sort": -volume})
        elif clearance > 0:
            d, p, q = geometry.distance(i, j)
            if d < clearance:
                near.append({"parts": [_short(scene, i), _short(scene, j)], "distance": u.len(d),
                             "points": [u.vec(p), u.vec(q)], "_sort": d})
    found.sort(key=lambda c: c.get("_sort", 0))
    near.sort(key=lambda c: c["_sort"])
    for entry in found + near:
        entry.pop("_sort", None)
    result = {"checked_pairs": len(pairs), "clashes": len(found), "by_types": _summary(found, "type"),
              "list": found[:MAX_CLASHES], "touching": touching}
    if any(p.storey for p in scene.parts):
        result["by_storey"] = _summary(found, "storey")
    if clearance > 0:
        result.update(too_close=len(near), close_list=near[:MAX_CLASHES], clearance=u.len(clearance))
    if tolerance:
        result["tolerance"] = u.len(tolerance)
    if unknown:
        result["note"] = (f"{unknown} clashes involve an open surface (such as a duct without end caps): the surfaces "
                          "cross, but depth and volume cannot be measured; overlap_min/max ('estimate') is where "
                          "the boxes of the two parts overlap")
    return result


def _summary(found: list[dict], key: str) -> dict[str, int]:
    """How many clashes there are per pair of types ("IfcDuctSegment / IfcWall") or per storey."""
    counts = Counter(" / ".join(sorted({str(p.get(key, "")) for p in c["parts"]})) for c in found)
    return dict(counts.most_common(20))


def _overlap(geometry: _Geometry, i: int, j: int):
    """(depth, volume, lower corner, upper corner) of the overlap of two closed parts; None if one is open."""
    lo = np.minimum(geometry.boxes[i, 0], geometry.boxes[j, 0])
    origin = lo + (np.maximum(geometry.boxes[i, 1], geometry.boxes[j, 1]) - lo) / 2  # 32-bit floats near zero
    first, second = geometry.solid(i, origin), geometry.solid(j, origin)
    if first is None or second is None:
        return None
    common = first ^ second
    if common.is_empty():
        return 0.0, 0.0, origin, origin
    box = np.array(common.bounding_box()).reshape(2, 3)
    return float((box[1] - box[0]).min()), float(common.volume()), box[0] + origin, box[1] + origin


# --- features ------------------------------------------------------------------------------------------------------

def holes(scene: Scene, request: dict, u: Units) -> dict:
    if scene.info.get("kind") != "cad":
        raise MeasureError("Holes are read from the exact geometry of STEP, IGES and BREP files only")
    chosen = _chosen(scene, request.get("parts"), "parts")
    groups: dict[tuple, dict] = {}
    for i in chosen:
        for h in scene.parts[i].holes:
            if h["kind"] != "hole" and not request.get("pins"):
                continue
            key = (h["kind"], round(h["diameter"], 3), round(h["depth"], 3))
            group = groups.setdefault(key, {"kind": h["kind"], "diameter": _round(h["diameter"]),
                                            "depth": _round(h["depth"]), "count": 0, "positions": [], "parts": set()})
            group["count"] += 1
            group["parts"].add(scene.parts[i].id)
            if len(group["positions"]) < 50:
                group["positions"].append({"start": [_round(v) for v in h["start"]],
                                           "axis": [_round(e - s) for s, e in zip(h["start"], h["end"])]})
    listed = sorted(groups.values(), key=lambda g: (g["kind"], -g["diameter"]))
    for g in listed:
        g["parts"] = sorted(g["parts"])[:20]
    return {"holes": sum(g["count"] for g in listed if g["kind"] == "hole"), "groups": listed,
            "note": "diameter and depth of each cylindrical bore; a counterbore or countersink shows as a second, "
                    "wider bore at the same position; positions are the start of the bore in model coordinates"}


def thickness(scene: Scene, request: dict, u: Units) -> dict:
    """Wall or plate thickness: rays from points spread over the surface go inwards until they leave the part."""
    chosen = _chosen(scene, request.get("parts"), "parts", required=True)
    if len(chosen) > 50:
        raise MeasureError("Thickness is measured for up to 50 parts at a time")
    rows = []
    rng = np.random.default_rng(7)
    for i in chosen:
        vertices, faces = scene.mesh(i)
        values, where = _thickness(vertices, faces, rng)
        p = scene.parts[i]
        row = {"id": p.id, "name": p.name, "type": p.type}
        if len(values) == 0:
            row["note"] = "no thickness found (open surface)"
        else:
            row.update(min=u.len(values.min()), typical=u.len(_mode(values)), median=u.len(np.median(values)),
                       max=u.len(values.max()), at_min=u.vec(where[np.argmin(values)]), samples=len(values))
        rows.append(row)
    return {"parts": rows, "note": "'typical' is the most frequent thickness (for walls and plates, their "
                                   "thickness); 'min' is the thinnest point found"}


def _mode(values: np.ndarray) -> float:
    if len(values) < 3:
        return float(np.median(values))
    bins = max(10, min(80, len(values) // 5))
    counts, edges = np.histogram(values, bins=bins)
    k = int(np.argmax(counts))
    inside = values[(values >= edges[k]) & (values <= edges[k + 1])]
    return float(np.median(inside))


def _thickness(vertices: np.ndarray, faces: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    if areas.sum() <= 0:
        return np.zeros(0), np.zeros((0, 3))
    picked = rng.choice(len(faces), size=min(THICKNESS_SAMPLES, len(faces) * 4), p=areas / areas.sum())
    r1, r2 = rng.random(len(picked)), rng.random(len(picked))
    s = np.sqrt(r1)
    t = triangles[picked]
    points = t[:, 0] * (1 - s)[:, None] + t[:, 1] * (s * (1 - r2))[:, None] + t[:, 2] * (s * r2)[:, None]
    normals = cross[picked] / np.maximum(areas[picked], 1e-30)[:, None]
    size = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    eps = size * 1e-6
    values, where = [], []
    for start in range(0, len(points), RAY_CHUNK):
        o, n = points[start:start + RAY_CHUNK], normals[start:start + RAY_CHUNK]
        inward = _first_hit(o - n * eps, -n, triangles, eps)
        outward = _first_hit(o + n * eps, n, triangles, eps)  # meshes with inward-facing triangles
        for k in range(len(o)):
            hit = inward[k] if np.isfinite(inward[k]) else outward[k]
            if np.isfinite(hit):
                values.append(hit + eps)
                where.append(o[k])
    return np.array(values), np.array(where).reshape(-1, 3)


def _first_hit(origins: np.ndarray, directions: np.ndarray, triangles: np.ndarray, eps: float) -> np.ndarray:
    """Distance along each ray to the nearest triangle (Möller-Trumbore), inf where none is hit."""
    v0, e1, e2 = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    p = np.cross(directions[:, None, :], e2[None])
    det = np.einsum("tk,rtk->rt", e1, p)
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = origins[:, None, :] - v0[None]
    a = np.einsum("rtk,rtk->rt", s, p) * inv
    q = np.cross(s, e1[None])
    b = np.einsum("rk,rtk->rt", directions, q) * inv
    d = np.einsum("tk,rtk->rt", e2, q) * inv
    hit = ok & (a >= 0) & (b >= 0) & (a + b <= 1) & (d > eps)
    return np.where(hit, d, np.inf).min(axis=1)


def section(scene: Scene, request: dict, u: Units) -> dict:
    """The cut of the chosen parts with a plane x, y or z = at: the area and outline size of each cut part."""
    import trimesh

    axis = str(request.get("axis", "z")).lower()
    if axis not in ("x", "y", "z"):
        raise MeasureError("A section cuts along the axis x, y or z")
    if request.get("at") is None:
        raise MeasureError("A section needs 'at', the position of the plane along its axis")
    at = float(request["at"]) / u.factor
    normal = np.zeros(3)
    normal["xyz".index(axis)] = 1
    chosen = _chosen(scene, request.get("parts"), "parts")
    k = "xyz".index(axis)
    rows, total = [], 0.0
    for i in chosen:
        lo, hi = scene.bounds([i])
        if not lo[k] <= at <= hi[k]:
            continue
        vertices, faces = scene.mesh(i)
        cut = trimesh.Trimesh(vertices, faces, process=False).section(plane_origin=normal * at, plane_normal=normal)
        if cut is None:
            continue
        planar, transform = cut.to_2D()
        area = float(sum(polygon.area for polygon in planar.polygons_full))
        bounds = cut.bounds
        total += area
        p = scene.parts[i]
        rows.append({"id": p.id, "name": p.name, "type": p.type, "area": _round(area * u.factor ** 2),
                     "outline_size": u.vec(bounds[1] - bounds[0]), "pieces": len(planar.polygons_full),
                     "perimeter": u.len(planar.length)})
    rows.sort(key=lambda r: -r["area"])
    return {"axis": axis, "at": u.len(at), "parts_cut": len(rows), "total_area": _round(total * u.factor ** 2),
            "parts": rows[:MAX_PARTS_LISTED]}


def mass(scene: Scene, request: dict, u: Units) -> dict:
    """Mass from the volume and a density: the given one (kg/m³), else one guessed from the material name."""
    chosen = _chosen(scene, request.get("parts"), "parts")
    given = request.get("density")
    rows, total, missing = [], 0.0, []
    for i in chosen:
        props = _properties(scene, i)
        p = scene.parts[i]
        density, source = (float(given), "given") if given else _density(p.material or p.name, p.material)
        if props["volume"] is None or density is None:
            missing.append(p.id)
            continue
        volume_m3 = props["volume"] if u.length != "file units" else None
        if volume_m3 is None:
            raise MeasureError("Mesh files carry no unit, so their mass cannot be computed")
        kg = volume_m3 * density
        total += kg
        if len(rows) < MAX_PARTS_LISTED:
            rows.append({"id": p.id, "name": p.name, "kg": _round(kg), "density": density, "density_from": source,
                         "volume": _round(props["volume"] * u.factor ** 3)})
    result = {"total_kg": _round(total), "parts": rows}
    if missing:
        result["without_mass"] = missing[:50]
        result["note"] = (f"{len(missing)} parts have no closed surface, no known material or several material "
                          "layers; give a density (kg/m³) to include them")
    return result


def _density(text: str, material: str) -> tuple[float | None, str]:
    """A density for the material (or the part name) from DENSITIES; none for layered materials ("a / b"), whose
    layers weigh differently."""
    if " / " in material:
        return None, ""
    lower = text.lower()
    found = [(lower.find(word), density) for word, density in DENSITIES if word in lower]
    if not found:
        return None, ""
    return float(min(found)[1]), f"material '{text}'"
