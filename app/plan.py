"""Interactive previews of 2D drawings: the lines and fills of a layout as binary glTF, for a viewer that lets people
pick objects, measure and switch layers.

The drawing is rendered with ezdxf's drawing add-on, so it looks like the PDF preview (texts become filled outlines,
blocks, hatches and dimensions are drawn as in CAD). Every top-level entity is one object of the plan; a block
reference stays one object with its attributes. To keep the file and the viewer fast, the glTF holds one node per
layer with a LINES and a TRIANGLES primitive; the custom vertex attribute `_PART` tells which object a vertex belongs
to, and the scene's extras describe the objects (see docs/api.md, "Plan previews").
"""
import json
import struct

import numpy as np
from ezdxf import units
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.backend import Backend
from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration, LineweightPolicy
from ezdxf.math.triangulation import mapbox_earcut_2d
from ezdxf.path import make_polygon_structure, single_paths

MAX_PARTS = 100_000  # objects described one by one; the rest are drawn but grouped per layer
MAX_TEXT = 200
MAX_ATTRIBUTES = 30
FLATTENING = 1e-4  # share of the drawing's size: curves are flattened finer than a pixel at full view
# A plan wider than this in its declared unit almost always has the wrong unit (ezdxf and many exporters write
# metres for drawings in millimetres), so its lengths are shown in drawing units instead of wrong metres.
MAX_PLAUSIBLE_SIZE_M = 10_000

GLTF_FLOAT, GLTF_UNSIGNED_BYTE, GLTF_UNSIGNED_INT = 5126, 5121, 5125
OPAQUE = 255
MODE_LINES, MODE_TRIANGLES = 1, 4


class _Layer:
    def __init__(self):
        self.lines: list[np.ndarray] = []  # (n, 2) points of one path or of separate segments
        self.line_segments: list[np.ndarray] = []  # two point numbers per segment, within its path
        self.line_parts: list[np.ndarray] = []
        self.line_colors: list[tuple] = []  # (colour, count)
        self.fills: list[np.ndarray] = []  # (n, 2) corners of the triangles of one polygon
        self.fill_triangles: list[np.ndarray] = []  # three corner numbers per triangle, within its polygon
        self.fill_parts: list[np.ndarray] = []
        self.fill_colors: list[tuple] = []


class _Collector(Backend):
    """Receives what ezdxf draws and keeps it per layer of the top-level entity, tagged with its object number."""

    def __init__(self, part_of):
        super().__init__()
        self.layers: dict[str, _Layer] = {}
        self.part_of = part_of  # handle -> (object number, layer name)

    def _target(self, properties):
        part, layer = self.part_of(properties.handle, properties.layer)
        return part, self.layers.setdefault(layer, _Layer())

    def set_background(self, color):
        pass

    def draw_point(self, pos, properties):
        pass  # points have no extent; ezdxf draws point styles as lines

    def draw_line(self, start, end, properties):
        self._add_lines(np.array([[start.x, start.y], [end.x, end.y]]), properties)

    def draw_solid_lines(self, lines, properties):
        points = np.array([[p.x, p.y] for line in lines for p in line])
        if len(points):
            self._add_lines(points, properties)

    def draw_path(self, path, properties):
        if len(path):
            points = np.array([[v.x, v.y] for v in path.flattening(distance=self.config.max_flattening_distance)])
            if len(points) > 1:
                self._add_lines(points, properties, np.repeat(np.arange(len(points), dtype=np.uint32), 2)[1:-1])

    def draw_filled_paths(self, paths, properties):
        for polygon in make_polygon_structure(single_paths(paths)):  # a glyph is one path with its holes
            self._fill_polygon(polygon, properties)

    def draw_filled_polygon(self, points, properties):
        vertices = points.vertices()
        if len(vertices) >= 3:
            self._add_fill(mapbox_earcut_2d(vertices), properties)

    def draw_image(self, image_data, properties):
        pass  # raster images stay in the PDF preview

    def clear(self):
        pass

    def _fill_polygon(self, polygon, properties):
        """A polygon structure is [exterior, [hole, island polygon, ...], ...] (see ezdxf.path.make_polygon_structure)."""
        flat = lambda p: list(p.flattening(distance=self.config.max_flattening_distance))  # noqa: E731
        holes = []
        for item in polygon[1:]:
            if isinstance(item, list):
                holes.append(flat(item[0]))
                for island in item[1:]:
                    self._fill_polygon(island if isinstance(island, list) else [island], properties)
            else:
                holes.append(flat(item))
        exterior = flat(polygon[0])
        if len(exterior) >= 3:
            self._add_fill(mapbox_earcut_2d(exterior, [h for h in holes if len(h) >= 3]), properties)

    def _add_lines(self, points: np.ndarray, properties, segments: np.ndarray | None = None):
        """Points two by two, or the `segments` between them: a path shares each point between two segments."""
        part, layer = self._target(properties)
        layer.lines.append(points)
        layer.line_segments.append(np.arange(len(points), dtype=np.uint32) if segments is None else segments)
        layer.line_parts.append(np.full(len(points), part, dtype=np.float32))
        layer.line_colors.append((properties.color, len(points)))

    def _add_fill(self, triangles, properties):
        """Triangles of a polygon share their corners: an index keeps a text's glyphs at a third of the size."""
        if not triangles:
            return
        part, layer = self._target(properties)
        numbers: dict[tuple[float, float], int] = {}
        corners = [numbers.setdefault((v.x, v.y), len(numbers)) for triangle in triangles for v in triangle]
        layer.fills.append(np.array(list(numbers), dtype=np.float64))
        layer.fill_triangles.append(np.array(corners, dtype=np.uint32))
        layer.fill_parts.append(np.full(len(numbers), part, dtype=np.float32))
        layer.fill_colors.append((properties.color, len(numbers)))


def write_plan(doc, layout, out: str) -> list[str]:
    """Writes the plan preview of `layout` (model space or a paper space layout of `doc`) to `out` as GLB."""
    warnings: list[str] = []
    parts: list[dict] = []
    number: dict[str, int] = {}
    rest: dict[str, int] = {}  # layer -> object number of everything past MAX_PARTS

    def part_of(handle: str, fallback_layer: str) -> tuple[int, str]:
        if handle in number:
            return number[handle], parts[number[handle]]["layer"]
        entity = doc.entitydb.get(handle) if handle else None
        layer = entity.dxf.get("layer", fallback_layer) if entity is not None else fallback_layer
        if entity is None or len(parts) >= MAX_PARTS:
            if layer not in rest:
                rest[layer] = len(parts)
                parts.append({"name": layer, "layer": layer, "type": "LAYER"})
            return rest[layer], layer
        number[handle] = len(parts)
        parts.append(_describe(entity, layer))
        return number[handle], layer

    collector = _Collector(part_of)
    config = Configuration(background_policy=BackgroundPolicy.WHITE, lineweight_policy=LineweightPolicy.ABSOLUTE,
                           max_flattening_distance=_flattening(layout))
    Frontend(RenderContext(doc), collector, config).draw_layout(layout, finalize=True)
    if len(parts) > MAX_PARTS:
        warnings.append(f"The plan preview describes the first {MAX_PARTS} objects one by one")
    if not collector.layers:
        raise ValueError("nothing to draw")

    everything = np.concatenate([np.concatenate(layer.lines + layer.fills) for layer in collector.layers.values()
                                 if layer.lines or layer.fills])
    low, high = everything.min(axis=0), everything.max(axis=0)
    unit, scale = _unit(doc, float((high - low).max()), warnings)
    origin = (low + high) / 2  # large site coordinates would lose precision in 32-bit floats
    extras = {"plan": {"unit": unit, "origin": [float(v) * scale for v in origin], "layout": layout.name,
                       "parts": parts}}
    _write_glb(collector.layers, origin, scale, extras, out)
    return warnings


def _describe(entity, layer: str) -> dict:
    kind = entity.dxftype()
    part = {"name": kind.title(), "layer": layer, "type": kind}
    if kind == "INSERT":
        part["name"] = part["block"] = entity.dxf.name
        attributes = {a.dxf.tag: a.dxf.text.strip()[:MAX_TEXT] for a in entity.attribs if a.dxf.text.strip()}
        if attributes:
            part["attributes"] = dict(list(attributes.items())[:MAX_ATTRIBUTES])
    elif kind in ("TEXT", "ATTRIB"):
        part["text"] = entity.dxf.text.strip()[:MAX_TEXT]
    elif kind == "MTEXT":
        part["text"] = entity.plain_text().strip()[:MAX_TEXT]
    elif kind == "DIMENSION":
        measured = entity.dxf.get("text", "")
        value = entity.get_measurement() if hasattr(entity, "get_measurement") else None
        if measured not in ("", "<>"):
            part["text"] = measured.replace("<>", f"{value:.6g}" if isinstance(value, float) else "")[:MAX_TEXT]
        elif isinstance(value, float):
            part["text"] = f"{value:.6g}"
    if part.get("text"):
        part["name"] = part["text"].splitlines()[0][:80] or part["name"]
    return part


def _unit(doc, size: float, warnings: list[str]) -> tuple[str, float]:
    """The plan is in metres when the drawing names a plausible unit, else in drawing units."""
    code = doc.header.get("$INSUNITS", 0)
    if not code:
        return "", 1.0
    try:
        scale = units.conversion_factor(code, units.M)
    except Exception:  # an unknown unit code
        return "", 1.0
    if size * scale > MAX_PLAUSIBLE_SIZE_M:
        warnings.append(f"The drawing's unit ({units.decode(code)}) makes it {size * scale / 1000:.0f} km wide; "
                        "the plan preview shows lengths in drawing units")
        return "", 1.0
    return "m", scale


def _flattening(layout) -> float:
    from ezdxf import bbox

    extents = bbox.extents(layout, fast=True)
    if not extents.has_data:
        return 0.01
    return max(float(max(extents.size.x, extents.size.y)) * FLATTENING, 1e-6)


def _rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    rgb = int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    # White would vanish on the white paper; CAD draws it black there (ezdxf leaves it white on undefined layers)
    return (0, 0, 0) if rgb == (255, 255, 255) else rgb


def _colors(spans: list[tuple]) -> np.ndarray:
    """RGBA: vertex attributes are aligned to 4 bytes in glTF."""
    return np.concatenate([np.tile(np.array((*_rgb(color), OPAQUE), dtype=np.uint8), (count, 1)) for color, count in spans])


def _write_glb(layers: dict[str, _Layer], origin, scale: float, extras: dict, out: str) -> None:
    """Plan (x, y) becomes glTF (x, 0, -y): Y is up, so a viewer looking down sees north at the top."""
    blobs: list[bytes] = []
    views, accessors, meshes, nodes = [], [], [], []

    def add(array: np.ndarray, component: int, kind: str, normalized: bool = False, bounds: bool = False) -> int:
        data = np.ascontiguousarray(array).tobytes()
        offset = sum(len(b) for b in blobs)
        blobs.append(data + b"\0" * (-len(data) % 4))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
        accessor = {"bufferView": len(views) - 1, "componentType": component, "count": len(array), "type": kind}
        if normalized:
            accessor["normalized"] = True
        if bounds:
            accessor["min"] = array.min(axis=0).tolist()
            accessor["max"] = array.max(axis=0).tolist()
        accessors.append(accessor)
        return len(accessors) - 1

    def primitive(points: list[np.ndarray], part_ids: list[np.ndarray], colors: list[tuple], mode: int,
                  elements: list[np.ndarray]) -> dict:
        flat = (np.concatenate(points) - origin) * scale
        positions = np.zeros((len(flat), 3), dtype=np.float32)
        positions[:, 0], positions[:, 2] = flat[:, 0], -flat[:, 1]
        result = {"mode": mode, "attributes": {
            "POSITION": add(positions, GLTF_FLOAT, "VEC3", bounds=True),
            "COLOR_0": add(_colors(colors), GLTF_UNSIGNED_BYTE, "VEC4", normalized=True),
            "_PART": add(np.concatenate(part_ids).astype(np.float32), GLTF_FLOAT, "SCALAR"),
        }}
        offsets = np.cumsum([0] + [len(p) for p in points[:-1]])
        result["indices"] = add(np.concatenate([e + o for e, o in zip(elements, offsets)]).astype(np.uint32),
                                GLTF_UNSIGNED_INT, "SCALAR")
        return result

    for name, layer in layers.items():
        primitives = []
        if layer.fills:  # first, so lines are drawn over fills
            primitives.append(primitive(layer.fills, layer.fill_parts, layer.fill_colors, MODE_TRIANGLES,
                                        layer.fill_triangles))
        if layer.lines:
            primitives.append(primitive(layer.lines, layer.line_parts, layer.line_colors, MODE_LINES,
                                        layer.line_segments))
        meshes.append({"name": name, "primitives": primitives})
        nodes.append({"name": name, "mesh": len(meshes) - 1, "extras": {"layer": name}})

    binary = b"".join(blobs)
    document = {
        "asset": {"version": "2.0", "generator": "cad-ingest"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes))), "extras": extras}],
        "nodes": nodes, "meshes": meshes, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(out, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(binary)))
        f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)
