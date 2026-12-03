"""Views of an inspection model as PNG images: orthographic, shaded, with outlines, rendered off-screen with OpenGL
(Mesa's llvmpipe through EGL, no display or GPU needed). Chosen parts can be highlighted (the rest is drawn faintly,
so that hidden parts show through), parts can be hidden or shown alone, and a section plane or the floor plan of a
storey cuts the model open. Numbered markers name the highlighted parts; a scale bar and the axes make the image
measurable."""
import io
import math
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .scene import Scene
from .select import select

SUPERSAMPLE = 2
WIDTH, HEIGHT = 1400, 1000
MAX_SIDE = 2000
MARGIN = 0.06
FOCUS_MARGIN = 0.35  # around highlighted parts, so that their surroundings show
ACCENT = (0.91, 0.35, 0.05)  # highlighted parts
ACCENT_2 = (0.10, 0.45, 0.85)  # second group, such as the other side of a clash
CUT = (0.25, 0.25, 0.27)  # cut faces of a section
GHOST_ALPHA = 0.22
EDGE = np.array([38, 38, 42], dtype=np.float32)
CREASE_COS = math.cos(math.radians(35))
PLAN_CUT_HEIGHT = 1.2  # m above the storey: where floor plans are cut, as in architectural drawings
PLAN_BELOW = 0.3  # m below the storey that a floor plan still shows (the slab), not the storeys underneath
MAX_LABELS = 40  # numbered markers when labels are asked for
DEFAULT_LABELS = 15  # numbered markers by default; more highlighted parts are left unnumbered
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
# From where the camera looks, Z up: "front" looks from -Y towards +Y, "right" from +X, "top" from above.
DIRECTIONS = {
    "front": (0, -1, 0), "back": (0, 1, 0), "left": (-1, 0, 0), "right": (1, 0, 0), "top": (0, 0, 1),
    "bottom": (0, 0, -1), "iso": (1, -1, 0.8), "iso_front_left": (-1, -1, 0.8), "iso_back_right": (1, 1, 0.8),
    "iso_back_left": (-1, 1, 0.8), "plan": (0, 0, 1),
}


class ViewError(ValueError):
    """A view that cannot be drawn as asked (unknown storey, nothing left to show, ...)."""


@dataclass
class View:
    direction: str | list = "iso"
    highlight: list | None = None
    highlight_2: list | None = None
    show_only: list | None = None
    hide: list | None = None
    section: dict | None = None  # {"axis": "x"|"y"|"z", "at": in the model's unit, "keep": "below"|"above"}
    storey: str | None = None  # with direction "plan": the floor plan of this storey
    cut_height: float = PLAN_CUT_HEIGHT
    focus: bool = True  # with a highlight: frame the highlighted parts rather than the whole model
    labels: bool | None = None  # numbered markers: None numbers up to DEFAULT_LABELS highlighted parts
    width: int = WIDTH
    height: int = HEIGHT


@dataclass
class Rendered:
    png: bytes
    legend: list[dict] = field(default_factory=list)  # numbered markers: {"n", "id", "name", "type", "visible"}
    shown: int = 0  # parts drawn
    notes: list[str] = field(default_factory=list)
    scale: dict = field(default_factory=dict)  # metres per pixel and the scale bar


def render(scene: Scene, view: View) -> Rendered:
    width, height = min(max(view.width, 200), MAX_SIDE), min(max(view.height, 200), MAX_SIDE)
    notes: list[str] = []
    direction = _direction(view.direction)
    clips, cut = _clips(scene, view, direction)
    visible, primary, secondary = _parts(scene, view, notes)
    ghost = [i for i in visible if i not in primary and i not in secondary] if (primary or secondary) else []
    solid = sorted(set(primary) | set(secondary)) if (primary or secondary) else visible
    frame = sorted(set(primary) | set(secondary)) if (primary or secondary) and view.focus else visible
    margin = FOCUS_MARGIN if frame is not visible else MARGIN
    marked = bool(primary or secondary)
    # A floor plan cuts at 1.2 m, but what is highlighted shows also above that (ducts, beams), as in a drawing
    solid_clips = clips[1:] if marked and view.direction == "plan" else clips
    camera = _camera(scene, frame, direction, width, height, solid_clips if frame is not visible else clips, margin)
    colors = _colors(scene, primary, secondary, plan=view.direction == "plan" or bool(view.section))
    gl = _Renderer(width * SUPERSAMPLE, height * SUPERSAMPLE)
    try:
        base, ids, _ = gl.draw(scene, solid, colors, camera, solid_clips, cut, cut_tint=marked)
        image = base.copy()
        if ghost:
            ghost_rgb, ghost_ids, _ = gl.draw(scene, ghost, colors, camera, clips, cut)
            image = _xray(ghost_rgb, ghost_ids, base, ids)
    finally:
        gl.release()
    picture = Image.fromarray(image.astype(np.uint8)).resize((width, height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(picture)
    legend = []
    highlighted = sorted(set(primary) | set(secondary))
    limit = MAX_LABELS if view.labels else DEFAULT_LABELS
    if view.labels or (view.labels is None and len(highlighted) <= DEFAULT_LABELS):
        legend = _markers(draw, scene, highlighted[:limit], ids, camera)
        if len(highlighted) > limit:
            notes.append(f"Only the first {limit} of {len(highlighted)} highlighted parts are numbered")
    elif view.labels is None and highlighted:
        notes.append(f"{len(highlighted)} parts are highlighted; numbers are shown for up to {DEFAULT_LABELS} "
                     "(labels: true numbers up to 40)")
    if view.direction == "plan":
        _space_names(draw, scene, view, camera, clips)
    scale = _scale_bar(draw, camera, width, height)
    _axes(draw, camera, width, height)
    out = io.BytesIO()
    picture.save(out, format="PNG", optimize=True)
    return Rendered(out.getvalue(), legend, len(solid) + len(ghost), notes, scale)


# --- what to draw --------------------------------------------------------------------------------------------------

def _direction(value) -> np.ndarray:
    if isinstance(value, str):
        if value not in DIRECTIONS:
            raise ViewError(f"Unknown view '{value}' (known: {', '.join(DIRECTIONS)})")
        vector = np.array(DIRECTIONS[value], dtype=float)
    else:
        vector = np.array(value, dtype=float).reshape(3)
    if not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-9:
        raise ViewError("The view direction must be a vector of three numbers that is not zero")
    return vector / np.linalg.norm(vector)


def _parts(scene: Scene, view: View, notes: list[str]) -> tuple[list[int], list[int], list[int]]:
    primary = _chosen(scene, view.highlight, notes, "highlight")
    secondary = [i for i in _chosen(scene, view.highlight_2, notes, "highlight_2") if i not in set(primary)]
    if view.show_only is not None:
        visible = set(_chosen(scene, view.show_only, notes, "show_only"))
    else:
        visible = {i for i, p in enumerate(scene.parts) if not p.hidden}
    visible -= set(_chosen(scene, view.hide, notes, "hide"))
    visible |= set(primary) | set(secondary)
    if view.direction == "plan" and view.storey is not None:
        pass  # the clip planes decide what a floor plan shows
    if not visible:
        raise ViewError("No part is left to show")
    return sorted(visible), primary, secondary


def _chosen(scene: Scene, selectors, notes: list[str], what: str) -> list[int]:
    if not selectors:
        return []
    selection = select(scene, list(selectors))
    if selection.unmatched:
        notes.append(f"{what}: nothing matches {', '.join(repr(s) for s in selection.unmatched)}")
    return selection.indices


def _clips(scene: Scene, view: View, direction: np.ndarray) -> tuple[list[np.ndarray], bool]:
    """Clip planes as (a, b, c, d): a point p is cut away where a*x + b*y + c*z + d > 0."""
    if view.direction == "plan":
        storeys = scene.info.get("storeys") or []
        if view.storey is None:
            if not storeys:
                raise ViewError("A floor plan needs a building model with storeys")
            raise ViewError("A floor plan needs the storey: " + ", ".join(s["name"] for s in storeys))
        storey = _storey(storeys, view.storey)
        floor = storey["elevation"]
        return [np.array([0, 0, 1, -(floor + view.cut_height)]), np.array([0, 0, -1, floor - PLAN_BELOW])], True
    if view.section:
        axis = str(view.section.get("axis", "z")).lower()
        if axis not in "xyz" or len(axis) != 1:
            raise ViewError("A section cuts along the axis x, y or z")
        normal = np.zeros(3)
        normal["xyz".index(axis)] = 1.0
        if view.section.get("keep", "below") == "above":
            normal = -normal
        at = float(view.section.get("at", 0.0)) / (1000.0 if scene.info.get("kind") == "cad" else 1.0)  # model unit
        return [np.array([*normal, -at if normal.sum() > 0 else at])], True
    return [], False


def _storey(storeys: list[dict], name: str) -> dict:
    for storey in storeys:
        if storey["name"].lower() == name.lower():
            return storey
    matches = [s for s in storeys if name.lower() in s["name"].lower()]
    if len(matches) == 1:
        return matches[0]
    raise ViewError(f"Unknown storey '{name}' (storeys: {', '.join(s['name'] for s in storeys)})")


def _colors(scene: Scene, primary: list[int], secondary: list[int], plan: bool) -> np.ndarray:
    colors = np.array([p.color for p in scene.parts], dtype=np.float32).reshape(-1, 3)
    if plan:  # like a drawing: what is cut is dark, everything seen beyond it light
        colors[:] = (0.96, 0.96, 0.96)
    if primary or secondary:
        colors[:] = (0.78, 0.78, 0.80)
        colors[primary] = ACCENT
        colors[secondary] = ACCENT_2
    else:  # very light model colours (white walls) would lose their outlines against the white background
        colors = np.minimum(colors, 0.9)
    return colors


def _origin(scene: Scene) -> np.ndarray:
    """The middle of the model: coordinates are taken relative to it before they become 32-bit floats, as building
    models often sit far from their origin."""
    return scene.vertices.min(axis=0) / 2 + scene.vertices.max(axis=0) / 2


# --- camera --------------------------------------------------------------------------------------------------------

@dataclass
class Camera:
    center: np.ndarray
    right: np.ndarray
    up: np.ndarray
    toward_eye: np.ndarray
    half_width: float
    half_height: float
    depth_center: float
    half_depth: float
    pixels: tuple[int, int]

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[0, :3], m[1, :3], m[2, :3] = self.right / self.half_width, self.up / self.half_height, \
            -self.toward_eye / self.half_depth
        m[0, 3] = -float(self.center @ self.right) / self.half_width
        m[1, 3] = -float(self.center @ self.up) / self.half_height
        m[2, 3] = self.depth_center / self.half_depth
        return m

    def to_pixels(self, points: np.ndarray) -> np.ndarray:
        """Model points (metres, relative to the scene centre) to image pixels of the final image."""
        x = (points - self.center) @ self.right / self.half_width
        y = (points - self.center) @ self.up / self.half_height
        w, h = self.pixels
        return np.stack([(x + 1) / 2 * w, (1 - y) / 2 * h], axis=-1)

    def metres_per_pixel(self) -> float:
        return 2 * self.half_width / self.pixels[0]


def _camera(scene: Scene, frame: list[int], direction: np.ndarray, width: int, height: int,
            clips: list[np.ndarray], margin: float) -> Camera:
    up_hint = np.array([0, 1.0, 0]) if abs(direction[2]) > 0.99 else np.array([0, 0, 1.0])
    right = np.cross(up_hint, direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    origin = _origin(scene)
    points = _frame_points(scene, frame, clips) - origin
    if len(points) == 0:
        raise ViewError("Nothing is left to show after the cut")
    x, y, z = points @ right, points @ up, points @ direction
    half_width = max((x.max() - x.min()) / 2, 1e-6) * (1 + 2 * margin)
    half_height = max((y.max() - y.min()) / 2, 1e-6) * (1 + 2 * margin)
    half_width, half_height = max(half_width, half_height * width / height), max(half_height, half_width * height / width)
    center = right * (x.max() + x.min()) / 2 + up * (y.max() + y.min()) / 2
    every = scene.vertices - origin  # depth range of the whole scene: ghosted parts in front must not be cut off
    depth = every @ direction
    return Camera(center, right, up, direction, half_width, half_height, float((depth.max() + depth.min()) / 2),
                  float(max((depth.max() - depth.min()) / 2, 1e-6) * 1.05), (width, height))


def _frame_points(scene: Scene, frame: list[int], clips: list[np.ndarray]) -> np.ndarray:
    faces = np.concatenate([scene.faces[scene.part_faces[i]:scene.part_faces[i + 1]] for i in frame])
    points = scene.vertices[np.unique(faces)]
    for plane in clips:
        points = points[points @ plane[:3] + plane[3] <= 1e-9]
    return points


# --- OpenGL --------------------------------------------------------------------------------------------------------

VERTEX = """
#version 330
uniform mat4 mvp;
in vec3 in_position;
in vec3 in_normal;
in vec3 in_color;
in int in_id;
out vec3 v_world;
out vec3 v_normal;
out vec3 v_color;
flat out int v_id;
void main() {
    gl_Position = mvp * vec4(in_position, 1.0);
    v_world = in_position;
    v_normal = in_normal;
    v_color = in_color;
    v_id = in_id;
}
"""
FRAGMENT = """
#version 330
uniform vec4 clip1;
uniform vec4 clip2;
uniform int cut;
uniform vec3 toward_eye;
uniform vec3 light1;
uniform vec3 light2;
uniform vec3 cut_color;
uniform int cut_tint;
in vec3 v_world;
in vec3 v_normal;
in vec3 v_color;
flat in int v_id;
layout(location = 0) out vec4 out_color;
layout(location = 1) out int out_id;
layout(location = 2) out vec4 out_normal;
void main() {
    vec4 p = vec4(v_world, 1.0);
    if (dot(p, clip1) > 0.0 || dot(p, clip2) > 0.0) discard;
    out_id = v_id;
    if (cut == 1 && !gl_FrontFacing) {
        out_color = cut_tint == 1 ? vec4(v_color * 0.72, 1.0) : vec4(cut_color, 1.0);
        out_normal = vec4(toward_eye * 0.5 + 0.5, 1.0);
        return;
    }
    vec3 n = normalize(v_normal);
    if (dot(n, toward_eye) < 0.0) n = -n;
    float light = 0.42 + 0.45 * max(dot(n, light1), 0.0) + 0.18 * max(dot(n, light2), 0.0);
    out_color = vec4(min(v_color * light, vec3(1.0)), 1.0);
    out_normal = vec4(n * 0.5 + 0.5, 1.0);
}
"""


class _Renderer:
    def __init__(self, width: int, height: int):
        import moderngl

        os.environ.setdefault("EGL_PLATFORM", "surfaceless")
        self.ctx = moderngl.create_standalone_context(backend="egl", libegl="libEGL.so.1", libgl="libGL.so.1")
        self.size = (width, height)
        self.program = self.ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.color = self.ctx.texture(self.size, 4)
        self.ids = self.ctx.texture(self.size, 1, dtype="i4")
        self.normals = self.ctx.texture(self.size, 4)
        self.depth = self.ctx.depth_texture(self.size)
        self.fbo = self.ctx.framebuffer([self.color, self.ids, self.normals], self.depth)

    def release(self) -> None:
        self.ctx.release()

    def draw(self, scene: Scene, parts: list[int], colors: np.ndarray, camera: Camera, clips: list[np.ndarray],
             cut: bool, cut_tint: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Colour (h, w, 3), part index + 1 per pixel (0: background) and normals of the given parts. With cut_tint,
        cut faces keep a darker shade of the part's colour instead of the common colour of cuts."""
        import moderngl

        origin = _origin(scene)
        faces = np.concatenate([scene.faces[scene.part_faces[i]:scene.part_faces[i + 1]] for i in parts])
        owners = np.concatenate([np.full(scene.part_faces[i + 1] - scene.part_faces[i], i, dtype=np.int32)
                                 for i in parts])
        triangles = (scene.vertices[faces] - origin).astype(np.float32)  # (m, 3, 3), unshared: flat shading
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        n = len(faces)
        data = np.empty(n * 3, dtype=[("p", "f4", 3), ("n", "f4", 3), ("c", "f4", 3), ("i", "i4")])
        data["p"] = triangles.reshape(-1, 3)
        data["n"] = np.repeat(normals, 3, axis=0)
        data["c"] = np.repeat(colors[owners], 3, axis=0)
        data["i"] = np.repeat(owners + 1, 3)
        buffer = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(self.program, [(buffer, "3f 3f 3f i", "in_position", "in_normal", "in_color",
                                                    "in_id")])
        program = self.program
        program["mvp"].write(camera.matrix().T.astype("f4").tobytes())
        shifted = [np.array([*c[:3], c[3] + np.dot(c[:3], origin)]) for c in clips]  # planes in centred coordinates
        planes = shifted + [np.array([0.0, 0, 0, -1])] * (2 - len(shifted))
        program["clip1"].value = tuple(planes[0])
        program["clip2"].value = tuple(planes[1])
        program["cut"].value = 1 if cut else 0
        program["toward_eye"].value = tuple(camera.toward_eye)
        light1 = camera.toward_eye * 0.6 + camera.up * 0.6 - camera.right * 0.5
        light2 = camera.toward_eye * 0.5 - camera.up * 0.3 + camera.right * 0.8
        program["light1"].value = tuple(light1 / np.linalg.norm(light1))
        program["light2"].value = tuple(light2 / np.linalg.norm(light2))
        program["cut_color"].value = CUT
        program["cut_tint"].value = 1 if cut_tint else 0
        self.fbo.use()
        self.ctx.viewport = (0, 0, *self.size)
        self.fbo.clear(1.0, 1.0, 1.0, 1.0, depth=1.0)
        self.ids.write(np.zeros(self.size[::-1], dtype=np.int32).tobytes())
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        vao.render(moderngl.TRIANGLES)
        w, h = self.size
        rgb = np.frombuffer(self.fbo.read(components=3, attachment=0), dtype=np.uint8).reshape(h, w, 3)[::-1]
        ids = np.frombuffer(self.ids.read(), dtype=np.int32).reshape(h, w)[::-1]
        normals = np.frombuffer(self.normals.read(), dtype=np.uint8).reshape(h, w, 4)[::-1, :, :3]
        depth = np.frombuffer(self.depth.read(), dtype=np.float32).reshape(h, w)[::-1]
        vao.release()
        buffer.release()
        return _outlined(rgb.astype(np.float32), ids, normals, depth), ids.copy(), normals


def _outlined(rgb: np.ndarray, ids: np.ndarray, normals: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Draws outlines where the part changes, the depth jumps or the surface bends sharply (screen-space edges)."""
    n = normals.astype(np.float32) / 127.5 - 1
    edge = np.zeros(ids.shape, dtype=bool)
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        change = ids[a] != ids[b]
        change |= np.abs(depth[a] - depth[b]) > 0.004
        both = (ids[a] > 0) & (ids[b] > 0)
        change |= both & ((n[a] * n[b]).sum(axis=-1) < CREASE_COS)
        edge[a] |= change
        edge[b] |= change
    edge &= (ids > 0) | ndimage.binary_dilation(ids > 0)
    out = rgb.copy()
    out[edge] = EDGE
    return out


def _xray(ghost: np.ndarray, ghost_ids: np.ndarray, solid: np.ndarray, solid_ids: np.ndarray) -> np.ndarray:
    """The highlighted parts over the faint rest of the model, so that they show through walls and casings."""
    white = np.full_like(ghost, 255.0)
    out = white * (1 - GHOST_ALPHA) + ghost * GHOST_ALPHA
    out = np.where((ghost_ids > 0)[..., None], out, white)
    out = np.where(np.all(ghost == EDGE, axis=-1)[..., None], white * 0.55 + EDGE * 0.45, out)
    return np.where((solid_ids > 0)[..., None], solid, out)


# --- overlays ------------------------------------------------------------------------------------------------------

def _font(size: int, bold: bool = False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def _markers(draw: ImageDraw.ImageDraw, scene: Scene, parts: list[int], ids: np.ndarray, camera: Camera) -> list[dict]:
    """A numbered marker on each highlighted part that can be seen, at the point of its visible area farthest from
    its outline. Parts cut away by a section or floor plan get no number."""
    font = _font(15, bold=True)
    legend, placed, n = [], [], 0
    for i in parts:
        p = scene.parts[i]
        mask = ids == i + 1
        if not mask.any():
            legend.append({"n": None, "id": p.id, "name": p.name, "type": p.type, "visible": False})
            continue
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        crop = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        distance = ndimage.distance_transform_edt(np.pad(crop, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(np.argmax(distance), distance.shape)
        point = np.array([x + cols[0], y + rows[0]], dtype=float) / SUPERSAMPLE
        for other in placed:  # keep markers of neighbouring parts apart
            if np.linalg.norm(point - other) < 22:
                point = point + np.array([20.0, -16.0])
        placed.append(point)
        n += 1
        _marker(draw, point, str(n), font)
        legend.append({"n": n, "id": p.id, "name": p.name, "type": p.type, "visible": True})
    return legend


def _marker(draw: ImageDraw.ImageDraw, point: np.ndarray, text: str, font) -> None:
    x, y = float(point[0]), float(point[1])
    w = draw.textlength(text, font=font)
    r = max(11, w / 2 + 6)
    draw.ellipse((x - r, y - 11, x + r, y + 11), fill=(255, 255, 255), outline=(30, 30, 30), width=2)
    draw.text((x, y), text, fill=(20, 20, 20), font=font, anchor="mm")


def _space_names(draw: ImageDraw.ImageDraw, scene: Scene, view: View, camera: Camera, clips) -> None:
    """Room names in a floor plan, at the middle of each room of the storey. Large rooms come first, and a name that
    would overlap one already written is left out, so that small rooms in a large plan do not blur into each other."""
    storey = _storey(scene.info.get("storeys") or [], view.storey)["name"]
    font = _font(12)
    origin = _origin(scene)
    rooms = []
    for i, p in enumerate(scene.parts):
        if p.type != "IfcSpace" or p.storey != storey or not p.name:
            continue
        lo, hi = scene.bounds([i])
        rooms.append(((hi[0] - lo[0]) * (hi[1] - lo[1]), p.name, (lo + hi) / 2))
    taken: list[tuple[float, float, float, float]] = []
    for _, name, middle in sorted(rooms, key=lambda room: -room[0]):
        x, y = camera.to_pixels((middle - origin)[None])[0]
        box = draw.textbbox((x, y), name, font=font, anchor="mm", stroke_width=3)
        if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in taken):
            continue
        taken.append(box)
        draw.text((x, y), name, fill=(70, 70, 75), font=font, anchor="mm", stroke_width=3,
                  stroke_fill=(255, 255, 255))


def _scale_bar(draw: ImageDraw.ImageDraw, camera: Camera, width: int, height: int) -> dict:
    per_pixel = camera.metres_per_pixel()
    target = per_pixel * width * 0.18
    exponent = math.floor(math.log10(target))
    length = max(m * 10 ** exponent for m in (1, 2, 5) if m * 10 ** exponent <= target)
    pixels = length / per_pixel
    x0, y0 = 24, height - 28
    draw.rectangle((x0, y0 - 4, x0 + pixels, y0), fill=(30, 30, 30))
    draw.rectangle((x0 + pixels / 2, y0 - 4, x0 + pixels, y0), fill=(255, 255, 255), outline=(30, 30, 30))
    label = _length(length)
    draw.text((x0, y0 - 10), "0", fill=(30, 30, 30), font=_font(13), anchor="lb")
    draw.text((x0 + pixels, y0 - 10), label, fill=(30, 30, 30), font=_font(13), anchor="mb")
    return {"metres_per_pixel": round(per_pixel, 6), "bar": label}


def _length(metres: float) -> str:
    if metres >= 1:
        return f"{metres:g} m"
    return f"{metres * 1000:g} mm"


def _axes(draw: ImageDraw.ImageDraw, camera: Camera, width: int, height: int) -> None:
    origin = np.array([width - 52.0, height - 52.0])
    font = _font(13, bold=True)
    for axis, color in zip(np.eye(3), ((200, 40, 40), (40, 150, 40), (40, 80, 200))):
        v = np.array([axis @ camera.right, -(axis @ camera.up)])
        if np.linalg.norm(v) < 0.15:  # pointing at the viewer: shown as a dot
            draw.ellipse((*(origin - 3), *(origin + 3)), fill=color)
            continue
        end = origin + v * 30
        draw.line((*origin, *end), fill=color, width=3)
        draw.text(tuple(origin + v * 42), "XYZ"[int(np.argmax(axis))], fill=color, font=font, anchor="mm")
