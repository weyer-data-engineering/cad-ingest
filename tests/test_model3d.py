"""Inspection models: building them from each format family, views, measurements, element tables and the cache."""
import base64
import io
import os

import numpy as np
import pytest
from PIL import Image

from app.model3d import build, cache, inspect, render, tables
from app.model3d.measure import MeasureError, measure
from app.model3d.scene import Scene
from app.model3d.select import SelectorError, select


@pytest.fixture(scope="module")
def step(files) -> Scene:
    return build.build("step", str(files["step"]))


@pytest.fixture(scope="module")
def wall(files) -> Scene:
    return build.build("ifc", str(files["ifc"]))


@pytest.fixture(scope="module")
def drilled(tmp_path_factory) -> str:
    """A 40 x 30 x 10 mm plate with a through hole of 6 mm and a blind hole of 4 mm, 5 mm deep."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    plate = BRepPrimAPI_MakeBox(40, 30, 10).Shape()
    through = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 15, -1), gp_Dir(0, 0, 1)), 3, 12).Shape()
    blind = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 15, 5), gp_Dir(0, 0, 1)), 2, 6).Shape()
    shape = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(plate, through).Shape(), blind).Shape()
    path = tmp_path_factory.mktemp("drilled") / "plate.step"
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(str(path))
    return str(path)


def test_step_parts_are_instances_with_stable_ids(step, files):
    assert [p.id for p in step.parts] == ["P1", "P2"]
    assert {p.name for p in step.parts} == {"Box part"} and step.parts[0].path == "Test assembly"
    assert step.parts[0].color == pytest.approx((1, 0, 0))
    assert step.bounds().round(4).tolist() == [[0, 0, 0], [0.06, 0.02, 0.03]]  # metres, the second box at x = 50 mm
    again = build.build("step", str(files["step"]))
    assert [p.id for p in again.parts] == ["P1", "P2"] and np.allclose(again.vertices, step.vertices)


def test_ifc_parts_carry_storey_material_and_globalid(wall, files):
    import ifcopenshell

    guid = ifcopenshell.open(str(files["ifc"])).by_type("IfcWall")[0].GlobalId
    (part,) = wall.parts
    assert (part.id, part.type, part.name, part.material) == (guid, "IfcWall", "Wall North", "Concrete")
    assert part.storey and wall.info["kind"] == "building" and wall.info["storeys"]


def test_mesh_files_become_scenes(files):
    scene = build.build("stl", str(files["stl"]))
    assert len(scene.parts) == 1 and scene.info["unit"] == "file units"


def test_scene_round_trip_and_cache(step, tmp_path):
    key = "file-1:v1"
    assert cache.get(str(tmp_path), key) is None
    built = []
    first, hit = cache.get_or_build(str(tmp_path), key, 100, lambda: built.append(1) or step)
    second, hit_again = cache.get_or_build(str(tmp_path), key, 100, lambda: built.append(1) or step)
    assert (hit, hit_again, built) == (False, True, [1])
    assert [p.id for p in second.parts] == ["P1", "P2"] and np.allclose(second.vertices, step.vertices)
    cache.get_or_build(str(tmp_path), None, 100, lambda: step)  # no key: nothing kept
    assert len(os.listdir(tmp_path)) == 1
    (tmp_path / os.listdir(tmp_path)[0]).write_bytes(b"cut short")
    assert cache.get(str(tmp_path), key) is None and not os.listdir(tmp_path)  # broken entries are dropped


def test_cache_drops_the_oldest_models(step, tmp_path):
    size = None
    for n in range(4):
        cache.put(str(tmp_path), f"k{n}", step, 1)
        size = size or os.path.getsize(tmp_path / os.listdir(tmp_path)[0])
        os.utime(tmp_path / os.listdir(tmp_path)[0], (n, n)) if n == 0 else None
    assert sum(os.path.getsize(tmp_path / f) for f in os.listdir(tmp_path)) <= max(2**20, size)
    assert cache.get(str(tmp_path), "k3") is not None


def test_selectors(step, wall):
    assert select(step, ["P2"]).indices == [1]
    assert select(step, ["box"]).indices == [0, 1]  # part of a name
    assert select(step, ["name:box & id:P1"]).indices == [0]
    assert select(wall, ["IfcWall"]).indices == [0] and select(wall, ["type:IfcDoor"]).unmatched == ["type:IfcDoor"]
    assert select(wall, [f"storey:{wall.parts[0].storey}", "material:concrete"]).indices == [0]
    with pytest.raises(SelectorError):
        select(step, ["colour:red"])


def _png(result) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(result["image"])))


def test_views(step, wall):
    out = inspect.answer(step, [{"type": "view"},
                                {"type": "view", "direction": "front", "highlight": ["P2"], "width": 400,
                                 "height": 300},
                                {"type": "view", "direction": "plan"},
                                {"type": "view", "direction": "top", "section": {"axis": "z", "at": 0.015}}])
    iso, front, plan, cut = out["results"]
    assert _png(iso).size == (1400, 1000) and _png(front).size == (400, 300)
    assert front["legend"] == [{"n": 1, "id": "P2", "name": "Box part", "type": "part", "visible": True}]
    pixels = np.asarray(_png(front).convert("RGB")).reshape(-1, 3).astype(int)
    orange = (pixels[:, 0] > 150) & (pixels[:, 1] < 120) & (pixels[:, 2] < 60)
    assert orange.sum() > 1000  # the highlighted box is drawn in the accent colour
    assert "storeys" in plan["error"] or "storey" in plan["error"]
    assert "error" not in cut and out["model"]["parts"] == 2
    storey = wall.parts[0].storey
    plan = inspect.answer(wall, [{"type": "view", "direction": "plan", "storey": storey}])["results"][0]
    assert "error" not in plan and plan["scale"]["metres_per_pixel"] > 0
    unknown = inspect.answer(wall, [{"type": "view", "direction": "plan", "storey": "Nowhere"}])["results"][0]
    assert "Unknown storey" in unknown["error"]


def test_plan_shows_highlighted_parts_above_the_cut(wall):
    """Ducts and beams run above the 1.2 m cut of a floor plan; when asked about, they are drawn all the same."""
    storey = wall.parts[0].storey
    below = {"type": "view", "direction": "plan", "storey": storey, "cut_height": -0.25}
    plain, marked = inspect.answer(wall, [below, {**below, "highlight": ["IfcWall"]}])["results"]

    def orange(result) -> int:
        pixels = np.asarray(_png(result).convert("RGB")).reshape(-1, 3).astype(int)
        return int(((pixels[:, 0] > 150) & (pixels[:, 1] < 120) & (pixels[:, 2] < 60)).sum())

    assert "Nothing is left" in plain["error"] and orange(marked) > 1000


def test_view_notes_selectors_that_choose_nothing(step):
    result = render.render(step, render.View(highlight=["P1", "Pump"]))
    assert result.notes == ["highlight: nothing matches 'Pump'"]


def test_measurements_of_two_boxes(step):
    assert measure(step, {"measure": "distance", "parts": ["P1"], "to": ["P2"]})["distance"] == pytest.approx(40)
    parts = measure(step, {"measure": "parts", "parts": ["P1"]})
    assert parts["parts"][0]["volume"] == pytest.approx(6000) and parts["parts"][0]["size"] == [10, 20, 30]
    assert measure(step, {"measure": "clashes"})["clashes"] == 0
    near = measure(step, {"measure": "clashes", "clearance": 50})
    assert near["too_close"] == 1 and near["close_list"][0]["distance"] == pytest.approx(40)
    thick = measure(step, {"measure": "thickness", "parts": ["P1"]})["parts"][0]
    assert thick["min"] == pytest.approx(10, abs=0.01)
    cut = measure(step, {"measure": "section", "axis": "z", "at": 15})
    assert cut["parts_cut"] == 2 and cut["total_area"] == pytest.approx(400)
    weight = measure(step, {"measure": "mass", "parts": ["P1"], "density": 7850})
    assert weight["total_kg"] == pytest.approx(6000e-9 * 7850)
    assert measure(step, {"measure": "overview"})["size"] == [60, 20, 30]


def test_clashes_measure_the_overlap(step):
    moved = Scene(step.parts, step.vertices.copy(), step.faces, step.part_faces, step.info)
    second = np.unique(moved.faces[moved.part_faces[1]:])
    moved.vertices[second, 0] -= 0.045  # the second box now starts at x = 5 mm: 5 mm into the first
    result = measure(moved, {"measure": "clashes"})
    (clash,) = result["list"]
    assert clash["depth"] == pytest.approx(5) and clash["overlap_volume"] == pytest.approx(5 * 20 * 30)
    assert measure(moved, {"measure": "clashes", "tolerance": 6})["clashes"] == 0


def test_holes_of_a_plate(drilled):
    scene = build.build("step", drilled)
    result = measure(scene, {"measure": "holes"})
    found = {(g["diameter"], g["depth"]) for g in result["groups"]}
    assert result["holes"] == 2 and found == {(6, 10), (4, 5)}


def test_measure_errors(step, wall):
    with pytest.raises(MeasureError):
        measure(step, {"measure": "distance", "parts": ["P1"]})
    with pytest.raises(MeasureError):
        measure(wall, {"measure": "holes"})
    with pytest.raises(MeasureError):
        measure(step, {"measure": "nonsense"})
    errors = inspect.answer(step, [{"type": "measure", "measure": "section", "axis": "z"}])["results"]
    assert "at" in errors[0]["error"]


def test_tables(files, drilled):
    found, warnings = tables.tables("ifc", str(files["ifc"]))
    by_name = {t["name"]: t for t in found}
    assert warnings == [] and set(by_name) == {"elements", "properties", "storeys"}
    assert by_name["elements"]["rows"][0][1] == "IfcWall"
    assert [r for r in by_name["properties"]["rows"] if r[1:4] == ["Pset_WallCommon", "FireRating", "REI60"]]
    found, _ = tables.tables("step", drilled)
    by_name = {t["name"]: t for t in found}
    assert by_name["parts"]["rows"][0][0] == "P1" and by_name["parts"]["rows"][0][-1] == 2
    assert len(by_name["holes"]["rows"]) == 2
    assert tables.tables("stl", str(files["stl"])) == ([], [])
