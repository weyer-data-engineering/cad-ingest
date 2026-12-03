"""The inspection model of a 3D file: its parts as triangle meshes in metres with Z up, each with a stable id, a
name, a type and where it sits (assembly path or storey). It is built once per file (build.py) and kept on disk
(cache.py), so views and measurements do not read the CAD file again."""
import json
from dataclasses import asdict, dataclass, field

import numpy as np

# Bumped whenever the content changes, so that models built by an older version are built again.
FORMAT = 1
GREY = (0.72, 0.72, 0.72)


@dataclass
class Part:
    id: str  # IFC GlobalId; for other formats "P" and the number of the part in reading order
    name: str
    type: str  # IFC class such as IfcWall; "part" for CAD parts, "mesh" for mesh objects
    path: str = ""  # assembly path ("Modul M-301 / Pumpe P-301A") or the IFC storey
    storey: str = ""
    material: str = ""
    color: tuple = GREY
    opacity: float = 1.0
    file: int = 0  # index of the model file in a combined scene
    hidden: bool = False  # drawn only when asked for, such as IFC spaces that would cover everything else
    holes: list = field(default_factory=list)  # B-rep only: cylindrical holes, see build._holes


@dataclass
class Scene:
    parts: list[Part]
    vertices: np.ndarray  # (n, 3) float64, metres
    faces: np.ndarray  # (m, 3) int32, indices into vertices
    part_faces: np.ndarray  # (len(parts) + 1,) int64: faces of part i are faces[part_faces[i]:part_faces[i + 1]]
    info: dict = field(default_factory=dict)  # files, unit, storeys, ...

    @classmethod
    def from_meshes(cls, parts: list[Part], meshes: list[tuple[np.ndarray, np.ndarray]], info: dict) -> "Scene":
        """One scene from a mesh (vertices in metres, faces) per part; parts without triangles are left out."""
        kept, vertices, faces, offsets, base = [], [], [], [0], 0
        for part, (v, f) in zip(parts, meshes):
            if len(f) == 0:
                continue
            kept.append(part)
            vertices.append(np.asarray(v, dtype=np.float64).reshape(-1, 3))
            faces.append(np.asarray(f, dtype=np.int64).reshape(-1, 3) + base)
            base += len(vertices[-1])
            offsets.append(offsets[-1] + len(faces[-1]))
        if not kept:
            return cls([], np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros(1, np.int64), info)
        return cls(kept, np.concatenate(vertices), np.concatenate(faces).astype(np.int32),
                   np.array(offsets, dtype=np.int64), info)

    def mesh(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Vertices and faces (indices into the returned vertices) of part i."""
        faces = self.faces[self.part_faces[i]:self.part_faces[i + 1]]
        used, inverse = np.unique(faces, return_inverse=True)
        return self.vertices[used], inverse.reshape(-1, 3).astype(np.int32)

    def part_of_face(self) -> np.ndarray:
        """The part index of every face."""
        return np.repeat(np.arange(len(self.parts), dtype=np.int32), np.diff(self.part_faces))

    def bounds(self, indices=None) -> np.ndarray:
        """(2, 3) lower and upper corner of the given parts (all if None), in metres."""
        if indices is None:
            used = self.vertices
        else:
            faces = np.concatenate([self.faces[self.part_faces[i]:self.part_faces[i + 1]] for i in indices]) \
                if len(indices) else np.zeros((0, 3), np.int32)
            used = self.vertices[np.unique(faces)]
        if len(used) == 0:
            return np.zeros((2, 3))
        return np.array([used.min(axis=0), used.max(axis=0)])

    def save(self, path: str) -> None:
        meta = {"format": FORMAT, "info": self.info, "parts": [asdict(p) for p in self.parts]}
        with open(path, "wb") as f:
            np.savez(f, vertices=self.vertices, faces=self.faces, part_faces=self.part_faces,
                     meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))

    @classmethod
    def load(cls, path: str) -> "Scene | None":
        """The saved scene; None if it was written by another FORMAT."""
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["meta"].tobytes())
            if meta.get("format") != FORMAT:
                return None
            parts = [Part(**{**p, "color": tuple(p["color"])}) for p in meta["parts"]]
            return cls(parts, data["vertices"], data["faces"], data["part_faces"], meta["info"])

    @classmethod
    def combine(cls, scenes: list["Scene"], names: list[str]) -> "Scene":
        """Several model files as one scene, such as the architecture and the ventilation of a building. Parts keep
        their ids where these are unique across the files (IFC GlobalIds are); others get the file number in front
        ("2:P14")."""
        if len(scenes) == 1:
            return scenes[0]
        seen: dict[str, int] = {}
        for scene in scenes:
            for p in scene.parts:
                seen[p.id] = seen.get(p.id, 0) + 1
        parts, vertices, faces, offsets, base = [], [], [], [0], 0
        storeys = []
        for n, scene in enumerate(scenes):
            for p in scene.parts:
                parts.append(Part(**{**asdict(p), "file": n, "color": tuple(p.color),
                                     "id": p.id if seen[p.id] == 1 else f"{n + 1}:{p.id}"}))
            vertices.append(scene.vertices)
            faces.append(scene.faces.astype(np.int64) + base)
            offsets.extend(offsets[-1] + scene.part_faces[1:])
            base += len(scene.vertices)
            storeys += [s for s in scene.info.get("storeys", []) if s["name"] not in {t["name"] for t in storeys}]
        info = {"files": names, "kinds": [s.info.get("kind") for s in scenes],
                "storeys": sorted(storeys, key=lambda s: s["elevation"]),
                "kind": scenes[0].info.get("kind"), "unit": scenes[0].info.get("unit")}
        return cls(parts, np.concatenate(vertices), np.concatenate(faces).astype(np.int32),
                   np.array(offsets, dtype=np.int64), info)
