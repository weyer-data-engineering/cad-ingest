"""Choosing parts of a scene by selectors such as "type:IfcDoor", "storey:Level 2", "name:P-301A" or a part id.
A list of selectors means any of them; "&" inside one selector means all of its terms ("type:IfcDoor & storey:EG")."""
from dataclasses import dataclass, field

import numpy as np

from .scene import Scene

FIELDS = ("id", "type", "name", "storey", "material", "file", "path")
MAX_SELECTORS = 50


class SelectorError(ValueError):
    """A selector that names a field that does not exist."""


@dataclass
class Selection:
    indices: list[int]
    unmatched: list[str] = field(default_factory=list)  # selectors that chose no part


def select(scene: Scene, selectors: list[str] | None, include_hidden: bool = True) -> Selection:
    """The parts any of the selectors chooses, in scene order; all parts if selectors is None."""
    if selectors is None:
        return Selection([i for i, p in enumerate(scene.parts) if include_hidden or not p.hidden])
    if len(selectors) > MAX_SELECTORS:
        raise SelectorError(f"At most {MAX_SELECTORS} selectors are allowed")
    chosen = np.zeros(len(scene.parts), dtype=bool)
    hidden = np.array([p.hidden for p in scene.parts], dtype=bool)
    unmatched = []
    for selector in selectors:
        match = np.ones(len(scene.parts), dtype=bool)
        terms = [t.strip() for t in selector.split("&") if t.strip()]
        for term in terms:
            match &= _term(scene, term)
        # Spaces and openings come along only when asked for by id or type, or when nothing else matches
        # ("Kitchen" is a room), so that "file:2" or "storey:EG" do not hide everything behind room volumes
        if (match & ~hidden).any() and not any(_names_hidden(scene, t) for t in terms):
            match &= ~hidden
        if not match.any():
            unmatched.append(selector)
        chosen |= match
    return Selection([int(i) for i in np.flatnonzero(chosen)], unmatched)


def _names_hidden(scene: Scene, term: str) -> bool:
    key, sep, value = term.partition(":")
    value = (value if sep else term).strip().lower()
    if sep and key.strip().lower() == "id" or any(p.id.lower() == value for p in scene.parts if p.hidden):
        return True
    return (not sep or key.strip().lower() == "type") and any(p.type.lower().startswith(value)
                                                              for p in scene.parts if p.hidden)


def _term(scene: Scene, term: str) -> np.ndarray:
    key, sep, value = term.partition(":")
    key = key.strip().lower()
    if not sep or key not in FIELDS:
        if sep and key.isalpha() and " " not in key:
            raise SelectorError(f"Unknown selector field '{key}' in '{term}' (known: {', '.join(FIELDS)})")
        return _plain(scene, term.strip())
    value = value.strip().lower()
    parts = scene.parts
    if key == "id":
        return np.array([p.id.lower() == value for p in parts])
    if key == "type":  # IfcWall also chooses IfcWallStandardCase
        return np.array([p.type.lower().startswith(value) for p in parts])
    if key == "storey":
        exact = np.array([p.storey.lower() == value for p in parts])
        return exact if exact.any() else np.array([value in p.storey.lower() for p in parts])
    if key == "file":
        files = [f.lower() for f in scene.info.get("files", [])]
        return np.array([value == str(p.file + 1) or (p.file < len(files) and value in files[p.file])
                         for p in parts])
    attribute = {"name": "name", "material": "material", "path": "path"}[key]
    return np.array([value in getattr(p, attribute).lower() for p in parts])


def _plain(scene: Scene, text: str) -> np.ndarray:
    """A selector without a field: a part id, else an IFC class, else part of a name or assembly path."""
    lower = text.lower()
    ids = np.array([p.id.lower() == lower for p in scene.parts])
    if ids.any():
        return ids
    if lower.startswith("ifc"):
        return np.array([p.type.lower().startswith(lower) for p in scene.parts])
    return np.array([lower in p.name.lower() or lower in p.path.lower() for p in scene.parts])
