"""Operation "inspect": answers the views and measurements a job asks for from the inspection model of one or more
model files. A request that cannot be answered gets an error of its own; the others are still answered."""
import base64
import logging

from .measure import MeasureError, measure
from .render import View, ViewError, render
from .scene import Scene
from .select import SelectorError

log = logging.getLogger(__name__)
VIEW_FIELDS = ("direction", "highlight", "highlight_2", "show_only", "hide", "section", "storey", "cut_height",
               "focus", "labels", "width", "height")


def answer(scene: Scene, requests: list[dict]) -> dict:
    results = [_answer(scene, r) for r in requests]
    lo, hi = scene.bounds()
    model = {"parts": len(scene.parts), "kind": scene.info.get("kind"), "unit": scene.info.get("unit"),
             "size_m": [round(float(v), 4) for v in hi - lo], "min_m": [round(float(v), 4) for v in lo],
             "max_m": [round(float(v), 4) for v in hi]}
    if scene.info.get("storeys"):
        model["storeys"] = [s["name"] for s in scene.info["storeys"]]
    if scene.info.get("files"):
        model["files"] = scene.info["files"]
    return {"model": model, "results": results}


def _answer(scene: Scene, request: dict) -> dict:
    kind = request.get("type")
    try:
        if kind == "view":
            view = View(**{k: request[k] for k in VIEW_FIELDS if request.get(k) is not None})
            rendered = render(scene, view)
            out = {"type": "view", "content_type": "image/png", "image": base64.b64encode(rendered.png).decode(),
                   "legend": rendered.legend, "shown_parts": rendered.shown, "scale": rendered.scale}
            if rendered.notes:
                out["notes"] = rendered.notes
            return out
        return {"type": "measure", **measure(scene, request)}
    except (ViewError, MeasureError, SelectorError) as e:
        return {"type": kind, "error": str(e)}
    except MemoryError:
        raise
    except Exception as e:  # a request that breaks the renderer or a geometry library must not lose the others
        log.exception("Inspect request failed")
        return {"type": kind, "error": f"The request could not be answered: {type(e).__name__}"}
