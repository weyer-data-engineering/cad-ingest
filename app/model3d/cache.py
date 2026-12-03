"""Inspection models on disk, so that the questions about one file do not read the CAD file again. The client names
a file version with a cache key (for example its id and content hash); without one, the model is built for the job
and dropped afterwards. The oldest models are removed when the cache grows beyond its size."""
import hashlib
import logging
import os
import tempfile
from collections.abc import Callable

from .scene import FORMAT, Scene

log = logging.getLogger(__name__)


def _path(directory: str, key: str) -> str:
    return os.path.join(directory, hashlib.sha256(f"{FORMAT}:{key}".encode()).hexdigest() + ".npz")


def get(directory: str, key: str | None) -> Scene | None:
    if not key:
        return None
    path = _path(directory, key)
    try:
        scene = Scene.load(path)
        os.utime(path)  # used just now: removed last
        return scene
    except FileNotFoundError:
        return None
    except Exception as e:  # a model cut short by a full disk or a killed process: build it again
        log.warning("Dropping an unreadable cached model: %s", type(e).__name__)
        _remove(path)
        return None


def put(directory: str, key: str | None, scene: Scene, limit_mb: int) -> None:
    if not key or limit_mb <= 0:
        return
    os.makedirs(directory, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=directory, suffix=".part")
    try:
        with os.fdopen(handle, "wb"):
            pass
        scene.save(temporary)
        os.replace(temporary, _path(directory, key))  # whole files only, also with two jobs for the same file
    except OSError as e:
        log.warning("Could not cache a model: %s", e.strerror or type(e).__name__)
        _remove(temporary)
        return
    _evict(directory, limit_mb * 2**20)


def get_or_build(directory: str, key: str | None, limit_mb: int, build: Callable[[], Scene]) -> tuple[Scene, bool]:
    """The cached model of `key`, else a new one (cached). Returns (scene, whether it came from the cache)."""
    if (scene := get(directory, key)) is not None:
        return scene, True
    scene = build()
    put(directory, key, scene, limit_mb)
    return scene, False


def _evict(directory: str, limit: int) -> None:
    entries = []
    for name in os.listdir(directory):
        try:
            stat = os.stat(os.path.join(directory, name))
        except FileNotFoundError:
            continue
        entries.append((stat.st_mtime, stat.st_size, name))
    total = sum(size for _, size, _ in entries)
    for _, size, name in sorted(entries):
        if total <= limit:
            break
        _remove(os.path.join(directory, name))
        total -= size


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
