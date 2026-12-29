"""Publish complete robot conversion directories through an atomic stamp."""

import fcntl
import json
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def _read_stamp(folder: Path) -> Path | None:
    """Return the published USD or a cache miss for missing or damaged metadata."""
    try:
        saved = json.loads((folder / "stamp.json").read_text())
        if not isinstance(saved, dict) or saved.get("key") != folder.name:
            return None
        name = saved.get("file")
        if not isinstance(name, str) or Path(name).is_absolute():
            return None
        path = (folder / name).resolve()
        if path.is_relative_to(folder) and path.suffix in {".usd", ".usda", ".usdc"} and path.is_file():
            return path
    except (OSError, ValueError, RuntimeError):
        return None
    return None


def cached_usd(folder: Path, build: Callable[[Path], Path], *, force: bool = False) -> Path:
    """Serialize builds by key and preserve previous generations for active readers."""
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if not force and (hit := _read_stamp(folder)):
        return hit
    with (folder / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not force and (hit := _read_stamp(folder)):
            return hit
        with TemporaryDirectory(dir=folder) as tmp:
            staging = Path(tmp) / "build"
            staging.mkdir()
            source = build(staging)
            if not source.is_file():
                raise FileNotFoundError(source)
            generation = folder / uuid4().hex
            path = generation / source.relative_to(staging)
            stamp = Path(tmp) / "stamp.json"
            stamp.write_text(json.dumps(dict(key=folder.name, file=str(path.relative_to(folder)))))
            os.replace(staging, generation)
            os.replace(stamp, folder / "stamp.json")
            return path
