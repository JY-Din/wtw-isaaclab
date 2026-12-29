"""Exercise conversion publication without loading USD or Kit."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from wtw_isaaclab.assets.usd_cache import cached_usd


def _build(folder):
    path = folder / "robot" / "robot.usda"
    path.parent.mkdir()
    path.write_text("complete")
    return path


@pytest.mark.parametrize("data", [
    b"", b"\xff", b"{", b"[]", b"{}", b'{"key":"key","file":42}',
    b'{"key":"wrong","file":"existing.usda"}', b'{"key":"key","file":"missing.usda"}',
    b'{"key":"key","file":"../outside.usda"}',
])
def test_invalid_stamp_rebuilt(tmp_path, data):
    folder = tmp_path / "key"
    folder.mkdir()
    (folder / "stamp.json").write_bytes(data)
    (folder / "existing.usda").touch()
    (tmp_path / "outside.usda").touch()
    path = cached_usd(folder, _build)
    assert path.read_text() == "complete"
    assert cached_usd(folder, pytest.fail) == path


def test_concurrent_build_and_force(tmp_path):
    start = Barrier(4)

    def read():
        start.wait()
        return cached_usd(tmp_path, _build)

    with ThreadPoolExecutor(4) as workers:
        paths = [workers.submit(read) for _ in range(4)]
    original, = {p.result() for p in paths}

    def fail(folder):
        raise RuntimeError("conversion failed")

    with pytest.raises(RuntimeError):
        cached_usd(tmp_path, fail, force=True)
    assert cached_usd(tmp_path, pytest.fail) == original
    replacement = cached_usd(tmp_path, _build, force=True)
    assert replacement != original
    assert replacement.read_text() == original.read_text() == "complete"
    assert cached_usd(tmp_path, pytest.fail) == replacement


def test_unreadable_stamp(tmp_path, monkeypatch):
    from pathlib import Path

    original = cached_usd(tmp_path, _build)
    read = Path.read_text

    def deny_stamp(path):
        if path.name == "stamp.json":
            raise PermissionError(path)
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", deny_stamp)
        replacement = cached_usd(tmp_path, _build)
    assert replacement != original
    assert cached_usd(tmp_path, pytest.fail) == replacement
