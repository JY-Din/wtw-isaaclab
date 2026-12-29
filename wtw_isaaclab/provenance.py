"""Best-effort source and runtime metadata for WTW runs."""

import hashlib
import os
import platform
import stat
import subprocess
from importlib import metadata
from pathlib import Path


def _git(root: Path, *args: str) -> bytes | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return None


def _changes(root: Path) -> tuple[bool | None, bytes | None, bytes | None]:
    diff = _git(root, "diff", "HEAD", "--binary")
    names = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    if diff or names:
        # An untracked-only change has a valid, empty tracked diff.
        return True, diff, names
    clean = diff is not None and names is not None
    return False if clean else None, None, names


def _untracked_hash(path: Path) -> str:
    try:
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            # Hash the link text as Git would, without reading its target.
            return hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest()
        if stat.S_ISREG(info.st_mode) and info.st_size <= 5 * 1024**2:
            return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        # An untracked file can disappear between listing and hashing.
        pass
    return "skipped"


def code_identity_and_diff(root: Path) -> tuple[dict, bytes | None]:
    """Capture the identity and the exact diff bytes used for its digest together."""
    commit = _git(root, "rev-parse", "--verify", "HEAD")
    dirty, diff, names = _changes(root)
    untracked = None
    if names is not None:
        untracked = {name: _untracked_hash(root / name) for name in os.fsdecode(names).split("\0") if name}
    return {
        "git_commit": commit.strip().decode("ascii") if commit else None,
        "git_dirty": dirty,
        "git_diff_sha256": hashlib.sha256(diff).hexdigest() if diff is not None else None,
        "git_untracked": untracked,
    }, diff


def code_identity(root: Path) -> dict:
    """Return the commit, dirty flag and source hashes, or None fields outside Git."""
    return code_identity_and_diff(root)[0]


def source_diff(root: Path) -> bytes | None:
    """Return Git's binary diff from HEAD, or None if clean or unavailable."""
    return _changes(root)[1]


def package_versions() -> dict:
    """Read the interpreter and installed distributions without importing the simulator."""
    versions = {"python": platform.python_version()}
    for name in ("torch", "numpy", "gymnasium", "isaaclab", "isaacsim"):
        try:
            versions[name] = metadata.version(name)
        except (metadata.PackageNotFoundError, OSError):
            versions[name] = None
    return versions
