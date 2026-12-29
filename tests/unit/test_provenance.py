"""Training provenance in a disposable checkout and outside Git."""

import hashlib
import os
import platform
import shutil
import subprocess

import pytest

from wtw_isaaclab.provenance import code_identity, code_identity_and_diff, package_versions, source_diff


@pytest.fixture
def checkout_root(tmp_path, monkeypatch):
    # Keep the disposable repository separate even when pytest runs from a Git hook.
    for key in tuple(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    return tmp_path


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git")
def test_code_identity(checkout_root):
    root = checkout_root

    def git(*args, data=None):
        return subprocess.check_output(
            ["git", *args], cwd=root, input=data, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
        )

    git("init", "-q")
    tracked = root / "tracked.bin"
    tracked.write_bytes(b"original\0")
    (root / ".gitignore").write_text("ignored\n")
    git("add", ".gitignore", tracked.name)
    # Supply a detached fixture HEAD without creating a branch or configuring Git.
    tree = git("write-tree").strip()
    ident = b"Test <test@example.org> 1000000000 +0000"
    fixture = b"tree %s\nauthor %s\ncommitter %s\n\nfixture\n" % (tree, ident, ident)
    head = git("hash-object", "-t", "commit", "-w", "--stdin", data=fixture).decode().strip()
    git("update-ref", "--no-deref", "HEAD", head)

    (root / "ignored").write_text("ignored")
    assert code_identity(root) == {
        "git_commit": head,
        "git_dirty": False,
        "git_diff_sha256": None,
        "git_untracked": {},
    }
    assert source_diff(root) is None

    extra = root / "new file\nwith whitespace"
    extra.write_bytes(b"new")
    large = root / "large"
    with large.open("wb") as f:
        f.truncate(5 * 1024**2 + 1)
    identity = code_identity(root)
    assert identity["git_dirty"] is True
    assert identity["git_untracked"] == {extra.name: hashlib.sha256(b"new").hexdigest(), "large": "skipped"}
    assert source_diff(root) == b""
    assert identity["git_diff_sha256"] == hashlib.sha256(b"").hexdigest()
    extra.unlink()
    large.unlink()

    tracked.write_bytes(b"changed\0")
    git("add", tracked.name)
    identity, diff = code_identity_and_diff(root)
    assert diff == source_diff(root) == git("diff", "HEAD", "--binary")
    assert identity["git_dirty"] is True
    assert identity["git_untracked"] == {}
    assert identity["git_diff_sha256"] == hashlib.sha256(diff).hexdigest()
    tracked.write_bytes(b"changed again\0")
    assert code_identity(root)["git_diff_sha256"] != identity["git_diff_sha256"]


def test_no_checkout(checkout_root):
    assert code_identity(checkout_root) == {
        "git_commit": None,
        "git_dirty": None,
        "git_diff_sha256": None,
        "git_untracked": None,
    }
    assert source_diff(checkout_root) is None


def test_package_versions():
    versions = package_versions()
    assert versions.keys() == {"python", "torch", "numpy", "gymnasium", "isaaclab", "isaacsim"}
    assert versions["python"] == platform.python_version()
    assert all(value is None or isinstance(value, str) for value in versions.values())
