"""Unit tests for the GPU job bridge's request checks and jail command (no GPU, no bwrap needed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "tools" / "gpu_bridge.py"
_spec = importlib.util.spec_from_file_location("gpu_bridge", _PATH)
gpu_bridge = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["gpu_bridge"] = gpu_bridge  # dataclasses resolve annotations via sys.modules
_spec.loader.exec_module(gpu_bridge)


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "smoke_test.py").write_text("print('hi')\n")
    (tmp_path / "third_party" / "walk-these-ways").mkdir(parents=True)
    (tmp_path / "third_party" / "walk-these-ways" / "evil.py").write_text("")
    (tmp_path / ".git").mkdir()
    return tmp_path


def _req(argv: list[str], **extra: object) -> dict:
    return {"id": "20260101-000000-1", "argv": argv, **extra}


def test_accepts_pytest_and_project_scripts(project: Path) -> None:
    job = gpu_bridge.validate_request(_req(["pytest", "tests/sim", "-m", "sim"]), project)
    assert gpu_bridge.python_argv(job) == ["python", "-m", "pytest", "tests/sim", "-m", "sim"]
    job = gpu_bridge.validate_request(_req(["scripts/smoke_test.py", "--num_envs", "64"], timeout_s=60), project)
    assert gpu_bridge.python_argv(job) == ["python", "scripts/smoke_test.py", "--num_envs", "64"]
    assert job.timeout_s == 60


@pytest.mark.parametrize(
    "argv",
    [
        ["bash", "-c", "rm -rf ~"],
        ["python", "-c", "print(1)"],
        ["../outside.py"],
        ["/etc/passwd.py"],
        ["third_party/walk-these-ways/evil.py"],
        ["scripts/missing.py"],
        [],
    ],
)
def test_rejects_disallowed_commands(project: Path, argv: list[str]) -> None:
    with pytest.raises(gpu_bridge.RequestError):
        gpu_bridge.validate_request(_req(argv), project)


@pytest.mark.parametrize(
    "request_data",
    [
        "not a dict",
        {"argv": ["pytest"]},
        {"id": "../escape", "argv": ["pytest"]},
        {"id": "ok", "argv": "pytest"},
        {"id": "ok", "argv": ["pytest"], "timeout_s": 0},
        {"id": "ok", "argv": ["pytest"], "timeout_s": True},
        {"id": "ok", "argv": ["pytest"], "timeout_s": 10**9},
    ],
)
def test_rejects_malformed_requests(project: Path, request_data: object) -> None:
    with pytest.raises(gpu_bridge.RequestError):
        gpu_bridge.validate_request(request_data, project)


def test_jail_exposes_gpu_and_protects_git_and_third_party(project: Path) -> None:
    home = project / ".sim" / "home"
    argv = gpu_bridge.jail_argv(["python", "-V"], project, home)
    joined = " ".join(argv)
    assert argv[0] == "bwrap"
    assert "--ro-bind / /" in joined
    assert "--dev-bind /dev /dev" in joined
    assert f"--bind {project} {project}" in joined
    assert f"--ro-bind {project / '.git'} {project / '.git'}" in joined
    assert f"--ro-bind {project / 'third_party'} {project / 'third_party'}" in joined
    assert f"--setenv HOME {home}" in joined
    assert "--unshare-net" in argv
    assert argv[-3:] == ["--", "python", "-V"]
    assert "--unshare-net" not in gpu_bridge.jail_argv(["true"], project, home, allow_net=True)


def test_jail_binds_extra_writable_dirs(project: Path, tmp_path: Path) -> None:
    kit_cache = tmp_path / "env" / "kit" / "cache"
    argv = gpu_bridge.jail_argv(["true"], project, project / ".sim" / "home", extra_writable=(kit_cache,))
    assert f"--bind {kit_cache} {kit_cache}" in " ".join(argv)


def test_kit_writable_dirs_finds_isaacsim_kit(tmp_path: Path) -> None:
    conda = tmp_path / "miniconda3" / "bin" / "conda"
    conda.parent.mkdir(parents=True)
    conda.write_text("")
    kit = tmp_path / "miniconda3" / "envs" / "wtw" / "lib" / "python3.12" / "site-packages" / "isaacsim" / "kit"
    kit.mkdir(parents=True)
    (kit.parents[3] / "python3.1").symlink_to("python3.12")  # conda's alias; must not duplicate binds
    dirs = gpu_bridge.kit_writable_dirs(str(conda), "wtw")
    kit = kit.resolve()
    assert dirs == (kit / "cache", kit / "data", kit / "logs")
    assert all(d.is_dir() for d in dirs)
    assert gpu_bridge.kit_writable_dirs(str(conda), "missing-env") == ()
