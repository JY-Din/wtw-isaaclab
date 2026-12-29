"""Check Kit startup defaults without starting the simulator."""

import sys
from argparse import Namespace
from pathlib import Path

import pytest

from wtw_isaaclab.app_utils import add_kit_args

_ROOT = Path(__file__).resolve().parents[2]
_KEY = "--/exts/omni.kit.telemetry/skipDeferredStartup"


def test_add_kit_args_dict():
    args = {"headless": True}
    assert add_kit_args(args) is args
    assert args == {"headless": True, "kit_args": f"{_KEY}=true"}


def test_add_kit_args_namespace_preserves_existing_args():
    args = Namespace(kit_args="--foo=bar --other")
    assert add_kit_args(args) is args
    assert args.kit_args == f"--foo=bar --other {_KEY}=true"
    add_kit_args(args)
    assert args.kit_args == f"--foo=bar --other {_KEY}=true"


@pytest.mark.parametrize("value", ["true", "false"])
def test_existing_kit_setting_wins(value):
    existing = f"--foo=bar {_KEY}={value}"
    assert add_kit_args({"kit_args": existing})["kit_args"] == existing


@pytest.mark.parametrize("value", ["true", "false"])
def test_argv_setting_wins(monkeypatch, value):
    monkeypatch.setattr(sys, "argv", ["script.py", f"{_KEY}={value}"])
    args = Namespace(kit_args="--foo=bar")
    assert add_kit_args(args).kit_args == "--foo=bar"


def test_all_kit_launches_use_startup_defaults():
    for directory in ("scripts", "tests/sim"):
        for path in (_ROOT / directory).rglob("*.py"):
            source = path.read_text()
            if "launch_simulation(" in source:
                assert "add_kit_args" in source, path
