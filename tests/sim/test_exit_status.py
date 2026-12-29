"""Verify that Kit shutdown preserves pytest outcomes and bounds hangs."""

import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.sim
@pytest.mark.parametrize("cases,extra,expected", [
    (("pass",), (), 0),
    (("fail", "pass"), (), 1),
    (("error", "pass"), (), 1),
    (("collect_error",), (), 2),
    (("pass",), ("-k", "no_such_test"), 5),
    (("hang",), (), 1),
], ids=["pass", "fail-then-pass", "error-then-pass", "collection", "deselected", "hang"])
def test_exit_status(cases, extra, expected):
    files = [f"tests/sim/exit_status_cases/case_{case}.py" for case in cases]
    # A stuck Kit helper can inherit pipes and prevent EOF even after pytest exits.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [sys.executable, "-m", "pytest", *files, *extra, "-q", "-p", "no:cacheprovider"],
            cwd=_ROOT,
            env={**os.environ, "WTW_SIM_EXIT_WATCHDOG_S": "10"},
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            returncode = proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            returncode = None
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            leftovers = True
        except ProcessLookupError:
            leftovers = False
        if returncode is None:
            proc.wait()
        out.seek(0)
        err.seek(0)
        stdout = out.read().decode(errors="replace")
        stderr = err.read().decode(errors="replace")

    if returncode is None:
        pytest.fail(f"Child timed out after 120 s\nstdout:\n{stdout[-2000:]}\nstderr:\n{stderr[-2000:]}")
    details = f"Processes left in group: {leftovers}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    assert returncode == expected, details
    if cases == ("hang",):
        assert "Timeout (0:00:10)!" in stderr, details


@pytest.mark.sim
def test_inspect_failure_exits_inside_launcher(monkeypatch):
    from contextlib import contextmanager

    from scripts import inspect_assets
    from wtw_isaaclab import app_utils

    exits = []

    @contextmanager
    def launcher(*args):
        try:
            yield
        except SystemExit as exc:
            exits.append(exc.code)
            raise

    monkeypatch.setattr(sys, "argv", ["inspect_assets.py"])
    monkeypatch.setattr(inspect_assets, "launch_simulation", launcher)
    monkeypatch.setattr(inspect_assets, "inspect_one", lambda spec, args: {"problems": ["bad mass"]})
    monkeypatch.setattr(app_utils, "arm_exit_watchdog", lambda: None)
    with pytest.raises(SystemExit) as exc:
        inspect_assets.main()
    assert exc.value.code == 1
    assert exits == [1]
