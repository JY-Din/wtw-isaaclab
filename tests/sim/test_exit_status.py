"""Verify that Kit shutdown preserves pytest outcomes and bounds hangs."""

import os
import subprocess
import sys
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
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *files, *extra, "-q", "-p", "no:cacheprovider"],
        cwd=_ROOT,
        env={**os.environ, "WTW_SIM_EXIT_WATCHDOG_S": "10"},
        capture_output=True,
        text=True,
        timeout=180,
    )
    tail = f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-2000:]}"
    assert result.returncode == expected, tail
    if cases == ("hang",):
        assert "Timeout (0:00:10)!" in result.stderr, tail
