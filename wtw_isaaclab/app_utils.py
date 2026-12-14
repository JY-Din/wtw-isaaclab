"""Shutdown helpers for standalone simulation scripts."""

import faulthandler
import os


def arm_exit_watchdog(seconds: float | None = None) -> None:
    """Dump thread stacks and exit if Kit shutdown stalls (ISSUE-011).

    Args:
        seconds: Timeout in seconds, defaulting to WTW_EXIT_WATCHDOG_S or 60.
    """
    if seconds is None:
        seconds = float(os.environ.get("WTW_EXIT_WATCHDOG_S", "60"))
    faulthandler.dump_traceback_later(seconds, exit=True)
