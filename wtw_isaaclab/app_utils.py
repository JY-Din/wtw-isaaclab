"""Startup and shutdown helpers for standalone simulation scripts."""

import faulthandler
import os
import sys
from argparse import Namespace

KIT_STARTUP_ARGS = ("--/exts/omni.kit.telemetry/skipDeferredStartup=true",)


def add_kit_args(launcher_args: dict | Namespace) -> dict | Namespace:
    """Serialize Kit telemetry startup to avoid the lscpu pipe deadlock at shutdown (ISSUE-011).

    Args:
        launcher_args: Launcher options whose Kit settings take precedence over defaults.

    Returns:
        The same object with missing Kit arguments appended in place.
    """
    options = launcher_args if isinstance(launcher_args, dict) else vars(launcher_args)
    kit_args = options.get("kit_args", "")
    keys = {arg.partition("=")[0] for arg in sys.argv + kit_args.split()}
    for argument in KIT_STARTUP_ARGS:
        if argument.partition("=")[0] not in keys:
            kit_args = f"{kit_args} {argument}" if kit_args else argument
    options["kit_args"] = kit_args
    return launcher_args


def arm_exit_watchdog(seconds: float | None = None) -> None:
    """Dump thread stacks and exit if Kit shutdown stalls (ISSUE-011).

    Args:
        seconds: Timeout in seconds, defaulting to WTW_EXIT_WATCHDOG_S or 60.
    """
    if seconds is None:
        seconds = float(os.environ.get("WTW_EXIT_WATCHDOG_S", "60"))
    faulthandler.dump_traceback_later(seconds, exit=True)
