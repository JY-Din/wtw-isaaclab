"""Start Kit once for the sim tests and make the process exit with pytest's status."""

import atexit
import contextlib
import faulthandler
import os
import sys

import pytest

# ISSUE-007: Kit parses argv and crashes on pytest's -m flag.
sys.argv = [sys.argv[0]]

from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.sim import SimulationCfg  # noqa: E402
from isaaclab.test.utils import resolve_test_sim_device  # noqa: E402

from wtw_isaaclab.app_utils import add_kit_args  # noqa: E402

_DEVICE = resolve_test_sim_device()
# ISSUE-009: hold the runtime ourselves (launch_test_simulation never closes it), so it can be
# closed with pytest's real status. pytest's `raise SystemExit(code)` never reaches Kit otherwise.
_RUNTIME = contextlib.ExitStack()
_LAUNCHER_ARGS = add_kit_args({"headless": True, "device": _DEVICE})
_RUNTIME.enter_context(launch_simulation(SimulationCfg(device=_DEVICE), _LAUNCHER_ARGS))
_status = 1  # assume failure until pytest reports


@pytest.fixture
def set_default_pose():
    """Return a helper that starts every robot at rest in its default joint pose."""
    def apply(env):
        env.dof_pos[:] = env.default_dof_pos
        env.dof_vel.zero_()
        env.robot.write_joint_position_to_sim_index(position=env.dof_pos, joint_ids=env.joint_ids)
        env.robot.write_joint_velocity_to_sim_index(velocity=env.dof_vel, joint_ids=env.joint_ids)
        env.robot.write_root_velocity_to_sim_index(root_velocity=env.actions.new_zeros((env.num_envs, 6)))

    return apply


def pytest_sessionfinish(session, exitstatus):
    """Record pytest's final status for the shutdown below."""
    global _status
    _status = int(exitstatus)


@atexit.register  # registered after Kit's own hook, so it runs first
def _close_runtime():
    """Close Kit with pytest's status, as scripts do when leaving launch_simulation."""
    # ISSUE-011: Kit can deadlock in fflush(NULL) during close. This C-thread timer works while
    # the main thread is blocked: it dumps every thread's stack and exits 1.
    faulthandler.dump_traceback_later(float(os.environ.get("WTW_SIM_EXIT_WATCHDOG_S", "60")), exit=True)
    _RUNTIME.__exit__(SystemExit, SystemExit(_status), None)
