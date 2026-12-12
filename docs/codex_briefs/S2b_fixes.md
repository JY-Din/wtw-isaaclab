# Codex brief S2b-fixes: honest sim-test exit status, bounded shutdown hang, Mini Cheetah hip filter in the asset

TASK: Fix three problems found in review of S2b. All root causes are already established; read
`docs/ISSUES_LOG.md` ISSUE-009, ISSUE-010 and ISSUE-011 first. Don't re-investigate them; implement
the fixes below and the regression tests.

CONTEXT:
- Repo: WTW (IsaacGym) port to IsaacLab v3.0.0 / Isaac Sim 6.2.0. Read `AGENTS.md` first; its rules apply.
- `tests/sim/conftest.py`: starts Kit for the sim tests with `launch_test_simulation()`.
- `wtw_isaaclab/assets/specs.py`: pure `RobotSpec` and the `GO1` / `MINI_CHEETAH` specs.
- `wtw_isaaclab/assets/usd_tools.py`: pxr-only USD repair (`rebuild_capsules`, `collider_summary`).
- `wtw_isaaclab/assets/robots.py`: `build_robot_usd` (cached URDF->USD conversion), `inspect_robot`, `check_robot`.
- `wtw_isaaclab/envs/wtw_env.py`: `_setup_scene` hard-codes a Mini Cheetah `FilteredPairsAPI` branch (lines ~41-48).
- `third_party/IsaacLab` (read-only) is the API reference: `isaaclab/app/sim_launcher.py::launch_simulation`,
  `isaaclab/test/utils/simulation.py::launch_test_simulation`.

CHANGES:

1. ISSUE-009 and ISSUE-011: rewrite `tests/sim/conftest.py` to this (keep the comments; wording may be
   tightened but not the logic):
   ```python
   """Start Kit once for the sim tests and make the process exit with pytest's status."""

   import atexit
   import contextlib
   import faulthandler
   import os
   import sys

   # ISSUE-007: Kit parses argv and crashes on pytest's -m flag.
   sys.argv = [sys.argv[0]]

   from isaaclab.app import launch_simulation  # noqa: E402
   from isaaclab.sim import SimulationCfg  # noqa: E402
   from isaaclab.test.utils import resolve_test_sim_device  # noqa: E402

   _DEVICE = resolve_test_sim_device()
   # ISSUE-009: hold the runtime ourselves (launch_test_simulation never closes it), so it can be
   # closed with pytest's real status. pytest's `raise SystemExit(code)` never reaches Kit otherwise.
   _RUNTIME = contextlib.ExitStack()
   _RUNTIME.enter_context(launch_simulation(SimulationCfg(device=_DEVICE), {"headless": True, "device": _DEVICE}))
   _status = 1  # assume failure until pytest reports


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
   ```

2. ISSUE-009 and ISSUE-011 regression test. Add probe modules in `tests/sim/exit_status_cases/`, named
   `case_*.py` so the normal `pytest tests/sim` run never collects them (pytest still collects files
   passed explicitly). No `__init__.py`.
   - `case_pass.py`: one passing test.
   - `case_fail.py`: one test that fails with `assert False`.
   - `case_error.py`: a test whose fixture raises `RuntimeError`, and a test calling `pytest.fail(...)`.
   - `case_collect_error.py`: module-level `import` of a module that doesn't exist.
   - `case_hang.py`: a passing test that starts a daemon thread which opens a file with libc `fopen`
     (via `ctypes.CDLL(None)`; set `restype`/`argtypes`), takes its lock with `flockfile` and then
     sleeps forever. This reproduces ISSUE-011: Kit's `fflush(NULL)` at shutdown blocks on that lock.

   Add `tests/sim/test_exit_status.py` (`@pytest.mark.sim`). Each case runs
   `[sys.executable, "-m", "pytest", *files, *extra, "-q", "-p", "no:cacheprovider"]` with
   `subprocess.run(..., cwd=<repo root>, env={**os.environ, "WTW_SIM_EXIT_WATCHDOG_S": "10"},
   capture_output=True, text=True, timeout=180)` and asserts the return code. On mismatch, include the
   tail of stdout and stderr in the assertion message.
   | files (in run order) | extra | expected |
   |---|---|---|
   | case_pass | | 0 |
   | case_fail, case_pass | | 1 (the failure must not be hidden by the later pass) |
   | case_error, case_pass | | 1 |
   | case_collect_error | | 2 |
   | case_pass | `-k no_such_test` | 5 |
   | case_hang | | 1, and stderr contains `Timeout (0:00:10)!` |

   Each child starts its own Kit (about 4 s each). That's expected.

3. ISSUE-010: make the hip filter robot data, baked into the cached USD.
   a. `specs.py`: add `filtered_collision_pairs: tuple[tuple[str, str], ...] = ()` to `RobotSpec` (body
      names). `MINI_CHEETAH` gets `(("FL_hip", "FR_hip"), ("RL_hip", "RR_hip"))`, with a
      `# DEVIATION:` comment pointing to ISSUE-010. Its capsules overlap at every pose, an artifact of
      the capsule sizing. `GO1` keeps `()`.
   b. `usd_tools.py`: add
      - `filter_collision_pairs(usd_path: Path, pairs: Sequence[tuple[str, str]]) -> int`: open the
        file, resolve each name to the single prim with `UsdPhysics.RigidBodyAPI` of that name
        (`ValueError` if none or more than one). Apply `UsdPhysics.FilteredPairsAPI` to the first body
        and add the second as a `filteredPairs` target, without adding a duplicate target. Save the
        root layer and return the number of pairs. Running it twice must leave the file unchanged.
      - `filtered_pairs(stage: Usd.Stage) -> list[tuple[str, str]]`: read the pairs back as body-name
        tuples, sorted, for inspection and tests.
   c. `robots.py`:
      - `build_robot_usd` calls `filter_collision_pairs(path, spec.filtered_collision_pairs)` after
        `rebuild_capsules`. Add the pairs to the cache key and bump `_TOOL_VERSION` to `"2"`, so
        existing caches rebuild.
      - `inspect_robot` adds `"filtered_pairs"` (read from the USD with `filtered_pairs`) to its report.
      - `check_robot` reports a problem when the pairs differ from `spec.filtered_collision_pairs`
        (compare as sets of sorted tuples).
   d. `wtw_env.py`: delete the Mini Cheetah `FilteredPairsAPI` branch from `_setup_scene` (and imports
      that become unused). The asset now carries the filter. USD maps relationship targets inside a
      referenced asset onto the referencing prim, so env_0 gets it before PhysX replication. If the
      sim tests show the filter is NOT effective in the env (Mini Cheetah folds, or hip contact force
      appears), don't silently restore the old branch. Instead, apply the pairs in `_setup_scene` from
      `self.spec.filtered_collision_pairs` (still no robot-name check), and explain in your report why
      the asset-level filter didn't reach the env.
   e. Tests:
      - `tests/unit/test_asset_data.py`: Go1 has no pairs. Mini Cheetah's pairs are exactly the two
        above, every name is a link in its URDF, and neither pair is a parent/child joint pair.
      - `tests/sim/test_robot_assets.py` (or `test_urdf_capsules.py`, whichever fits): for both robots,
        the built USD's `filtered_pairs` equals the spec's. On a temp copy of the Mini Cheetah USD,
        `filter_collision_pairs` is idempotent and raises `ValueError` for an unknown body name.
      - `tests/sim/test_env.py::test_standing`: over the steps it already samples (>= 200), assert that
        no body except the feet has a contact force norm above 1 N, for both robots. Use
        `env.contact_forces`, whose order equals `env.robot.body_names` (already asserted in
        `test_step_and_efforts`). This catches any future self-overlap or belly contact.

CONSTRAINTS:
- Change only: `tests/sim/conftest.py`, `wtw_isaaclab/assets/{specs,usd_tools,robots}.py`,
  `wtw_isaaclab/envs/wtw_env.py`, `tests/unit/test_asset_data.py`,
  `tests/sim/{test_robot_assets,test_urdf_capsules,test_env}.py`, plus the new
  `tests/sim/test_exit_status.py` and `tests/sim/exit_status_cases/case_*.py`.
- Don't edit `docs/` (the reviewer maintains ISSUES_LOG and MIGRATION_PLAN), `tools/`, or anything in `third_party/`.
- No new dependencies. Don't commit, push, create branches or touch git config.
- `specs.py` stays pure (no isaaclab/isaacsim/pxr import). `tests/unit/test_no_sim_imports.py` must still pass.
- Keep every existing test. Don't weaken or skip any.
- Python 3.12, PEP 604 types, Google-style docstrings.

TESTS (run all of these and report the pytest summary lines, not just exit codes):
- `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`
- `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q`
- `python3 tools/gpu_bridge.py run -- pytest tests/sim/exit_status_cases/case_fail.py tests/sim/exit_status_cases/case_pass.py -q`
  (the runner must now report exit=1)
- `python3 tools/gpu_bridge.py run -- scripts/smoke_test.py --robot go1 --num_envs 64`
- `python3 tools/gpu_bridge.py run -- scripts/smoke_test.py --robot mini_cheetah --num_envs 64`
- `python3 tools/gpu_bridge.py run -- scripts/inspect_assets.py --robot all`: no problems, and the
  Mini Cheetah report lists the two filtered pairs.
If the GPU runner reports no server, say so and do the CPU work.

DONE WHEN:
- All unit and sim tests pass, including `test_exit_status.py` with all six expected codes.
- The deliberately failing runner job above exits 1.
- `wtw_env.py` has no robot-name special case for collisions, and both robots stand with no off-foot
  contact force.
- `git status` shows changes only in the files listed under CONSTRAINTS.

REPORT BACK: files changed; each command with its pytest summary line and runner exit code; anything
skipped, uncertain, or different from this brief (especially the 3d fallback, if used).
