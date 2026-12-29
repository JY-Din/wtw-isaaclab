TASK: (a) Mitigate Kit's shutdown deadlock (docs/ISSUES_LOG.md ISSUE-011 and ISSUE-013) by keeping numpy's OpenBLAS single-threaded in every process that starts Kit, and make `tests/sim/test_exit_status.py` fail fast with full output when a child hangs. (b) Recalibrate two §4 control-response thresholds (CHANGES 4).

CONTEXT:
- Repo: port of Walk-These-Ways to IsaacLab 3.0 / Isaac Sim 6.2, Python 3.12. Read `AGENTS.md` first; its rules apply.
- Read ISSUE-011 and ISSUE-013 in `docs/ISSUES_LOG.md`. Short version:
  - At startup Kit's telemetry forks a helper process. If numpy's OpenBLAS holds its internal `server_lock` at that moment, the single-threaded helper inherits the locked mutex and blocks forever in OpenBLAS's pre-fork handler.
  - At shutdown, Kit's `SimulationApp._flush_stdio` (`fflush(NULL)`) blocks on the pipe to that helper.
  - Our `faulthandler` watchdog (`tests/sim/conftest.py`, `wtw_isaaclab/app_utils.py::arm_exit_watchdog`) then exits the process with 1 after its timeout.
  - The stuck helper keeps the inherited stdout/stderr pipes open, so `subprocess.run(..., capture_output=True, timeout=180)` in `test_exit_status` waits the full 180 s.
- Processes that start Kit:
  - `tests/sim/conftest.py`;
  - `scripts/train.py`, `scripts/evaluate.py` (also used by `scripts/eval_pretrained_wtw.py`), `scripts/smoke_test.py`, `scripts/inspect_assets.py`;
  - `scripts/play.py`, if it starts Kit: check it.
- `.sim/scratch/race_probe.py` is a reference for the fail-fast child handling: `Popen` with output to temporary files, `start_new_session=True`, wait for the child itself, then `os.killpg` the session. Read it; don't import it.

CHANGES:
1. In each Kit-starting entry point listed above, make `os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")` the first executable statement after the module docstring and `import os`, before any import that can load numpy, torch, yaml or isaaclab. Put a one-line comment on it referencing ISSUE-011: keeping OpenBLAS single-threaded stops it from holding the lock that Kit's forked helper inherits. Use `setdefault`, so a user's explicit value wins.
2. Rewrite `test_exit_status` in `tests/sim/test_exit_status.py` with the same 6 parametrized cases and the same expected exit codes:
   - start the child with `subprocess.Popen` in its own session (`start_new_session=True`), stdout and stderr to temporary files, and the same env (`WTW_SIM_EXIT_WATCHDOG_S=10`);
   - wait for the child process itself (`proc.wait(timeout=120)`). On timeout, kill the process group and `pytest.fail` with the last 2000 characters of each stream;
   - after the child exits, kill whatever is left in its process group (ignore `ProcessLookupError`). Include whether anything was left in the assertion message;
   - assert the return code as before, and for the `hang` case that `Timeout (0:00:10)!` is in stderr.
   
   Keep `test_inspect_failure_exits_inside_launcher` unchanged.
3. Add a CPU unit test `tests/unit/test_openblas_guard.py`. For each Kit entry point in CHANGES 1, parse the file with `ast`. Assert that a call `os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")` occurs at module level before any import other than `os`, `sys` and `__future__`. Also assert that the conftest is covered.
4. Recalibrate two control-response thresholds in `wtw_isaaclab/eval/final_policy.py` `FINAL_CHECKS`. They were guesses from the paper's figures, and WTW's released policy fails them in our simulator (survival and Table 4 checks all pass there, so the simulator is not the cause). The new thresholds are 70% of what the released policy achieves. Change only these rows and their reference strings:
   - `body_height` `h(+0.1)-h(0)` and `h(0)-h(-0.1)`: 0.07 → 0.02, reference "70% of WTW released in our sim (0.031 / 0.029 m)".
   - `footswing` `delta_m`: 0.05 → 0.03, reference "70% of WTW released in our sim (0.043 m)".
   
   Update `tests/unit/test_final_policy.py` only where it encodes these two thresholds.
5. Docs: in `docs/ISSUES_LOG.md`, add one "Fix (S5b)" bullet under ISSUE-013 describing what changed. Do not mark it fixed; it stays "open: monitoring" until full sim runs show no recurrence. Change the status suffix of the heading to `[mitigated S5b: monitoring]`.

CONSTRAINTS:
- Only change the files listed above plus the new unit test (`wtw_isaaclab/eval/final_policy.py` and `tests/unit/test_final_policy.py` only as CHANGES 4 says).
- Do not touch `scripts/evaluate.py` beyond the lines CHANGES 1 adds at the top. Another slice (S5a) owns the rest of that file; keep your edit minimal and at the very top.
- Do not change behavior otherwise. No new dependencies. Don't commit, push, create branches or edit git config. Never modify `third_party/`.

TESTS:
- `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`: all must pass.
- Through the GPU runner: `python3 tools/gpu_bridge.py run --queue-timeout 7200 --timeout 1800 -- pytest tests/sim/test_exit_status.py -m sim -q -rfE`. Run it 3 times. Report all 3 results, including any failure output in full; don't trim it with `tail`.

DONE WHEN:
- Every Kit entry point sets the variable first, and the unit test enforces it.
- `test_exit_status` can no longer hang for 180 s on a stuck grandchild. A hang fails within about 120 s with both streams.
- The unit tests pass. You have the 3 sim runs' results, or a stated reason they could not run.

REPORT BACK: the files changed, the commands run with their full results, whether `scripts/play.py` starts Kit, and anything you were unsure about.
