# S6c: criteria v3 for the Mini Cheetah adaptation-loss check

TASK: Change the Mini Cheetah `adaptation_loss` curve check from the criteria-v2 clause to the two criteria-v3 clauses, and bump the criteria version string. Small, CPU-only change.

CONTEXT:
- Repo: port of Walk-These-Ways to IsaacLab 3.0 (Python 3.12). Read `AGENTS.md` first and follow it.
- The rule is already written down: `docs/ACCEPTANCE_METRICS.md` §5 ("training stability" row and the paragraph "Why two clauses") and the "Scoring rules" header. Do not edit any doc.
- Relevant files:
  - `wtw_isaaclab/eval/curves.py` - pure-python curve scorer. `_mini_cheetah_checks(run, last, reached)` holds the v2 clause.
  - `wtw_isaaclab/eval/report.py` - `CRITERIA_VERSION = "v2 (2026-12-14)"`, written into every report.
  - `scripts/check_curves.py` - CLI that prints and saves the scorer's report. Its module docstring names v2.
  - `tests/unit/test_curves.py` - `test_mini_cheetah_milestones_and_completion` covers the v2 clause.
  - `tests/unit/test_eval.py` - line ~435 asserts the literal `"v2 (2026-12-14)"`.

THE RULE (criteria v3, ACCEPTANCE_METRICS §5):
- v2 (to remove): mean of `adaptation_loss/mean` over iterations 9,500-9,990 is below its mean over 0-490.
- v3 (to implement), two separate checks, both must pass:
  1. Early drop: the mean over iterations 1,000-1,990 (inclusive) is strictly below the mean over 0-490 (inclusive).
  2. Bounded later: the mean over iterations 9,500-9,990 (inclusive) is strictly below the logged row at iteration 0.

CHANGES:
1. `wtw_isaaclab/eval/curves.py`, `_mini_cheetah_checks`: replace the single `adaptation_loss` check with two checks, in this order, placed where the old one was (after "logged iterations", before the trot-area check):
   - name `adaptation_loss_early`: `primary` = mean over 1,000-1,990, `window=(1_000, 1_990)`, `band="< mean 0-490"`, `baseline` = mean over 0-490. Status `pending` while `reached < 1_990`, otherwise `pass` or `fail`.
   - name `adaptation_loss_late`: `primary` = mean over 9,500-9,990, `window=(9_500, 9_990)`, `band="< row 0"`, `baseline` = the row-0 value. Status `pending` while `reached < 9_990`, otherwise `pass` or `fail`.
   - Both keep `iteration=None`, as the old check did, so `scripts/check_curves.py` prints the window in the Iteration column and the baseline beside the band without any change to its `display`.
   - A missing or non-finite reading or baseline (empty window, a `None` in the window, no row at iteration 0) is a `fail` once the check is no longer pending, with a `note` naming what is missing (follow the wording style of the notes in `_row_check`). Use the existing helpers (`_window`, `_mean`, `_value`, `_passes`, `_check`); `_mean` already returns `None` for an empty window or a non-finite value.
   - Update the module docstring from "criteria v2" to "criteria v3".
   - Do not change the Go1 checks, `score`, `term_table`, or any other function.
2. `wtw_isaaclab/eval/report.py`: `CRITERIA_VERSION = "v3 (2026-12-21)"`. Nothing else.
3. `scripts/check_curves.py`: module docstring "ACCEPTANCE_METRICS v2" -> "ACCEPTANCE_METRICS v3". Nothing else.
4. `tests/unit/test_curves.py`:
   - Module docstring "Criteria v2" -> "Criteria v3".
   - Rewrite `test_mini_cheetah_milestones_and_completion` for the two new checks, keeping its existing assertions on "logged iterations", `command_area_trot`, completion, `reference is None` and overall status. It must cover, with synthetic rows:
     a. both checks `pass` on a log shaped like the real ones: row 0 at 2.0, rest of 0-490 near 1.0, 1,000-1,990 at 0.7, 9,500-9,990 at 1.1 (this shape fails v2 and must pass v3);
     b. `adaptation_loss_early` is `pending` when the log ends before 1,990 and `adaptation_loss_late` is `pending` when it ends before 9,990;
     c. `adaptation_loss_early` fails when the 1,000-1,990 mean equals or exceeds the 0-490 mean (cover equality: strict `<`);
     d. `adaptation_loss_late` fails when the 9,500-9,990 mean equals or exceeds row 0, and when row 0 is missing (with a note);
     e. `primary`, `baseline` and `window` of both checks hold the expected numbers;
     f. overall status is `fail` when either check fails.
   - Split into more than one test function if that reads better. Keep the tests fast and free of `isaaclab` imports.
5. `tests/unit/test_eval.py`: replace the literal `"v2 (2026-12-14)"` with the imported constant `CRITERIA_VERSION` from `wtw_isaaclab.eval.report` (add the import if it is not there), so the test no longer pins a version string.

CONSTRAINTS:
- Only change the five files listed above. No doc edits, no new files.
- No new dependencies. Don't change lockfiles, CI config or git settings.
- Don't commit, push, stage or create branches. Don't touch `third_party/`, `runs/`, `.sim/`.
- Pure modules and unit tests must not import `isaaclab`, `isaacsim`, `omni`, `pxr` or `carb`.
- No GPU work is needed; do not call `tools/gpu_bridge.py`.
- Match the existing code style (compact, line length as in the file, Google-style docstrings where a docstring exists).
- Do not weaken or delete unrelated tests.

TESTS:
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` and make it pass (baseline before your change: all pass).

DONE WHEN:
- `score(rows, "mini_cheetah", ...)` returns checks named `adaptation_loss_early` and `adaptation_loss_late` and no check named `adaptation_loss`.
- A log with 0-490 mean 1.0, 1,000-1,990 mean 0.6, 9,500-9,990 mean 1.1 and row 0 at 1.95 passes both checks.
- `CRITERIA_VERSION == "v3 (2026-12-21)"` and no test pins the old string.
- The full unit suite passes.

REPORT BACK: the files you changed, the commands you ran with their results, and anything you skipped or weren't sure about.
