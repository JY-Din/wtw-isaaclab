# G3b: Final-policy comparison for Go2 (ACCEPTANCE §7.4)

TASK: Let `scripts/evaluate.py --final` evaluate Go2 policies and score our Go2 policy against the released one by the margins of `docs/ACCEPTANCE_METRICS.md` §7.4(b), with the eligibility rules of its "Scoring rules" paragraph "Go2 (§7)". Go1's `--final` behavior must not change.

STATE OF THE TREE ON 2026-12-25 (added when this brief was refreshed; it was written on 2026-12-23):
- Slices A3a, A3b, A3c and X1a have landed since. `scripts/evaluate.py` now has `--checkpoint ITERATION` (fixed suites on a numbered checkpoint, slice A3b); keep it working as it is. `tests/unit/test_final_policy.py` also holds the tests of `scripts/diagnose_checkpoints.py`; do not change those tests. The unit suite has 503 passing tests before your change.
- The setting `env.reset_history_on_episode_reset` (slice X1a) is out of scope here: add no eligibility rule about it.
- A training run is in progress on the GPU and more are queued behind it. Each one imports `wtw_isaaclab.eval.config` when it starts (`scripts/train.py` uses `load_wtw_params`, `refuse_go2_source` and `run_robot`). Do not change the name, signature or behaviour of those three functions, and leave the tree importable when you finish. `evaluation_cfg` (not used by training) keeps its signature and changes in one respect only: it accepts `final=True` for Go2. Do not touch `scripts/train.py`, `wtw_isaaclab/learn/*`, `wtw_isaaclab/envs/*` or `wtw_isaaclab/config/*`.
- Do not start the simulator and do not submit GPU jobs. Check `--help` output and argument validation through the parser in unit tests.

EXISTING ASSERTIONS THAT THIS SLICE REPLACES (added 2026-12-25 after Codex's question; change these and no other existing assertion):
- `tests/unit/test_eval.py`, the two `pytest.raises(ValueError, match="--final for Go2 arrives with slice G3b")` blocks (on `validate_eval_args` and on `evaluation_cfg(..., final=True)`): they are placeholders for this slice. Replace them with assertions that both calls now accept Go2 `--final` (for `validate_eval_args`, also assert the suites it returns). The following assertion that `evaluation_cfg(..., pretrained=True)` is refused as Go1-only stays.
- `tests/unit/test_final_policy.py::test_evaluate_default_export_report_unchanged`: the expected `distribution` block gains the key `sha256` with the hash of the run's curriculum file. Nothing else in the expected report changes; the test keeps asserting exact equality.

CONTEXT:
- Repo: port of Walk-These-Ways (WTW) to IsaacLab 3.0, Python 3.12. Read `AGENTS.md` first. Slices G2 and G3a are in the working tree: the Go2 robot, the converted reference run (`runs/reference/go2/142238.667503`, a run directory in our own format whose `run_info.json` carries a `reference` block), Go2 fixed-command suites and curve rules.
- Today `--final` is Go1-only. It samples commands per gait from a saved curriculum grid, measures four gait suites (`table4_<gait>`), four control responses and the trot speed sweep, and scores them against the absolute thresholds in `FINAL_CHECKS` (`wtw_isaaclab/eval/final_policy.py`). `wtw_isaaclab/eval/eligibility.py` decides whether a report counts (`acceptance`, `diagnostic`, `reference`).
- For Go2 there are no absolute thresholds. The released Go2 policy is measured first, under the same protocol, and our policy must come within fixed margins of it. Both policies take their commands from the released run's final grid.
- Relevant files:
  - `wtw_isaaclab/eval/final_policy.py` - `FINAL_CHECKS`, `evaluate_final`, `select_distribution`, control summaries.
  - `wtw_isaaclab/eval/eligibility.py` - protocol constants, `eligibility_reasons`, `score_final`, `strict_pass`.
  - `wtw_isaaclab/eval/config.py` - `validate_eval_args`.
  - `scripts/evaluate.py` - CLI, `final_controls`, `display`, report assembly.
  - Tests: `tests/unit/test_final_policy.py`, `tests/unit/test_eval.py`.

CHANGES:
1. CLI and validation (`scripts/evaluate.py`, `wtw_isaaclab/eval/config.py`):
   - `--final` is accepted for Go1 and Go2 runs; Mini Cheetah stays refused.
   - New option `--reference_report PATH` (a `--final` report of the released Go2 policy). Allowed only with `--final` on a Go2 run that is not itself a reference.
   - `final_controls` builds the Play env for the report's robot (it is hard-coded to Go1 now).
2. Roles for Go2 `--final` reports:
   - **Reference**: the evaluated run's `run_info.json` has a `reference` block. Role `reference`. Its rows carry the measured `value` with `threshold: null` and `pass: null`. `checks_pass` is true when every row has a value. `overall_pass` is false. The report also records `protocol.complete` (bool) and the reasons when it is not: at least 1,000 envs per gait, 20 s episodes, the run's own checkpoints, a TorchScript pair that reproduces `ac_weights_last.pt`, its own curriculum record, and three distinct seeds when `--dr train`.
   - **Our policy with `--reference_report`**: thresholds are computed from the reference report (item 3). Role `acceptance` only if every eligibility rule of item 4 holds; otherwise `diagnostic` with all reasons.
   - **Our policy without `--reference_report`** (for example on its own grid): role `diagnostic` with the reason "No reference report"; rows carry values with `threshold: null`, `pass: null`; `checks_pass` and `overall_pass` are false.
3. Go2 rows and thresholds (same suites, metrics and suite names as Go1's `FINAL_CHECKS`):
   - DR off, each gait suite `table4_<gait>`: `r_vxy` margin 0.07; `r_wz` margin 0.05; `r_cf` margin 0.02; `r_cv` margin 0.02; `survival` margin 0.02. `threshold = reference_value - margin`, pass when `value >= threshold`.
   - `max_trot_speed`: `threshold = reference_value - 0.5` (m/s).
   - Control responses (`body_height` both directions, `footswing`, `stance_width`, `pitch` both directions): `threshold = 0.7 * reference_value` when `reference_value > 0`. When the reference response is `None` or not positive, the row is reported with `checked: false`, `threshold: null`, `pass: null`, and does not count in the verdict.
   - `--dr train`: `survival` of each gait suite (pooled over seeds), margin 0.04, with `per_seed` and `reversal` as today.
   - Each row records `reference_value`, the `margin` or `factor`, the computed `threshold` at full precision, and the reference text "§7.4(b)". A checked row whose reference value is missing fails with a note.
   - Keep the margins in one table in `final_policy.py` (for example `GO2_MARGINS`), next to `FINAL_CHECKS`, built from the same suite and metric names so the row sets cannot drift.
4. Eligibility for our Go2 policy (`eligibility.py`), each violation a reason:
   - at least 1,000 envs per gait; episodes of at least 20 s; `--checkpoint_dir` is the run's own; checkpoint iteration ≥ 19,999 (Go1 stays 24,999: make the minimum per robot); the TorchScript pair reproduces `ac_weights_last.pt`; three distinct seeds when `--dr train`.
   - The command grid is the reference run's: the report's `distribution.path` equals the reference report's `provenance.run_dir`, and `distribution.iteration` and the distribution file's sha256 equal those recorded in the reference report. (Add the sha256 of the curriculum file to the `distribution` provenance block for every `--final` report; an extra key in Go1 reports is acceptable.) Note that this reverses Go1's rule, where an external grid makes a report diagnostic; Go1's rule stays as it is.
   - The reference report is usable: `robot == "go2"`, `protocol.role == "reference"`, `protocol.complete` true, and the same `dr`, `seeds`, `num_envs`, `episode_s`, `settle_s` and `criteria_version` as this report.
   - `--out` must not overwrite the reference report.
5. `display` prints `n/a` for a null threshold, and for Go2 comparative rows also the reference value. `--strict`: for a Go2 reference report, exit 0 when `checks_pass`; otherwise as today.
6. Tests (`tests/unit/test_final_policy.py`, `tests/unit/test_eval.py`), all CPU with synthetic reports:
   - Thresholds: each margin and the 0.7 factor, equality passes (`>=`), a value just below fails, an unchecked control row (reference response 0, negative, `None`) is excluded from the verdict, a missing reference value on a checked row fails.
   - Roles: reference run → `reference` with null thresholds; no reference report → `diagnostic`; complete protocol → `acceptance`.
   - Every eligibility reason of item 4, one test case each, including a mismatched seed list, a different grid iteration, a different grid sha256, an incomplete reference protocol, a reference report of another robot, and checkpoint 19,998 vs 19,999.
   - DR: pooled survival against `reference - 0.04`, with a seed reversal flagged.
   - CLI validation: `--reference_report` without `--final`, with a Go1 run, with a reference run; `--final` for Mini Cheetah still refused.
   - Regression: the existing Go1 `--final` tests pass unchanged, and a Go1 report's rows, thresholds, role logic and verdict are what they were (apart from the new `distribution.sha256` key).

CONSTRAINTS:
- Files you may change: `wtw_isaaclab/eval/final_policy.py`, `wtw_isaaclab/eval/eligibility.py`, `wtw_isaaclab/eval/config.py`, `wtw_isaaclab/eval/report.py` (only if the distribution hash needs it), `scripts/evaluate.py`, and the two test files.
- Out of scope: the measurement code (`rollout.py`, `metrics.py`), `curves.py`, `acceptance.py`, `static_pickle.py`, the converter, `wtw_isaaclab/learn/*`, `wtw_isaaclab/envs/*`, `wtw_isaaclab/assets/*`, `tools/gpu_bridge.py`, `tests/sim/*`, all docs.
- The margins and rules are frozen in `docs/ACCEPTANCE_METRICS.md` §7.4; implement them as written. If something there is ambiguous, pick the stricter reading and say so in your report.
- Never modify anything under `third_party/`; this slice does not need to read it at all.
- No new dependencies. Don't commit, push, stage, branch or edit git config. Do not submit GPU jobs.
- Match the existing style: compact code, Google-style docstrings with SI units.

TESTS:
- Run `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` and make it pass.

DONE WHEN:
- A synthetic Go2 report pair (reference and ours) is scored by the §7.4(b) margins with the roles and reasons above, covered by unit tests.
- `scripts/evaluate.py --help` shows `--reference_report`, and argument validation refuses the wrong combinations before the simulator starts.
- Go1 `--final` results are unchanged.
- The unit suite passes.

REPORT BACK: the files you changed, the commands you ran with their results, any place where §7.4 was ambiguous and what you chose, and anything you skipped or weren't sure about.
