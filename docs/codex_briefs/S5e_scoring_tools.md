TASK: Put the learning-curve scorer into the package with the frozen scoring rule, give evaluation reports the same code identity as training runs, and remove the duplicated scene setup from the scripts. This implements step 1 of the recommended plan and the rest of findings A3 and B2 of `docs/audits/2026-12-14_independent_review.md`, as triaged in `docs/audits/2026-12-14_independent_review_triage.md`.

CONTEXT:
- Repo: port of Walk-These-Ways (WTW) from IsaacGym to IsaacLab 3.0 / Isaac Sim 6.2, Python 3.12, torch. Read `AGENTS.md` first; its rules apply (pure modules and unit tests never import isaaclab/isaacsim, Google docstrings with SI units, no new dependencies, never touch `third_party/`, no git commits/branches).
- `docs/ACCEPTANCE_METRICS.md`: §3 (Go1 learning-curve checks against WTW's log), §5 (Mini Cheetah) and the last section, "Scoring rules", which this slice implements for curves. Read all three.
- A training run directory holds `metrics.jsonl` (one JSON row per 10 iterations with an `iterations` field and keys such as `train/episode/rew_tracking_lin_vel/mean`, `train/episode/command_area_trot/mean`, `train/episode/max_command_x_vel/mean`, `adaptation_loss/mean`), `run_info.json` (with `robot`) and `checkpoints/`.
- WTW's reference log: `third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/metrics.pkl`, a stream of pickled rows (one per 10 iterations, 4,982 rows, same keys). It was written with `dill`, which is not installed. It loads with the standard `pickle.Unpickler` if `find_class` maps `dill._dill._get_attr` to `getattr` and `dill._dill._import_module` to `importlib.import_module`; the untracked `.sim/scratch/s5_checks.py` shows this and is the script being replaced (read it; do not import it). `wtw_isaaclab.eval.config.RELEASE` is that run directory.
- `wtw_isaaclab/eval/policy.py`: `checkpoint_iteration(checkpoint_dir) -> int | None`, added in slice S5c (already in the working tree, uncommitted).
- `wtw_isaaclab/provenance.py`: `code_identity(root) -> dict`, `code_identity_and_diff(root)` and `package_versions() -> dict`, added in slice S5d (already in the working tree). `scripts/train.py` writes them into `run_info.json`.
- `wtw_isaaclab/eval/report.py`: `provenance(...)` identifies the code with a bare `git rev-parse HEAD`. `CRITERIA_VERSION` lives in this module.
- `wtw_isaaclab/eval/eligibility.py` (S5c): `eligibility_reasons(meta)` lists why a `--final` report is not acceptance evidence. For a distribution taken from another run (`meta["distribution"]["role"] != "own"`) it adds "Distribution is external to the evaluated run" and then also compares that run's record iteration with this run's checkpoint iteration, which are two unrelated training timelines (WTW's released grid at 49,500 reads as "newer than the checkpoint").
- `scripts/train.py` (`train`) and `scripts/evaluate.py` (`play_env`) each copy the same lines that apply a `WtwCfg` to a registered env config: `cfg.wtw`, `cfg.scene.num_envs`, `cfg.sim.device`, `cfg.sim.dt`, `cfg.decimation`, `cfg.sim.render_interval`, `cfg.episode_length_s`, `cfg.seed`. `scripts/smoke_test.py` and the sim tests set some of them by hand.
- Run directories under `runs/` are gitignored; never depend on them in tests. Build small synthetic logs instead.
- **The GPU runner is occupied by a long training job until about 09:00 EST on 2026-12-15. Do not submit any job to `tools/gpu_bridge.py`.** Do not write under `runs/` or `.sim/`.
- Another agent is editing `tools/gpu_bridge.py` and `tests/unit/test_gpu_bridge.py` at the same time. Do not touch those two files; if a failure comes from them, report it and move on.

CHANGES:

1. New pure module `wtw_isaaclab/eval/curves.py`:
   - `load_jsonl(path)` and `load_wtw_metrics(path)` (the restricted unpickler above: allow only those two `dill` names and fail on any other `dill` global).
   - The frozen rule (ACCEPTANCE "Scoring rules", criteria v2):
     - a *row check* at a named iteration reads the row whose `iterations` equals it (the primary value) and the mean of the rows with `iteration - 50 <= iterations <= iteration + 50` (the window value). Both pass: `pass`. Both fail: `fail`. They disagree: `marginal`. No such row: `pending` if the run has not reached it, else `fail` with a note;
     - an *end check* reads the mean of the rows from 24,890 to 24,990 inclusive, all 11 required, for our log and the same rows of the reference;
     - a *first-crossing check* finds the first row whose value exceeds a level and compares its iteration with a limit;
     - a *finite check* requires every scalar in every row to be finite;
     - a *completion check* requires the last logged iteration to be at least 24,990 and `checkpoint_iteration(<run>/checkpoints)` to be at least 24,999.
   - Go1 checks, exactly ACCEPTANCE §3: iteration 100 `adaptation_loss/mean` < 1.5; 1000 `rew_tracking_lin_vel` in [5.5, 10.5] and `rew_tracking_ang_vel` in [2.0, 4.5]; 2000 `rew_tracking_lin_vel` ≥ 9.5 and `rew_tracking_contacts_shaped_force` ≥ −9.0; 4000 `rew_tracking_lin_vel` ≥ 10.5; `command_area_trot` first > 0.0567 at an iteration ≤ 6000; end checks `command_area_trot` ≥ 0.15, each of the four `command_area_*` > 0.0567, `max_command_x_vel` ≥ 2.2, `max_command_yaw_vel` ≥ 2.5; finite; completion. Reward and area keys are `train/episode/<name>/mean`.
   - Mini Cheetah checks, exactly ACCEPTANCE §5 (no reference log): at least 10,000 iterations logged; finite; mean `adaptation_loss/mean` over rows 9,500–9,990 below its mean over rows 0–490; `command_area_trot` at row 15,000 above its value at row 0. The target length is a parameter (default 25,000 for the completion check).
   - `score(run_rows, robot, reference_rows=None, checkpoint_iteration=None) -> dict` with one entry per check (name, iteration or window, primary value, window value, reference value at the same rows, band, status) and an overall status: `fail` if any check fails, else `incomplete` if any is pending, else `marginal` if any is marginal, else `pass`. Report values at full precision.
   - `term_table(run_rows, reference_rows, windows)`: for every `train/episode/rew_*`, `command_area_*` and `max_command_*` key, the mean over each window for both logs (diagnostic only). Default windows: 9,900–10,100, 14,900–15,100, 19,900–20,100, 24,890–24,990.
2. New `scripts/check_curves.py` (CPU only; must not import isaaclab or start Kit): `--run_dir`, `--robot` (default from `run_info.json`), `--reference` (default `RELEASE/metrics.pkl` for Go1), `--out` (default `runs/eval/curves_<robot>_<timestamp>.json`), `--strict` (exit 1 unless the overall status is `pass`). Prints the check table with both readings side by side and the term table, and writes a JSON report with the criteria version (`CRITERIA_VERSION` from the eval package), the run directory, `code_identity` and the sha256 of both logs.
3. `wtw_isaaclab/eval/report.py`: `provenance` records `code_identity(ROOT)` under `code` and `package_versions()` under `versions`, keeping the `git_commit` key. It must not fail outside a git checkout.
4. One scene-setup helper. Add a pure function (for example `apply_scene_settings(env_cfg, wtw, *, device, seed, num_envs=None)` in a new pure module `wtw_isaaclab/config/scene.py`) that sets the fields listed in CONTEXT from a `WtwCfg`, and use it in `scripts/train.py`, `scripts/evaluate.py` and `scripts/smoke_test.py`, and in the sim tests where they repeat those lines. Behavior must not change: each call site ends up with exactly the values it sets today (check each one; `smoke_test.py` and the tests set fewer fields today, and whatever they newly receive must equal the registered config's current value).
5. `wtw_isaaclab/eval/eligibility.py`: for an external distribution give only the "external" reason. Compare the record's iteration with the checkpoint's (the "newer" and "older" reasons) only when the distribution is the run's own. The role stays `diagnostic` either way.

CONSTRAINTS:
- Change only: `wtw_isaaclab/eval/curves.py` (new), `scripts/check_curves.py` (new), `wtw_isaaclab/eval/report.py`, `wtw_isaaclab/eval/eligibility.py`, the new helper module, `scripts/train.py`, `scripts/evaluate.py`, `scripts/smoke_test.py`, sim tests that repeat the scene lines, and the test files named under TESTS.
- Do not change any threshold, any training or evaluation result, or any report field other than the additions above.
- Do not weaken or remove an existing test.
- No new dependencies (no `dill`). Don't commit, push, create branches or edit git config. Never modify `third_party/`. Don't edit files under `docs/`.

TESTS (CPU, seconds):
- New `tests/unit/test_curves.py` on synthetic logs: a row check where both readings pass, both fail, and each disagreement (marginal); a missing row before the end of a short run (pending) and inside a finished run (fail); the end window with all 11 rows and with one missing; first crossing found, late, and never; a NaN makes the finite check fail; completion with and without the checkpoint; the overall status in each of its four states; the Mini Cheetah profile including the adaptation-loss rule; `load_wtw_metrics` reads WTW's real log (4,982 rows; first and last `iterations`) and rejects a pickle that asks for another `dill` global; reference values come from the same rows as ours.
- A regression test with numbers from the review, built as a synthetic log: `rew_tracking_contacts_shaped_force` −8.99684 at row 2,000 with a window mean of −9.12515 scores `marginal`.
- `tests/unit/test_eval.py`: `provenance` includes `code` and `versions` and works when `code_identity` returns None fields.
- A unit test for the scene helper on a plain namespace object: every field is set as listed.
- `tests/unit/test_final_policy.py`: an external distribution, whatever its iteration, yields exactly the "external" reason; an own distribution still yields the "newer" and "older" reasons.
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` (all must pass). Then run the tool on the two local Go1 runs if they exist (read-only; write the reports to a temporary directory with `--out`): `runs/go1/2026-12-14/train/093259.552543` (finished) and `runs/go1/2026-12-15/train/014819.707073` (still training, so `incomplete`), and paste both check tables into your report.

DONE WHEN:
- All unit tests pass; no existing test weakened or removed.
- `python scripts/check_curves.py --run_dir <run>` runs without Isaac Sim and without a GPU.
- For the finished run the Go1 table shows every §3 check with both readings; for the running one the 2,000-iteration contact-force check is `marginal` and the end checks are `pending`.

REPORT BACK: files changed; commands run with results; the two check tables; each call site of the scene helper with the fields it newly sets and why the values are unchanged; anything skipped or uncertain.
