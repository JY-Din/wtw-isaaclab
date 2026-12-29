TASK: Implement the final-policy evaluation protocol (docs/ACCEPTANCE_METRICS.md §4) for Go1 runs trained in this repo: in-distribution tracking per gait (paper Table 4), survival with and without training domain randomization, max trot speed, and four control-response tests. Expose it as `scripts/evaluate.py --final`.

CONTEXT:
- Repo: port of Walk-These-Ways (WTW) from IsaacGym to IsaacLab 3.0 / Isaac Sim 6.2, Python 3.12, torch. Read `AGENTS.md` first; its rules apply (no isaaclab/isaacsim imports in pure modules or unit tests, `# WTW-QUIRK:` / `# DEVIATION:` markers, Google docstrings with SI units, no new dependencies, never touch `third_party/`, no git commits/branches).
- `docs/ACCEPTANCE_METRICS.md` §4: the thresholds to implement (table reproduced under CHANGES 5).
- `wtw_isaaclab/eval/metrics.py`: `EpisodeMetrics` already computes r_vxy, r_wz, r_cf, r_cv, survival per first episode (σ fixed at 0.25).
- `wtw_isaaclab/eval/rollout.py`: `run_fixed_command(env, policy, command, steps, settle_s)` copies `command` into `env.commands` every step; it broadcasts, so a per-env (N, 15) tensor works as well as a (15,) one. `max_trot_speed(...)` already exists (4 Hz trot sweep).
- `wtw_isaaclab/eval/commands.py`: `standard_command(...)`, `GAITS`, `ALIASES`, `INDEX`.
- `wtw_isaaclab/eval/config.py`: `evaluation_cfg(run_dir, robot, num_envs, episode_s, pretrained=...)` applies the run's config, then WTW's play settings (`play_cfg` in `wtw_isaaclab/config/wtw_cfg.py`, which turns domain randomization off).
- `wtw_isaaclab/eval/acceptance.py`: fixed-command `SUITES`, `CHECKS`, `evaluate_checks`, `overall_pass`.
- `scripts/evaluate.py`: entry point; `simulation(args)` and `play_env(robot, cfg, device)` contexts; writes a JSON report with provenance.
- `wtw_isaaclab/envs/commands.py`: `CommandManager` holds one `RewardThresholdCurriculum` per gait category in `curricula`, names in `category_names = ["pronk", "trot", "pace", "bound"]`; `resample()` samples `curriculum.sample(n)` per category, applies `_transform(groups)` (gait phase/offset/bound per category), then zeroes `commands[:, :2]` where `|v_xy| <= 0.2`. Note the existing `# WTW-QUIRK`: category "pace" (index 2) is physically *bounding* and category "bound" (index 3) is physically *pacing*; after `_transform`, category 1 gives (phase, offset, bound) = (0.5, 0, 0) = trotting, 2 gives (0, 0.5, 0) = bounding, 3 gives (0, 0, 0.5) = pacing (compare `GAITS` in eval/commands.py).
- `wtw_isaaclab/learn/runner.py`: runs save the curriculum distribution every 500 iterations to `<run_dir>/curriculum/distribution.pkl`, a stream of records `{"iteration": int, "distribution": {"weights_<category>": ndarray, "grid_<category>": ...}}`, read with `load_pkl_stream` (used in `Runner.load`; `_restore_curriculum` shows how weights are applied to `env.curricula[i].weights`).
- `wtw_isaaclab/envs/rewards.py`: `_reward_orientation_control` defines the pitch/roll command convention (desired projected gravity from `quat_from_angle_axis(-c[:,10], y)` and `-c[:,11]` about x); `_reward_raibert_heuristic` shows how foot positions are expressed in the yaw-aligned base frame (`quat_apply_yaw(quat_conjugate(base_quat), feet - base_pos)`), with commanded stance width `c[:, 12]`.
- Command indices (`INDEX`): 0 x_vel, 1 y_vel, 2 yaw_vel, 3 body_height, 4 gait_frequency, 5 gait_phase, 6 gait_offset, 7 gait_bounds, 8 gait_duration, 9 footswing_height, 10 body_pitch, 11 body_roll, 12 stance_width, 13 stance_length, 14 aux_reward_coef.
- Example finished run for manual use (gitignored, do not depend on it in tests): `runs/go1/2026-12-14/train/093259.552543`.

CHANGES:
1. New pure module `wtw_isaaclab/eval/final_policy.py` (no isaaclab imports):
   a. `PHYSICAL_GAITS = {"pronk": 0, "trot": 1, "bound": 2, "pace": 3}` mapping the paper's physical gait name to the curriculum category index, with a `# WTW-QUIRK:` comment explaining the pace/bound label swap.
   b. `load_final_distribution(run_dir) -> dict`: the last record of `<run_dir>/curriculum/distribution.pkl` (via `load_pkl_stream`); raise `FileNotFoundError` with a clear message if absent.
   c. `sample_in_distribution(cfg, record, gait, n, seed) -> torch.Tensor` returning (n, num_commands) float32 commands drawn exactly as training would draw them for that gait category: build a CPU `CommandManager(cfg, n)`, set every category's `weights` from the record, seed numpy and torch from `seed` (restore no global state you don't own; using a local `np.random.Generator` is not possible with the curriculum's API, so seed `np.random` and `torch` and say so in the docstring), call `curricula[i].sample(n)`, apply `_transform` with only category i's group populated, then the same `|v_xy| <= 0.2` zeroing as `resample()`. Do not modify `envs/commands.py` or `envs/curriculum.py`; if you need a shared helper, add it to final_policy.py.
   d. Measurement accumulator `ControlResponse` (or functions) computing, over the settled window (after `settle_s`, live envs only, first episode only, same done handling as `EpisodeMetrics`):
      - mean base height (m) from `base_pos[:, 2]` (flat ground at z = 0);
      - swing height (m): per env and foot the 95th percentile over time of `foot_positions[..., 2]`, then the mean over envs and feet (store the window; 256 envs × 4 feet × 750 steps is small);
      - stance width (m): mean of |y_FL − y_FR| and |y_RL − y_RR| with feet in the yaw-aligned base frame as in `_reward_raibert_heuristic` (foot order is [FL, FR, RL, RR]);
      - pitch (rad), expressed in *command units*: the value `p` such that `_reward_orientation_control`'s desired projected gravity for `c[:,10] = p, c[:,11] = 0` matches the measured `projected_gravity` x component. Derive the closed form, and unit-test it by round trip through the reward's own formula so the sign convention cannot drift.
      - survival, as in `EpisodeMetrics`.
   e. `FINAL_CHECKS` and an `evaluate_final(results) -> list[dict]` producing rows in the same shape as `acceptance.evaluate_checks` (suite, metric, value, op, threshold, reference, pass).
2. `wtw_isaaclab/eval/config.py`: add keyword `domain_rand: bool = False` to `evaluation_cfg`. When True, restore the run's original `domain_rand` section (training randomization, including pushes, gravity changes and lag settings) after `play_cfg`, and record that in the overrides. Default behavior unchanged.
3. `wtw_isaaclab/eval/rollout.py`: add `run_in_distribution(env, policy, commands, steps, settle_s)` (per-env commands, returns `EpisodeMetrics.summary()`), and `run_control_response(env, policy, command, steps, settle_s)` returning the ControlResponse summary plus survival. Reuse `run_fixed_command`'s reset/step pattern.
4. `scripts/evaluate.py`: add `--final` (requires a run directory, Go1 only; error clearly for `eval_pretrained_wtw.py`, Mini Cheetah or a run without curriculum records) and `--dr {off,train}` (default off; `train` is only valid with `--final`).
   - `--final --dr off`: for each physical gait, sample `--num_envs` (default 1000 when `--final`, else the existing 256) in-distribution commands (seed 1 + gait index), roll out `--episode_s` (20 s) with `settle_s` 5 s; then the control-response tests at 256 envs (or `--num_envs` if smaller) with base command `standard_command("trot", 1.0, frequency=3.0, cfg=cfg)` varied one field at a time: body_height −0.1/0/+0.1 m; footswing 0.05/0.15 m; stance_width 0.20/0.40 m; pitch −0.3/+0.3 rad; then `max_trot_speed`.
   - `--final --dr train`: the in-distribution rollouts only, with `evaluation_cfg(..., domain_rand=True)`; only the survival rows are checked.
   - Report: JSON as today (provenance must include the distribution record's iteration and the `--dr` mode), plus the printed check table. `--strict` exits 1 on any failed row.
5. Checks (`FINAL_CHECKS`), thresholds inclusive:
   | suite | metric | threshold |
   |---|---|---|
   | table4_<gait> (DR off) | r_vxy | trot ≥ 0.85, pronk ≥ 0.78, pace ≥ 0.77, bound ≥ 0.80 |
   | table4_<gait> (DR off) | r_wz | ≥ 0.58 |
   | table4_<gait> (DR off) | r_cf | ≥ 0.94 |
   | table4_<gait> (DR off) | r_cv | ≥ 0.92 |
   | table4_<gait> (DR off) | survival | ≥ 0.98 |
   | table4_<gait> (DR train) | survival | ≥ 0.95 |
   | max_trot_speed | m/s | ≥ 2.5 |
   | body_height | h(+0.1) − h(0) and h(0) − h(−0.1) | each ≥ 0.07 m |
   | footswing | swing(0.15) − swing(0.05) | ≥ 0.05 m |
   | stance_width | width(0.40) − width(0.20) | ≥ 0.10 m |
   | pitch | p(+0.3) and −p(−0.3) | each ≥ 0.15 rad (correct sign and ≥ 50%) |
   Physical gait names (pronk/trot/pace/bound) are the paper's; map them to categories with `PHYSICAL_GAITS`.
6. Update `docs/ACCEPTANCE_METRICS.md` §4 only to add the exact command line(s) and the definitions in 1d (one short paragraph). Update the `scripts/evaluate.py` module docstring (it currently says §4 is deferred).

CONSTRAINTS:
- Only change the files listed above plus the new test files below.
- Pure modules (`final_policy.py`, `metrics.py`, `commands.py`, `config.py`, `acceptance.py`) must stay importable without isaaclab; extend `tests/unit/test_no_sim_imports.py` to cover `final_policy.py`.
- Do not change training behavior or any existing fixed-command suite or threshold.
- No new dependencies. Don't commit, push, create branches or edit git config. Never modify `third_party/`.

TESTS:
- New `tests/unit/test_final_policy.py` (CPU, seconds):
  - sampling: for each physical gait, commands have that gait's (phase, offset, bound) after the transform (trot (0.5,0,0), bound (0,0.5,0), pace (0,0,0.5)); every sampled value lies within the bin limits of a bin with positive weight; rows with |v_xy| ≤ 0.2 have v_xy zeroed; same seed gives identical output; a record with all weight on one bin samples only from that bin.
  - pitch conversion round trip through `_reward_orientation_control`'s formula for several p in [−0.4, 0.4], including sign.
  - stance width and swing height on synthetic foot trajectories with known answers; base height; done handling (post-done steps excluded, terminated vs timeout).
  - `evaluate_final` rows and thresholds, including a failing row and `None` values failing.
  - `load_final_distribution` on a temporary stream with two records returns the last; missing file raises.
  - `evaluation_cfg(..., domain_rand=True)` keeps training DR (use a temporary run dir with a `wtw_cfg.yaml` written from a config, as existing tests in `tests/unit/test_eval.py` do); default still disables it.
- New sim test in `tests/sim/test_eval.py` (`@pytest.mark.sim`): with the released WTW policy (`RELEASE`), 8 envs, 2 s episodes, a distribution record built from a fresh `CommandManager`'s initial weights, run `run_in_distribution` for trot and `run_control_response` for one body-height setting; assert the summaries have the expected keys and finite values (no thresholds).
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` (all must pass) and, through the GPU runner, `python3 tools/gpu_bridge.py run --timeout 3600 -- pytest tests/sim/test_eval.py -m sim -q`. If the runner reports no server or the GPU queue is busy for over an hour, say so and continue with CPU work.

DONE WHEN:
- `scripts/evaluate.py --run_dir <run> --final` and `--final --dr train` run end to end and print the §4 table; unit tests pass; the new sim test passes (or you report why it could not run).
- No existing test weakened or removed.

REPORT BACK: files changed, commands run with results, the closed-form pitch conversion you derived, and anything skipped or uncertain.
