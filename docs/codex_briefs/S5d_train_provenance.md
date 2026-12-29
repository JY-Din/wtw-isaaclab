TASK: Make training runs identify their code and final state exactly, make resume refuse to change the task silently, reject robot/parameter combinations that cannot work before the simulator starts, and export the `parameters.pkl` that WTW's unchanged `go1_gym_deploy` loader reads. This implements findings B2, B3, B4 (training part) and B5 of `docs/audits/2026-12-14_independent_review.md`, as triaged in `docs/audits/2026-12-14_independent_review_triage.md`.

CONTEXT:
- Repo: port of Walk-These-Ways (WTW) from IsaacGym to IsaacLab 3.0 / Isaac Sim 6.2, Python 3.12, torch. Read `AGENTS.md` first; its rules apply (WTW's code is the spec, `# WTW-QUIRK:` / `# DEVIATION:` markers, no isaaclab/isaacsim imports in pure modules or unit tests, Google docstrings with SI units, no new dependencies, never touch `third_party/`, no git commits/branches).
- `scripts/train.py`: `training_config(args)` resolves the robot and the effective `WtwCfg` before Kit starts (resume restores the parent run's `wtw_cfg.yaml`; `--wtw_params` applies a WTW `parameters.pkl`); `train(...)` writes `run_info.json` (with `git_commit` from `git rev-parse HEAD`) and `wtw_cfg.yaml`, builds the env and runs `Runner.learn`.
- `wtw_isaaclab/learn/runner.py`: `Runner.learn` dumps `{"iteration", "distribution"}` records to `curriculum/distribution.pkl` when `it % 500 == 0`; `_save(it)` writes `checkpoints/ac_weights_<NNNNNN>.pt`, a copy `ac_weights_last.pt`, `.json` sidecars `{"iteration", "timesteps"}` and the two TorchScript files; a final `_save` follows the last iteration. `load` and `_restore_curriculum` implement resume.
- `wtw_isaaclab/learn/logger.py`: `Logger.append_pkl`, `load_pkl_stream`.
- `wtw_isaaclab/config/wtw_cfg.py`: `WtwCfg`, `go1_cfg`, `mini_cheetah_cfg` (sets PD control, joint angles, heights), `apply_params`, validators.
- `wtw_isaaclab/assets/specs.py`: `RobotSpec` with `actuator_net: Path | None` (only Go1 has one); `get_spec(name)`.
- `wtw_isaaclab/eval/config.py`: `load_wtw_params(path)` reads a WTW `parameters.pkl` on the CPU; `RELEASE` is WTW's released run (`third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545`), a "legacy export": it has `parameters.pkl`, `checkpoints/` and `curriculum/distribution.pkl` but no `run_info.json` or `wtw_cfg.yaml`. Its `parameters.pkl` sets gravity randomization to ±2 m/s²; `go1_cfg()` defaults to ±1.
- Upstream deployment reader (read-only reference): `third_party/walk-these-ways/go1_gym_deploy/scripts/deploy_policy.py:15-23` opens `<logdir>/parameters.pkl` and takes `["Cfg"]`; `go1_gym_deploy/envs/lcm_agent.py` (`LCMAgent.__init__`, `get_obs`, `publish_action`, `step`) and `go1_gym_deploy/envs/history_wrapper.py` read keys from that mapping, some without a default (for example `cfg["env"]["observe_vel"]`, `["observe_only_lin_vel"]`, `["observe_yaw"]`), which our config does not have.
- `tests/unit/wtw_ref.py` shows how the unit tests load pinned WTW source with missing packages stubbed.
- **Another agent is editing these files at the same time. Do not open them for writing and do not depend on changes to them:** `scripts/evaluate.py`, `scripts/eval_pretrained_wtw.py`, `wtw_isaaclab/eval/**`, `wtw_isaaclab/envs/**`, `tests/unit/test_eval.py`, `tests/unit/test_final_policy.py`, `tests/unit/test_gait.py`, `tests/unit/test_commands.py`, `tests/sim/**`. If one of *their* tests fails while you run the whole unit suite, rerun once; if it still fails, report it and do not fix it.
- **The GPU runner is occupied by a long training job until about 09:00 EST on 2026-12-15. Do not submit any job to `tools/gpu_bridge.py`.** This slice needs no simulator.
- A training job is running from this working tree right now. It has already imported its code, so editing source files is safe. Do not write anything under `runs/` or `.sim/`.

CHANGES:

1. **B2, code identity.** New pure module `wtw_isaaclab/provenance.py`:
   - `code_identity(root: Path) -> dict` with `git_commit` (str or None), `git_dirty` (bool or None), `git_diff_sha256` (sha256 of the bytes of `git diff HEAD --binary`, None when clean or unavailable) and `git_untracked` (mapping of untracked, non-ignored paths to their sha256; skip files over 5 MB and record them as `"skipped"`).
   - `source_diff(root: Path) -> bytes | None`: the bytes of `git diff HEAD --binary`, None when clean or unavailable.
   - `package_versions() -> dict`: python, torch, numpy, gymnasium, isaaclab, isaacsim from `importlib.metadata` (None when not installed; never import isaaclab or isaacsim).
   - Run git with `GIT_OPTIONAL_LOCKS=0` and never raise: training runs inside a jail where `.git/` is read-only, and outside a git checkout every field is None.
   `scripts/train.py`: `run_info.json` keeps `git_commit` and gains `code` (the identity mapping) and `versions`; when the tree is dirty, write the diff to `<run_dir>/source.diff`. Remove the local `_commit` helper.

2. **B2, the final model gets its own curriculum record.** The last model is saved at iteration `max_iterations - 1` (24,999), but the last curriculum record is from the last multiple of 500 (24,500). In `Runner.learn`, after the final `_save`, append a record for that final iteration unless one with the same iteration was just written. Mark it `# DEVIATION:` (WTW saves the grid only every 500 iterations).

3. **B2, atomic checkpoint writes.** In `_save`, write every file to a temporary name in the same folder and `os.replace` it into place, in this order: numbered `.pt`, numbered `.json`, the two `.jit` files, `ac_weights_last.pt`, `ac_weights_last.json`. An interruption must never leave a truncated file under a final name, and a temporary file left behind must not be picked up by `load` (its checkpoint glob) or mistaken for a checkpoint.

4. **B3, resume.**
   a. `Runner._restore_curriculum`: before assigning, require for every category in `env.category_names` the keys `weights_<name>` and `grid_<name>`, the same weights shape as the env's curriculum and equal grids (`np.array_equal` against `curriculum.grid`). Raise `ValueError` naming the category. A resume with changed command limits then fails instead of silently relabelling cells.
   b. `Runner.load` on the latest file (`ac_weights_last.pt` or a run directory): when the checkpoint has a `.json` sidecar, use its iteration as the cutoff, exactly as a numbered checkpoint already does, so a curriculum record newer than the model is never restored. Without a sidecar keep today's behavior (last record), marked `# WTW-QUIRK:` (WTW's `train.py` resume takes the last record).
   c. `training_config`: when `--resume` points at a legacy export, apply its own `parameters.pkl` (through `load_wtw_params`) as the base, as if it had been given first with `--wtw_params`, and print one line saying so; an explicit `--wtw_params` still applies on top. If a legacy export has no `parameters.pkl` and no `--wtw_params` was given, stop with an error asking for `--wtw_params`. A legacy export is a Go1 run: `--robot mini_cheetah` with it is an error.

5. **B4, reject impossible combinations before Kit starts.**
   a. New `validate_robot(cfg, robot: str) -> None` in `wtw_cfg.py`: `control.control_type == "actuator_net"` requires that robot's `RobotSpec.actuator_net`; raise `ValueError` naming the robot and the setting.
   b. `training_config`: `--robot mini_cheetah` together with `--wtw_params` is an error (WTW parameter files are Go1-specific: they replace the PD controller with the actuator network and overwrite Mini Cheetah's joint angles and heights). Call `validate_robot` on the resolved config.
   c. In `main`, report `ValueError`/`TypeError` from `training_config` through `parser.error` so the user sees one line, not a traceback.

6. **B5, deploy parameters.** New pure module `wtw_isaaclab/learn/deploy_export.py`:
   - `deploy_parameters(cfg: WtwCfg) -> dict`: `{"Cfg": mapping}` of plain Python builtins only (no numpy, no torch, no dataclasses): the config as a nested dict plus every key the upstream reader accesses that our config lacks, with the value that describes our policy's 70-dimensional observation (for example `env.observe_vel = False`). Find the full key set by reading `deploy_policy.py`, `lcm_agent.py`, `history_wrapper.py` and what they call; list the added keys in your report.
   - `write_deploy_parameters(run_dir, cfg) -> Path`: pickle it to `<run_dir>/parameters.pkl` (protocol 4), atomically.
   - `python -m wtw_isaaclab.learn.deploy_export <run_dir>` writes the file for an existing Go1 run from its `wtw_cfg.yaml` (refuse other robots and refuse to overwrite an existing file unless `--force`).
   `scripts/train.py` writes `parameters.pkl` at run start for Go1 runs, next to `wtw_cfg.yaml`. Our runs keep `run_info.json` and `wtw_cfg.yaml`, so they are not mistaken for legacy exports.

CONSTRAINTS:
- Change only: `scripts/train.py`, `wtw_isaaclab/learn/runner.py`, `wtw_isaaclab/learn/logger.py` (only if needed), `wtw_isaaclab/config/wtw_cfg.py`, the two new modules, and the test files named under TESTS.
- Training behavior for a fresh default run must not change apart from the extra files and the one extra curriculum record: no change to rollout, PPO update, RNG use, logging keys or checkpoint contents.
- Keep the checkpoint file names and formats, so existing runs still load and evaluate.
- Pure modules stay importable without isaaclab (`tests/unit/test_no_sim_imports.py` scans the package automatically).
- Do not weaken or remove an existing test; update an existing assertion only where this brief changes behavior, and say which.
- No new dependencies. Don't commit, push, create branches or edit git config. Never modify `third_party/`. Don't edit files under `docs/`.

TESTS (all CPU, seconds):
- New `tests/unit/test_provenance.py`: in a temporary git repository (skip the test if `git` is missing): clean tree, modified tracked file (dirty, digest changes with content), untracked file listed with its hash, ignored file not listed; a directory that is not a repository gives None fields and no exception; `package_versions` returns the six keys.
- `tests/unit/test_runner.py`:
  - a run of N iterations where `N - 1` is not a multiple of the dump period ends with a curriculum record at iteration `N - 1`; when it is a multiple there is exactly one record for it;
  - a failing write during `_save` (for example a patched `torch.jit.script` or `torch.save` that raises on the second checkpoint) leaves the previous `ac_weights_last.pt`, its sidecar and both `.jit` files intact and loadable;
  - a checkpoint at iteration 400 beside curriculum records at 0 and 500: loading the run directory restores record 0; without a sidecar the last record is restored;
  - `_restore_curriculum` rejects a record with a different grid, a different weights shape or a missing category;
  - `test_reference_resume` (WTW's released run) still passes.
- `tests/unit/test_train_config.py`: resuming `RELEASE` with no other option yields its own gravity range (±2 m/s²), and prints the notice; a legacy folder without `parameters.pkl` and without `--wtw_params` is an error; `--robot mini_cheetah --wtw_params <RELEASE>/parameters.pkl` is an error; `--robot mini_cheetah` with a legacy export is an error; existing resume tests unchanged.
- `tests/unit/test_config.py`: `validate_robot` accepts Go1 with the actuator network and Mini Cheetah with PD, rejects Mini Cheetah with `actuator_net`.
- New `tests/unit/test_deploy_export.py`: the export is plain builtins and unpickles without numpy or torch types; load the pinned upstream `LCMAgent` and `HistoryWrapper` (stub `lcm` and the `lcm_types` modules in `sys.modules`, and pass a fake state estimator and command profile) on our export for `go1_cfg()`: construction succeeds, `get_obs()` returns shape `(1, 70)` and the history wrapper's observation history has width 2100. If the upstream classes cannot be imported with simple stubs, fall back to a static check: every `cfg[...]` subscript chain read in those upstream files resolves in the export; say in the report which approach you used. Also test the `python -m` backfill on a temporary run directory, including the refusals.
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` (all must pass).

DONE WHEN:
- All unit tests pass; no existing test weakened or removed.
- A resumed WTW export trains with its own parameters without extra flags, and a resume can no longer pair a model with a newer or differently shaped curriculum.
- The upstream deploy reader accepts our `parameters.pkl` in the offline test (or the static fallback passes and you explain why the full test was not possible).

REPORT BACK: files changed; commands run with results; the keys you added for the deploy reader and their values; which existing assertions you changed and why; anything skipped or uncertain.
