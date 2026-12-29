# X1a: a switch that clears the observation history at an episode reset (off by default)

TASK: Add one setting, `env.reset_history_on_episode_reset`, default `False`. With the default, training, evaluation and every tool behave exactly as they do today (WTW's behaviour). With `True`, an environment's 30-step observation history is cleared when its episode ends, so the policy never sees observations of the previous episode. Make the frozen-checkpoint tool use the same switch for its `--history clear` mode.

This is a deliberate deviation from WTW, approved by the repo owner on 2026-12-23 for experiments. It must be impossible to turn on by accident and it must be recorded in every run that uses it.

## CONTEXT

- Repo: WTW ported to IsaacLab 3.0. Read `AGENTS.md` first.
- WTW keeps the observation history across per-environment resets: `third_party/walk-these-ways/go1_gym/envs/wrappers/history_wrapper.py:32` defines `reset_idx` with the authors' comment "it might be a problem that this isn't getting called!!", and nothing in training calls it. The port reproduces that (`wtw_isaaclab/envs/history.py`, `wtw_isaaclab/envs/wtw_env.py::_reset_idx`, comment `# WTW-QUIRK: clear lag, retain actuator-net and observation histories.`; `docs/WTW_TRAINING_EXPLAINED.md` §16 item 4).
- Measured consequence (`docs/ISSUES_LOG.md`, NOTE-A4): late in training a policy that sees its own fall in the history falls again. With frozen weights of checkpoint 24,000: 5,689 falls with the history kept, 758 with it cleared.
- Order of events in one `step` of `WtwLocomotionEnv` (IsaacLab `DirectRLEnv.step`): physics, `_get_dones`, `_get_rewards`, `_reset_idx(ids of ended episodes)`, then `_get_observations()`, which calls `self.history.update(obs)` with the first observation of the new episode.
- **Aliasing, the main trap.** `ObservationHistory.update` builds a new tensor with `torch.cat` and returns it. The runner hands that tensor (a slice of it) to PPO, which keeps a reference, not a copy: `wtw_isaaclab/learn/ppo.py:52` `self.transition.observation_histories = obs_history`. PPO copies it into the rollout storage only after the next `env.step` (`rollout_storage.py:64`). `_reset_idx` runs inside that `env.step`, while `self.history.obs_history` is still the tensor PPO holds. Zeroing rows of it in place would overwrite the input of the last step of the ended episode before PPO stores it, and the stored input would no longer match the stored action and log-probability. `ObservationHistory.reset_idx` writes in place today, which was harmless because training never called it.
- The frozen-checkpoint tool (`scripts/diagnose_checkpoints.py`, slices A3b and A3c) has `--history {keep,clear,both}`. `clear` zeroes the whole row after each step with `env.history.reset_idx(dones.nonzero().flatten())`, so the first policy input of a new episode is all zeros.

## CHANGES

1. **`wtw_isaaclab/config/wtw_cfg.py`**: `EnvCfg.reset_history_on_episode_reset: bool = False`, with a `# DEVIATION:` comment that names WTW's file and line above and says the default is WTW's behaviour.

2. **`wtw_isaaclab/envs/history.py`**: clearing rows must not change any tensor that `update()` returned earlier. After `reset_idx(env_ids)`: `obs_history` has zeros in rows `env_ids` and the old values in every other row, and the tensor object that was `obs_history` before the call (and any view of it) still holds its old values. Replace the buffer; do not write into the published one. Empty `env_ids` is a no-op. Update the docstring and keep a `# WTW-QUIRK:` comment that says WTW's training never clears rows and the port does so only when the switch is on. `reset()` (the full reset) stays as it is.

3. **`wtw_isaaclab/envs/wtw_env.py::_reset_idx`**: when `self.wtw.env.reset_history_on_episode_reset` is true, clear the history rows of `env_ids`. Nothing else changes. No random number is drawn, and with the switch off no new tensor operation runs. The history of a reset environment after the step is then 29 zero observations followed by the first observation of the new episode, the same content the policy gets at the start of training after the full reset and the explicit `get_observations()`. Update the WTW-QUIRK comment in `_reset_idx` to say what the switch does. The actuator-network history and every other buffer keep WTW's behaviour.

4. **`scripts/train.py`**: option `--reset_history_on_episode_reset` / `--no-reset_history_on_episode_reset` (`argparse.BooleanOptionalAction`, default `None`).
   - `None`: keep the resolved config's value (`False` for a fresh run, the parent run's value on `--resume`).
   - Given: set `cfg.env.reset_history_on_episode_reset` after the parent's saved settings and `--wtw_params` are applied. On `--resume` a changed value must appear in `changed_keys` (and so in the "Changed resume keys" line and in `run_info.json`) like any other changed key.
   - The value is written to the run's `wtw_cfg.yaml` as part of the config. A parent `wtw_cfg.yaml` without the key resolves to `False`.
   - When the resolved value is true, print one line before the simulator starts: `DEVIATION from WTW: observation history is cleared at episode resets (env.reset_history_on_episode_reset)`.

5. **`wtw_isaaclab/learn/deploy_export.py`**: `deploy_parameters()` leaves the key out of the exported `Cfg.env` (it is a training-only setting that the robot-side code does not know), so the exported file of a run with the switch off is the same as today.

6. **`scripts/diagnose_checkpoints.py`**: `--history` now selects the environment's switch, and the tool no longer clears rows itself.
   - `keep`: the scene is built with `env.reset_history_on_episode_reset = False`, whatever the run's `wtw_cfg.yaml` says.
   - `clear`: the scene is built with it `True`. Remove the call `env.history.reset_idx(...)` from `rollout()`.
   - The shared `cfg` object must not be mutated between rollouts in a way that leaks from one history mode to the next (use a copy per rollout).
   - Help text and the `rollout`/`diagnose` docstrings say that `clear` is the environment switch (the first input of a new episode is 29 zero observations and the first observation). `provenance` gains `history_clear: "env.reset_history_on_episode_reset"`. A report written with the default `--history keep` keeps every other key and value it has today.

## CONSTRAINTS

- Change only: `wtw_isaaclab/config/wtw_cfg.py`, `wtw_isaaclab/envs/history.py`, `wtw_isaaclab/envs/wtw_env.py`, `wtw_isaaclab/learn/deploy_export.py`, `scripts/train.py`, `scripts/diagnose_checkpoints.py`, and the test files named under TESTS (including `tests/unit/test_diagnostics.py`, for the one test named there). If another file must change, stop and say why in the report instead of changing it.
- Out of scope, do not touch: `scripts/evaluate.py`, `scripts/play.py`, `scripts/check_curves.py`, `wtw_isaaclab/eval/eligibility.py`, `wtw_isaaclab/learn/ppo.py`, `rollout_storage.py`, `runner.py`, `vec_env.py`, the acceptance documents, anything under `third_party/`.
- With the switch off, behaviour is identical to today, bit for bit: the same tensor operations in the same order, the same random draws, the same files written apart from the new key `reset_history_on_episode_reset: false` in `wtw_cfg.yaml`.
- No new dependencies. No `isaaclab`/`isaacsim`/`omni`/`pxr`/`carb` import in pure modules or unit tests. Don't commit, push, create branches or edit git config.
- Don't remove, skip or weaken an existing assertion. If an existing assertion contradicts this brief, say so in the report.
- Do not run GPU jobs (`tools/gpu_bridge.py`); the planner runs them. Write the simulator tests so that they can be run with `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q`.

## TESTS

Unit (`~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`, must pass):

- `tests/unit/test_history.py`: (a) after `update`, `reset_idx(ids)`, the tensor returned by that `update` is unchanged, the new `obs_history` has zero rows `ids` and equal other rows; (b) the next `update(obs)` gives, for rows `ids`, zeros followed by `obs`, and for the other rows the usual shift; (c) empty `ids` changes nothing. Keep the existing assertions of `test_history_rollover_and_resets`, adapting only what the non-in-place behaviour makes necessary (say which lines in the report).
- A PPO-level regression test for the aliasing trap (in `tests/unit/test_ppo.py` or `tests/unit/test_vec_env.py`, whichever has the closer fixtures): a small fake environment that owns a real `ObservationHistory` and, in `step`, clears the rows of finished environments and then calls `update`, as the simulator environment does. Run `alg.act(...)`, `env.step(...)`, `alg.process_env_step(...)` for a few steps with at least one reset, and assert that every stored `observation_histories[t]` equals a clone of the history the policy was given at step `t`. The test must fail if `reset_idx` writes into the published tensor (check this once by hand and say so in the report).
- `tests/unit/test_config.py`: the default is `False` for Go1, Go2 and Mini Cheetah; `test_effective_training_config` exempts exactly this one key from the comparison with WTW's `Cfg` and asserts that WTW's `Cfg.env` has no such attribute; YAML round trip keeps the value; `apply_params` with a saved mapping that lacks the key keeps `False`, and with `true` sets it.
- `tests/unit/test_train_config.py`: fresh run without the option resolves to `False`; with the option to `True` and the written `wtw_cfg.yaml` has `true`; resume of a parent without the key plus the option gives `changed_keys == ["env.reset_history_on_episode_reset"]`; resume of a parent that has `true` without the option stays `True` with no changed key; `--no-reset_history_on_episode_reset` on that parent gives `False` and lists the key as changed.
- `tests/unit/test_deploy_export.py`: the export of a config with the switch on has no `reset_history_on_episode_reset` key and equals the export of the same config with the switch off.
- `tests/unit/test_diagnostics.py::test_rollout_next_policy_input` (added to the allowed files on 2026-12-23 after Codex's question): this test encodes slice A3c's definition of `clear`, an all-zero first input, which this brief replaces. Keep the parametrization over `keep` and `clear`. Make the mock environment behave as the simulator environment does: when its config has the switch on, its `step` clears the history rows of the finished environments before it calls `update`; the test sets the switch on the mock the way the tool sets it on the scene for each mode. Change only the expectation for `clear`: the two finished rows are `[0, 1]` (zeros, then the first observation of the new episode) instead of `[0, 0]`; the continuing row stays `[1, 1]`. The `keep` expectations and the other assertions of the test stay. Change nothing else in this file.
- `tests/unit/test_final_policy.py` (where the tool's `--history` handling is tested today): `keep` builds its scene config with the switch off even when the run's `wtw_cfg.yaml` has it on; `clear` builds it with the switch on; `both` does not leak the value from one rollout to the next; `provenance["history_clear"]` is present.

Simulator (written by you, run by the planner):

- `tests/sim/test_env.py`, new test, Go1 is enough: build the environment with the switch on, step a few times with random actions, keep a reference `published = env.obs_history` and a clone of it, force the episodes of two environments to end at the next step by the timeout path (set their episode counters so that `_get_dones` reports a timeout; read `wtw_isaaclab/envs/state.py::time_outs` for the exact condition), step once, and assert: the two environments were reset; `published` still equals its clone; for the two environments the new history is zeros in the first 29 × 70 columns and equals the returned policy observation in the last 70; for all other environments the first 29 × 70 columns equal the clone's last 29 × 70 columns.
- The same forced reset with the switch off: for the two reset environments the first 29 × 70 columns equal the clone's last 29 × 70 columns (the history spans the reset, WTW's behaviour).
- `tests/sim/test_eval.py::test_frozen_checkpoint_replay` keeps its assertions (`keep` equals the default run exactly; the first-episode cohort of `clear` equals that of `keep`). Change it only if the new `provenance` key requires it.

## DONE WHEN

- The unit suite passes and the listed tests exist.
- `scripts/train.py --help` and `scripts/diagnose_checkpoints.py --help` show the options as described.
- With the switch off there is no behavioural difference to the code before this slice (state in the report how you convinced yourself).

## REPORT BACK

The files you changed, the commands you ran with their results, the hand check of the aliasing test, any existing assertion you had to adapt and why, and anything you skipped or were not sure about.
