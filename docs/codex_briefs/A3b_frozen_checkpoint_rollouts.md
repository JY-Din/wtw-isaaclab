# A3b: frozen-checkpoint rollouts (evaluate any saved checkpoint; compare checkpoints under training conditions)

TASK: Build the tooling for the first experiment of `docs/audits/2026-12-23_replication_triage.md`: compare saved checkpoints of one run (first of all 23,600 and 24,000 of `runs/go1/2026-12-17/train/161725.469534`) with **no PPO updates**, so that a change in behaviour can be attributed to the weights alone. Two tools: (1) `scripts/evaluate.py --checkpoint`, (2) a new `scripts/diagnose_checkpoints.py`. You have no GPU: the reductions are pure and unit-tested; the simulator loops are thin and get a simulator test that I run.

## CONTEXT
- Read `AGENTS.md`, then the triage file above (M-03 to M-06, M-09, M-12) and Codex's audit section "Improvement plan", item D1, in `docs/audits/2026-12-23_gpt-6.3-astra_replication.md`.
- Slice A3a is in the tree and reviewed: `wtw_isaaclab/learn/health.py` (`HealthMetrics`: `step`, `kl`, `minibatch`, `summary`; key list in its docstring), the env's two extra dictionaries (`extras["train/health_step"]`: per-term mean over training environments on every step; `extras["train/health_reset"]`: `count`, `length_sum` and per-term sums, present only on steps with a reset), `WtwVecEnv.set_health_metrics`, `RunnerCfg.health_metrics`, and `regime()` in `wtw_isaaclab/eval/curves.py`. Reuse them; do not duplicate their logic and do not change their behaviour.
- Relevant files:
  - `scripts/evaluate.py`: `play_env`, `measure_suites`, `main`; `wtw_isaaclab/eval/{policy,rollout,metrics,final_policy,eligibility,config,report}.py`.
  - `wtw_isaaclab/eval/policy.py`: `JitPolicy` (loads the exported TorchScript pair), `jit_matches_weights` (shows how an `ActorCritic` is rebuilt from `parameters.yaml` and `wtw_cfg.yaml`), `checkpoint_iteration`.
  - `scripts/train.py`: how the registered training task and scene are built (`training_run`, `apply_scene_settings`, `WtwVecEnv`).
  - `wtw_isaaclab/learn/runner.py`: `load` and `_restore_curriculum` (restoring the curriculum record at or before an iteration from `curriculum/distribution.pkl`).
  - Run directories hold `checkpoints/ac_weights_<iteration:06d>.pt` every 400 iterations (plain state dicts, load with `weights_only=True`) and the TorchScript pair only for the last.

## CHANGES

### 1. A policy object built from a numbered state dict
In `wtw_isaaclab/eval/policy.py`, add a way to build an evaluation policy from `<run_dir>/checkpoints/ac_weights_<iteration>.pt` with the run's `parameters.yaml` and `wtw_cfg.yaml`, with the same call interface as `JitPolicy` (history in, action out, `latent` kept, `to(device)`, `sha256` of the weights file). It returns the student's mean action. Add an optional sampled mode: action = mean + std × standard normal noise from a `torch.Generator` the caller seeds (the checkpoint's `std` parameter); default is the mean. For the last checkpoint, mean mode must agree with the exported TorchScript pair (test this on CPU with the 16 seeded histories `jit_matches_weights` uses).

### 2. `scripts/evaluate.py --checkpoint <iteration>`
- New option `--checkpoint`: evaluate that numbered checkpoint of `--run_dir` instead of the exported pair. Error with a clear message if the file does not exist; list the available iterations.
- With `--final`, use the curriculum record at or before that iteration (existing `--distribution`/`--distribution_iteration` rules still apply when given) and mark the report's role as diagnostic, not acceptance, whenever the checkpoint is not the run's last. The acceptance path without `--checkpoint` must behave exactly as before, with identical report content.
- Record the checkpoint iteration and the weights' SHA-256 in the report's provenance.

### 3. New `scripts/diagnose_checkpoints.py` and pure `wtw_isaaclab/eval/diagnostics.py`
Roll several frozen policies out under training conditions and reduce the same transitions in three ways.

Command line:
- `--policy <run_dir>[:<iteration>|:last]`, repeatable, at least one. `last` uses the numbered last checkpoint. A run directory with only an exported pair (WTW's release) is allowed with `:last` and then only the mean arm exists (say so in the report).
- `--robot` (default from the first run's `run_info.json`), `--num_envs` (default 4000), `--steps` (default 3000 policy steps), `--seed` (default 1), `--actions sampled|mean|both` (default both), `--distribution <run_dir>` and `--distribution_iteration` (default: the first policy's run, the record at or before the smallest requested iteration), `--out`.

Conditions, the same for every policy and arm:
- The training task and scene of the robot, built from the first policy's `wtw_cfg.yaml` (training domain randomization, noise, pushes and command resampling as in training). One fresh scene per (policy, arm), same seed.
- Commands are drawn from the given curriculum record. **The curriculum weights must not change during the rollout**: assert at the end that they equal the loaded record. If the env has no switch for that, add one that defaults to today's behaviour, with a unit test in the pure module it lives in.
- No optimizer, no `Runner.learn`, no weight change: assert the weights' hash is the same before and after.
- Observation history and action history continue across resets exactly as in training (WTW semantics).

Report, per (policy, arm), from reductions in `wtw_isaaclab/eval/diagnostics.py` (torch only, no isaaclab imports):
- **All-step rates**: per reward term, the mean scaled contribution per environment step (from A3a's per-step dictionary); `clipped_action_share`, `saturated_env_share`, `action_mean_abs_max`, `latent_abs_max`; share of environments that are saturated on more than half of their steps.
- **Episodes**: falls, timeouts, falls per 1,000 episodes, mean episode length, and per term the mean episode sum with every episode weighted equally.
- **Legacy reduction**: what the training log would have shown for these transitions: the reduction of `wtw_env.py`'s reset summary followed by the runner's and logger's averaging in blocks of `24 × log_freq` steps (reuse the functions from A3a if they exist; otherwise put one shared implementation in a pure module and use it in both places without changing the training log).
- **Cohorts**: the first episode of each environment and all later episodes, separately, for the episode quantities.
- **Strata**: by curriculum category (the four gait categories) and by commanded |v_x| bin (below 1, 1 to 2, 2 and above, in m/s): falls per 1,000 episodes, mean episode length, and all-step means of `dof_pos_limits`, `collision`, `tracking_lin_vel`. The command of an environment can change inside an episode: attribute each step to the command active on that step, and each fall to the command active when it happened.
- **Provenance**: run directories, iterations, weights SHA-256, config hash, distribution run and iteration, seed, num_envs, steps, the code identity (as `scripts/evaluate.py` records it), and a `limits` list that states at least: random draws are paired only until the first reset that differs between two rollouts.
Print a compact table that puts the policies side by side for each arm, and write the JSON to `--out` (default `runs/diag/checkpoints_<timestamp>.json`). No NaN or infinity in the JSON: use `null` with a reason.

## CONSTRAINTS
- Only change: `scripts/evaluate.py`, new `scripts/diagnose_checkpoints.py`, `wtw_isaaclab/eval/policy.py`, new `wtw_isaaclab/eval/diagnostics.py`, `wtw_isaaclab/eval/{rollout,final_policy,eligibility,report}.py` if needed, the env or pure command/curriculum module only for the frozen-weights switch, and the test files under TESTS.
- Training behaviour, the acceptance evaluation path and every existing report stay unchanged. Health keys from A3a stay as they are.
- Do not touch Go2 files (`wtw_isaaclab/eval/static_pickle.py`, `scripts/import_go2_reference.py`), docs or anything under `third_party/`. Never read `third_party/walk-these-ways-go2`.
- Checkpoints are loaded only with `torch.load(..., weights_only=True)`; the only TorchScript files loaded are those the existing code already loads from trusted run directories.
- No new dependencies. Pure modules stay free of isaaclab/isaacsim/omni/pxr/carb imports.
- Don't commit, stage, branch or change git config. No GPU jobs.

## TESTS
- `tests/unit/test_diagnostics.py` (new): each reduction on scripted transitions with hand-computed expectations: all-step means, equal-episode means, the legacy reduction on a schedule with one early fall, reset-free steps and many simultaneous timeouts (the three reductions must differ and each must equal its expected value), cohorts, strata with a command change inside an episode, `null` for empty strata.
- `tests/unit/test_eval.py` or `tests/unit/test_final_policy.py`: checkpoint selection (missing iteration lists the available ones; `--final --checkpoint` picks the record at or before the iteration and gives role diagnostic; without `--checkpoint` the report is unchanged); the state-dict policy agrees with the TorchScript pair for the last checkpoint of a small synthetic run; sampled mode is reproducible for a seed and differs from the mean.
- Frozen-curriculum switch: a unit test in the pure module that the weights do not change when it is on and change as before when it is off.
- `tests/sim/test_eval.py`: one `@pytest.mark.sim` test that runs `diagnose_checkpoints` logic for two policies (the same tiny checkpoint twice is fine), 64 environments, 100 steps: identical inputs give identical reports, curriculum weights and model weights are unchanged, every reported number is finite or `null`. You cannot run it; write it so that I can.
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` and make it pass.

## DONE WHEN
- All unit tests pass.
- `python scripts/diagnose_checkpoints.py --help` and `python scripts/evaluate.py --help` work on the CPU (no simulator import at parse time).
- The acceptance report of an existing run is unchanged by this slice (show how you checked).

REPORT BACK: the files you changed, the commands you ran with their results, the exact commands I should give the GPU runner for (a) checkpoints 23,600, 24,000, 24,999 and 20,000 of the fresh Go1 run plus WTW's release, and (b) the fixed suites on checkpoint 23,600, with your estimate of GPU minutes; and anything you skipped or were not sure about.
