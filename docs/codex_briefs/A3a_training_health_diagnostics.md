# A3a: training-health diagnostics, regime flags in the curve report, finite-check fix

TASK: Add diagnostics that make a training run explain itself, without changing training. Three parts: (1) extra log keys from the learner and the env, (2) report-only "regime" flags in the curve report, (3) a small defect fix in the curve scorer. Everything here runs on the CPU except one simulator test that you write but cannot run.

## CONTEXT
- Repo: port of Walk-These-Ways (WTW) to IsaacLab 3.0. Read `AGENTS.md` first. WTW's code is the spec; training behaviour must stay exactly as it is.
- Why: `docs/audits/2026-12-23_replication_triage.md` (read it; findings M-03 to M-07 and M-14). Both WTW's run and ours leave a healthy regime late in training, and the log cannot say why: it has no learning rate, no KL, no count of clipped actions, no episode length, no fall count, and its `train/episode/*` rows are an unweighted mean over steps of the mean over environments that reset on that step (the previous value is stored again on steps without a reset).
- Relevant files:
  - `wtw_isaaclab/learn/ppo.py`: `act`, `process_env_step`, `_adjust_learning_rate` (the KL rule), `update`.
  - `wtw_isaaclab/learn/runner.py`: `learn` (rollout loop, `self.logger.store_metrics`, `log_metrics_summary` every `log_freq` iterations).
  - `wtw_isaaclab/learn/logger.py`: `store_metrics` appends samples, `log_metrics_summary` writes the mean of each key as `<key>/mean` to `metrics.jsonl` and TensorBoard.
  - `wtw_isaaclab/learn/vec_env.py`: `step` returns `dones` and puts `time_outs` (WTW's published, possibly stale mask) and `time_outs_live` (this step's timeouts) in the infos.
  - `wtw_isaaclab/learn/actor_critic.py`: `act`, the adaptation module (the "estimator") whose output is the actor's latent input.
  - `wtw_isaaclab/learn/config.py`: `RunnerCfg`.
  - `wtw_isaaclab/envs/wtw_env.py`: reset summaries (`self.extras["train/episode"]`, lines 355-377) and reward accumulation; `wtw_isaaclab/envs/rewards.py` (pure).
  - `wtw_isaaclab/eval/curves.py`, `scripts/check_curves.py`: curve scoring and its JSON report.

## CHANGES

### 1. Health keys in the training log
Add `health_metrics: bool = True` to `RunnerCfg`. When it is on, each summary row gets extra keys under the prefix `train/health/` (the logger adds `/mean`). When it is off, the log is exactly what it is today.

Put the pure reductions in a new module `wtw_isaaclab/learn/health.py` (torch only, no isaaclab imports) so they can be unit-tested with scripted inputs. Accumulate on the training device and convert to Python numbers once per iteration: no `.item()`, `float()` or `.cpu()` per step or per minibatch beyond what the code already does. Never write NaN: leave a key out of that iteration when it has no samples.

Stored once per PPO update:

| Key | Meaning |
|---|---|
| `learning_rate` | Main optimizer's rate after the update |
| `learning_rate_min`, `learning_rate_max` | Extremes over that update's minibatch steps |
| `kl_mean` | Mean over the minibatch steps of the KL value the adaptive rule uses |
| `kl_max` | Largest of those minibatch values |
| `kl_sample_max` | Largest per-sample KL seen in the update |
| `grad_norm`, `grad_norm_max` | Mean and maximum total gradient norm before clipping (the value `clip_grad_norm_` returns) |
| `action_std` | Mean of the learned standard deviation after the update |

Stored once per rollout, over all training environments and all steps of the rollout:

| Key | Meaning |
|---|---|
| `clipped_action_share` | Share of sampled action components with magnitude at or above `normalization.clip_actions` |
| `clipped_mean_share` | The same for the action means |
| `saturated_env_share` | Share of environment steps with at least one clipped sampled component |
| `action_mean_abs_max` | Largest action-mean magnitude |
| `latent_abs_max`, `latent_abs_mean` | Largest and mean magnitude of the estimator's output used by `act` (no second forward pass) |
| `step_reward` | Mean reward per environment step as the env returned it (before PPO's timeout bootstrap) |
| `falls`, `timeouts` | Episodes that ended in the rollout by termination, and by timeout (`time_outs_live`) |
| `episode_length` | Mean length in policy steps of the episodes that ended in the rollout (omit if none ended) |
| `reset_steps` | Number of steps in the rollout on which at least one training environment reset |
| `stale_timeout_bootstraps` | Environment steps on which the published `time_outs` mask added a bootstrap although that environment did not reset on that step |
| `step/rew_<term>` | For every reward term: mean scaled contribution per environment step over all training environments (the quantity that is added to `episode_sums` each step) |
| `episode/rew_<term>` | For every reward term: mean episode sum over the episodes that ended in the rollout, each episode weighted equally (omit if none ended) |

For the last two the env has to publish a little more. Add, next to the existing reset summary, two small dictionaries in the extras: one written on every step with the per-term mean over training environments of that step's scaled reward term, one written only on a step with a reset holding the number of training environments that reset, the sum of their episode lengths and the per-term sum of their episode sums. The second must be absent on steps without a reset, so the runner can tell fresh from stale. Choose the names; document them in the env's docstring.

Hard requirements:
- The legacy dictionary `extras["train/episode"]`, its keys, its values and its persistence across steps stay exactly as they are. Every existing key in `metrics.jsonl` keeps its value bit for bit.
- No diagnostic may draw random numbers, run an extra forward pass of a module that samples, change a tensor the learner uses, or reorder floating-point operations on the training path.
- `# DEVIATION:` comment at each addition (WTW has none of this).

### 2. Regime flags in the curve report (report only)
In `wtw_isaaclab/eval/curves.py`, compute for the run and for the reference log a `regime` section, and have `scripts/check_curves.py` put it in the JSON report and print it. These indicators are descriptive. They must not change `checks` or `overall_status`, and the report must say so in a `note` field.

- `clip_onset`: first iteration of the last uninterrupted sequence of rows, running to the last row, in which `min_action` and `max_action` both sit on the clip limit (take the limit from the run's config when available, else 10; tolerance 1e-3). `null` if the last row is not clipped.
- `joint_limit_onset`: first iteration of the last uninterrupted sequence, running to the last row, with `rew_dof_pos_limits < -1`. `null` if none.
- `tracking_drop`: first iteration after 4,000 that starts 10 successive rows with `rew_tracking_lin_vel < 11`. `null` if none.
- `excursions`: list of `[start, end]` for earlier maximal sequences of at least 10 successive rows with both action extremes on the clip limit that ended before `clip_onset` (or before the last row when there is no onset).
- `censored`: true for each of the first three when the sequence reaches the last row (it always does by construction for the first two; keep the field so a reader does not read an onset as a completed event).

Expected values on the three Go1 logs, from the audit (use them in tests that skip when the files are absent): WTW's release 7,140 / 7,430 / 7,710; `runs/go1/2026-12-14/train/093259.552543` 21,310 / 21,650 / 21,840; `runs/go1/2026-12-17/train/161725.469534` 23,850 / 23,880 / 23,920. The Mini Cheetah run `runs/mini_cheetah/2026-12-18/train/040843.006444` has no `clip_onset`. If your definitions give other numbers, report the numbers and the reason instead of tuning the definition to hit them.

### 3. `_finite_check` must not crash
`wtw_isaaclab/eval/curves.py::_finite_check` calls `math.isfinite` on every value. A JSON `null` (Python `None`), a string or a list raises `TypeError`. Make any value that is not a finite real number (bools excluded from "number") fail the check with a note naming the key and the iteration, without an exception. Rows with the new health keys must pass.

## CONSTRAINTS
- Only change: `wtw_isaaclab/learn/{ppo,runner,logger,config,actor_critic,vec_env}.py`, new `wtw_isaaclab/learn/health.py`, `wtw_isaaclab/envs/wtw_env.py`, `wtw_isaaclab/envs/rewards.py` (only if the per-step term means belong there), `wtw_isaaclab/eval/curves.py`, `scripts/check_curves.py`, and the test files under TESTS.
- Do not touch Go2 files (`wtw_isaaclab/eval/static_pickle.py`, `scripts/import_go2_reference.py`, `wtw_isaaclab/eval/{config,acceptance,report}.py`, Go2 tests), `scripts/{train,evaluate,play}.py`, docs, or anything under `third_party/`.
- No new dependencies. Pure modules stay free of isaaclab/isaacsim/omni/pxr/carb imports (`tests/unit/test_no_sim_imports.py`).
- Don't commit, stage, branch or change git config. No GPU jobs.
- Keep training behaviour and all existing log values unchanged. Match the existing code style.

## TESTS
- New `tests/unit/test_health_metrics.py`:
  - reductions on scripted inputs with hand-computed expectations: clipped shares, saturated share, falls and timeouts, episode length, `reset_steps`, `stale_timeout_bootstraps`;
  - a scripted reset schedule in which one early fall is followed by reset-free steps and later many simultaneous timeouts: the legacy reduction (as the runner and logger produce it today) and `episode/rew_<term>` differ, and each equals its hand-computed value;
  - no key is written when it has no samples, and no value is NaN.
- `tests/unit/test_runner.py` (or `test_ppo.py`): with the existing fake env, run at least 3 iterations twice from the same seed, once with `health_metrics=True` and once with `False`. Assert bitwise equality of every model tensor, of the main optimizer's learning rate, of `torch.get_rng_state()` at the end, and of every legacy key in every logged row. Assert that the health keys are present and finite in the first case and absent in the second.
- `tests/unit/test_curves.py`: regime flags on synthetic logs (onset, no onset, an excursion that recovers, a drop that starts before 4,000 and must be ignored) and on the real logs listed above (skip when absent); `checks` and `overall_status` of a scored report are identical with and without the `regime` section; `_finite_check` cases (`None`, string, list, bool, NaN, inf, valid rows with health keys).
- `tests/sim/test_train.py`: one `@pytest.mark.sim` test: a short Go1 training with health metrics on logs every health key finite, and the two new env dictionaries behave as specified (per-step one on every step, reset one only on reset steps). You cannot run it; write it so that I can.
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` and make it pass (422 passed before this slice).

## DONE WHEN
- All unit tests pass, including the bit-identity test.
- `scripts/check_curves.py --run_dir runs/go1/2026-12-17/train/161725.469534` still reports 15 pass and 1 marginal, overall `marginal`, and now prints the regime section.
- The full list of new keys is in `wtw_isaaclab/learn/health.py`'s module docstring.

REPORT BACK: the files you changed, the commands you ran with their results, the final key names, the regime values your code gives for the four logs, the measured overhead if you measured one, and anything you skipped or were not sure about.
