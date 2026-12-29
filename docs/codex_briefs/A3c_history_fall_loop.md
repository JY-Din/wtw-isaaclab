# A3c: does the uncleared observation history sustain the falls? (frozen-checkpoint tool only)

TASK: Extend the frozen-checkpoint tool so that it can test one hypothesis about the late training shift of the Go1 run: after the shift, a fall is followed by more falls in the same environment because the 30-step observation history is not cleared at an episode reset (WTW-QUIRK, WTW_TRAINING_EXPLAINED §16 item 4). Add (1) an intervention that clears the history of an environment when its episode ends and (2) reductions that show whether falls cluster in a few environments right after earlier falls. Training code does not change.

## CONTEXT

- Repo: WTW ported to IsaacLab 3.0. Read `AGENTS.md` first. The tool is `scripts/diagnose_checkpoints.py` with the pure reductions in `wtw_isaaclab/eval/diagnostics.py` (slice A3b, ISSUES_LOG NOTE-A3).
- First result of the tool (`runs/diag/go1_frozen_own_grid.json`: checkpoints 23,600 and 24,000 of `runs/go1/2026-12-17/train/161725.469534`, curriculum record 23,500, 4,000 envs, 3,000 steps, seed 1, sampled actions):

  | | 23,600 | 24,000 |
  |---|---|---|
  | reward per step, total | 0.00447 | 0.00468 |
  | falls / timeouts | 729 / 7,985 | 5,689 / 7,839 |
  | falls per 1,000 episodes, first episode of each environment | 82 | 70 |
  | falls per 1,000 episodes, later episodes | 85 | 568 |
  | mean length of later episodes (steps) | 948 | 470 |
  | share of env-steps with most actions on the clip | 0.0000 | 0.0152 |
  | largest absolute action mean | 44 | 125 |

  The extra falls at 24,000 are spread evenly over the four gaits and the three speed bins (404 to 490 per 1,000 episodes in every stratum).
- What separates the first episode from later ones: `WtwVecEnv.reset()` returns an all-zero history, while a per-environment reset inside `step` leaves the history of the ended episode in place (`wtw_isaaclab/envs/history.py`, `ObservationHistory.reset_idx` is never called in training; WTW `go1_gym/envs/wrappers/history_wrapper.py`). 1.5% of env-steps saturated and about 5,000 extra falls in 3,000 steps fit 60 to 80 environments falling every 36 to 48 steps, just over the 30-step history. This is a hypothesis, not a finding.
- In `rollout()` the tool steps the `WtwVecEnv` wrapper; the live history object is `env.history` (reads are forwarded to the environment). `obs["obs_history"]` returned by `step` is the tensor `env.history.obs_history`, created in inference mode, so an in-place change has to happen inside `torch.inference_mode()`.

## CHANGES

1. **`scripts/diagnose_checkpoints.py`: option `--history {keep,clear,both}`, default `keep`.**
   - `keep` is today's behaviour, bit for bit (WTW's training behaviour).
   - `clear`: after every `env.step`, zero the history rows of the environments whose episode ended in that step (`dones`), before the next policy call, with `env.history.reset_idx(ids)`. The policy's first input of a new episode is then the all-zero history that the first episode of a rollout starts from. Nothing else differs: same seed, same scene construction, same random draws (the clearing draws no random numbers).
   - `both`: every (policy, action mode) is rolled out once per history mode, each in a fresh scene with the same seed.
   - Every result carries `history: "keep" | "clear"`; `provenance` records the requested modes; `display` prints one block per history mode. A report written with the default option keeps all its existing keys and values.

2. **`wtw_isaaclab/eval/diagnostics.py`: four new sections in `Diagnostics.summary()`** (pure torch/numpy, `None` plus `null_reasons` where a cell is empty, as the existing sections do):
   - `previous_outcome`: later episodes (not the first of an environment) split by how the previous episode of the same environment ended, `after_fall` and `after_timeout`: `episodes`, `falls`, `timeouts`, `falls_per_1000_episodes`, mean `episode_length`.
   - `fall_length_hist`: counts of fall-ended episodes by length in steps, bins `1-10`, `11-20`, `21-30`, `31-45`, `46-60`, `61-120`, `121-300`, `301+`, separately for `first`, `after_fall` and `after_timeout`.
   - `falls_per_env`: number of environments with `0`, `1`, `2-4`, `5-19`, `20-49`, `50+` falls; the share of all falls that comes from the 1% and from the 5% of environments with the most falls; the longest run of consecutive fall-ended episodes in one environment (maximum over environments, and the number of environments whose longest run is at least 5).
   - `by_episode_step`: `clipped_action_share` and `majority_saturated_env_share` by the step within the episode, bins `1-5`, `6-30`, `31-60`, `61+`, separately for `first`, `after_fall` and `after_timeout` episodes. Use the same definitions of the two shares as the existing `all_steps` section.
   Whether an episode ended by a fall or a timeout is decided exactly as the existing `episodes` section decides it.

3. **Tests.**
   - `tests/unit/test_diagnostics.py`: one test per new section with a hand-built sequence of steps whose expected numbers are written out (for example 3 environments, one of which falls three times in a row after a first timeout); one test that the existing sections are unchanged by the new bookkeeping (same input, same old keys and values as before).
   - `tests/unit/test_diagnostics.py` or `tests/unit/test_final_policy.py` (wherever the script's CPU-side parts are tested now): argument parsing of `--history`, and that `prepare()` records the modes.
   - `tests/sim/test_eval.py::test_frozen_checkpoint_replay`: add a run with `--history both`; assert that both modes are present for each policy, that the `keep` results equal the results of a run without the option, and that the `clear` results differ from `keep` in no key of the `first`-episode cohort (the first episode of every environment never sees a reset before it starts). If that last assertion turns out not to hold exactly for a reason you can name (for example a shared random stream), say so in the report instead of weakening it silently.

## CONSTRAINTS

- Change only: `scripts/diagnose_checkpoints.py`, `wtw_isaaclab/eval/diagnostics.py`, `tests/unit/test_diagnostics.py`, `tests/unit/test_final_policy.py`, `tests/sim/test_eval.py`.
- Do not touch `wtw_isaaclab/learn/`, `wtw_isaaclab/envs/`, `scripts/train.py`, `scripts/evaluate.py` or anything else: GPU jobs that import them are queued and running while you work.
- `wtw_isaaclab/eval/diagnostics.py` stays free of `isaaclab`/`isaacsim` imports.
- **Do not run GPU jobs in this slice** (no `tools/gpu_bridge.py run`). The reviewer runs the simulator test and the diagnostic.
- No new dependencies. Do not commit, push, create branches or edit git config. No skip or xfail.

## TESTS

- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` (477 passed before this slice; all must pass).
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python scripts/diagnose_checkpoints.py --help` (CPU only; shows the new option).

## DONE WHEN

- `--history keep` reproduces today's report keys and values; `clear` and `both` work as described.
- The four new sections are in every result and are covered by unit tests with written-out expectations.
- Only the five listed files changed.

## REPORT BACK

The files you changed, the commands you ran with their results, the exact definition you used for each new number, and anything you skipped or were not sure about.
