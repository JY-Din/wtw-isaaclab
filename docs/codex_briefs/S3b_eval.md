# Codex brief S3b: policy evaluation (play.py, evaluate.py, eval_pretrained_wtw.py)

TASK: Add the evaluation side of the pipeline:
- a loader for WTW-format TorchScript policies (WTW's released policy and our own runs);
- a fixed-command rollout with the metrics defined in `docs/ACCEPTANCE_METRICS.md`;
- three scripts:
  - `scripts/play.py`: a port of WTW's `scripts/play.py`;
  - `scripts/eval_pretrained_wtw.py`: runs WTW's released Go1 policy in our env and writes the parity JSON for ACCEPTANCE §2;
  - `scripts/evaluate.py`: the same metrics for our own runs, plus the `max_trot_speed` sweep.

S3b measures parity; it does not fix it. If the released policy fails checks in our env, report the
numbers. Do not change env physics, rewards or configs to make them pass.

CONTEXT:
- Read `AGENTS.md`, then:
  - `docs/ACCEPTANCE_METRICS.md`: the metric definitions, the standard eval command, and the tables in §2 and §5;
  - `docs/MIGRATION_PLAN.md` §4-5.
- Spec (read-only): `third_party/walk-these-ways/scripts/play.py`.
  - `load_policy`: `latent = adaptation_module(obs_history)`; `action = body(cat(obs_history, latent))`.
  - It loads the run's `parameters.pkl` onto `Cfg`, then turns DR off, fixes lag 6 and forces actuator_net.
  - Before every `env.step` it overwrites `env.commands[:, 0:13]`.
  - Gaits θ = (phase, offset, bound), written to commands 5:8: pronking (0,0,0), trotting (0.5,0,0),
    bounding (0,0.5,0), pacing (0,0,0.5). Duration 0.5 goes in command 8.
  - It plots measured vs commanded v_x and the joint positions.
- WTW's released run (read-only): `third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/`.
  It has `parameters.pkl` and `checkpoints/{body_latest,adaptation_module_latest}.jit`. The reviewer
  checked that both jit files load on torch 2.11 CPU: obs_history (N,2100) → latent (N,2), then body → actions (N,12).
- Already in the repo after S3a (read it before starting):
  - `wtw_isaaclab/learn/vec_env.py` (`WtwVecEnv`, with attribute pass-through to the env);
  - `wtw_isaaclab/config/wtw_cfg.py` (`apply_params(cfg, params) -> (new_cfg, ignored_keys)`, `play_cfg`,
    `go1_cfg`, `mini_cheetah_cfg`). There is no shared `parameters.pkl` loader: `train.py` calls
    `pickle.load` directly, which works in the GPU process. The pickle holds CUDA tensors (unused terrain
    origins), so a CPU-only load needs them mapped to the CPU. See how `tests/unit/test_config.py::test_pretrained_params`
    does it; your sandbox has no GPU;
  - `scripts/train.py`, whose run dir holds `run_info.json`, `wtw_cfg.yaml` and `checkpoints/`;
  - `wtw_isaaclab/app_utils.py` (`arm_exit_watchdog`).
  Reuse these; don't duplicate them.
- Env: `wtw_isaaclab/envs/wtw_env.py`.
  - Command order (`wtw_isaaclab/envs/commands.py::_DIMENSIONS`, the same as WTW): 0 vx, 1 vy, 2 wz,
    3 body_height, 4 gait_frequency, 5 phase, 6 offset, 7 bound, 8 duration, 9 footswing_height,
    10 pitch, 11 roll, 12 stance_width, 13 stance_length, 14 aux_reward_coef.
  - Commands are resampled inside `step` (`_get_dones`) every `commands.resampling_time` seconds and on reset.
  - After a step the env exposes `base_lin_vel`, `base_ang_vel` (body frame), `commands`,
    `contact_forces` (indexed by `feet_indices`), `foot_velocities` and `desired_contact_states`.
  - The env resets terminated rows inside `step`, so their post-step state belongs to the new episode.
- Pure reward terms in `wtw_isaaclab/envs/rewards.py` (`_reward_tracking_lin_vel`, `_reward_tracking_ang_vel`,
  `_reward_tracking_contacts_shaped_force`, `_reward_tracking_contacts_shaped_vel`) read only attributes
  of their `state` argument.
- Launcher: `add_launcher_args` adds `--visualizer/--viz` (e.g. `--viz kit` opens the GUI when the user
  runs a script directly). Without it the script runs headless, which is how the GPU runner runs it.

CHANGES:

1. New pure package `wtw_isaaclab/eval/` (no isaaclab/isaacsim/omni/pxr/carb import, CPU-testable):
   - `policy.py`: `load_jit_policy(checkpoint_dir, device) -> Callable[[dict], Tensor]`.
     - It is WTW's `load_policy`. `# DEVIATION:` it runs on `device` instead of moving obs to the CPU.
     - It also exposes the last latent, like WTW's `info["latent"]`.
     - Works for WTW's released checkpoints and for `Runner`'s exports.
   - `commands.py`:
     - Index constants from `_DIMENSIONS`. Don't hard-code a second copy: derive them, or test that
       they agree.
     - The gait θ table (play.py names and values).
     - `standard_command(gait, vx, vy=0, wz=0, frequency=3.0, ...) -> Tensor(15)` with ACCEPTANCE's
       standard values:
       - duration 0.5, body height 0, footswing 0.08 m, pitch 0, roll 0;
       - stance width 0.25 m and stance length 0.40 m;
       - aux_reward_coef: the midpoint of the cfg range. play.py leaves it at its sampled value;
         note that as a `# DEVIATION:`.
   - `metrics.py`: `EpisodeMetrics`, one fixed-command episode for N envs, updated once per policy step
     with the post-step env state, `dones` and `time_outs`.
     - Per step, with the same definitions as ACCEPTANCE:
       - `r_vxy` and `r_wz`: the reward functions above;
       - `r_cf` and `r_cv`: 1 + the raw shaped-contact reward functions above;
       - `contact_agreement`: F_z > 1 N vs `desired_contact_states` > 0.5, per foot;
       - `vx_abs_err` = |v_x − v_x,cmd| and `vx`.
     - Use the reward functions themselves (pass any object with the needed attributes), so the
       definitions cannot drift from training.
     - Masking:
       - a row counts on a step only if it has been alive since the episode start and is not done on this step;
       - a non-timeout done ends the row as "terminated";
       - a timeout ends it as survived.
     - `summary()`:
       - each metric is averaged per env over its counted steps, then over the envs that have at least one;
       - `vx_err` and `mean_vx` use only steps at t ≥ `settle_s` (default 5 s, so the last 15 s of 20 s);
       - `survival` = fraction of envs not terminated;
       - also report `num_envs`, `steps` and the number of counted envs.
   - `acceptance.py`:
     - Suite definitions (gait, vx, vy, wz, frequency) and check rows (suite, metric, op, threshold,
       reference text), transcribed from ACCEPTANCE §2 for Go1 and §5 (trot and per-gait rows) for
       Mini Cheetah;
     - `evaluate_checks(results) -> list[dict]` with a pass flag per row, and an overall flag.
     The §2 suites are:
     - each of the 4 gaits at vx 1.0;
     - trot at vx 2.0;
     - trot with vx 0.5 and wz 1.0.
   - `rollout.py`: `run_fixed_command(env, policy, command, steps, settle_s) -> dict`.
     - Takes a `WtwVecEnv`.
     - `reset()`, then each step: write the command into `env.commands` in place (WTW play order:
       before `step`), get actions under `torch.inference_mode()`, step, then update `EpisodeMetrics`.
     - Returns `summary()`.
     - `max_trot_speed(env, policy, speeds=(1.0, 1.5, ..., 3.5), frequency=4.0, ...)`, defined as in ACCEPTANCE.

2. Shared config for evaluation, in `wtw_isaaclab/eval/` or `wtw_cfg.py`:
   - Start from the run's own config: WTW's `parameters.pkl` via `apply_params`, or our run's `wtw_cfg.yaml`.
   - Then `play_cfg`, then `env.num_envs = N`.
   - Then `commands.resampling_time` beyond the episode length. `# DEVIATION:` play.py lets the env
     resample, so the policy sees one random command every 10 s; a 20 s fixed-command evaluation
     must not.
   - Record every override in the JSON.

3. `scripts/eval_pretrained_wtw.py`:
   - Args:
     - `--run_dir` (default: the released run above);
     - `--num_envs` (default 256);
     - `--episode_s` (default 20.0);
     - `--suites` (comma list, default all of §2);
     - `--out` (default `runs/eval/pretrained_wtw_<YYYYmmdd-HHMMSS>.json`);
     - `--strict` (exit 1 if any check fails; otherwise exit 0 once the evaluation completes);
     - launcher args.
   - One env (Go1 play task, cfg from item 2), every suite run in turn.
   - JSON contents:
     - provenance: run dir, sha256 of both jit files, our git commit, argv, ignored `parameters.pkl` keys,
       the overrides from item 2, dt, steps;
     - per-suite command vector and `summary()`;
     - the check rows and the overall pass flag.
   - Print a readable table of the checks.
   - Arm `arm_exit_watchdog` before leaving `launch_simulation`, as in `train.py`.

4. `scripts/evaluate.py`: the same pipeline for our runs.
   - `--run_dir` (required): robot from `run_info.json`, config from `wtw_cfg.yaml`, policy from
     `checkpoints/`. `--checkpoint_dir` overrides the policy location.
   - Go1 uses the §2 checks; Mini Cheetah uses §5.
   - `--max_trot_speed` adds the sweep.
   - Same JSON layout and output default (`runs/eval/<robot>_<timestamp>.json`).
   - Never write into the run dir or into `third_party/`.
   - Table 4's in-distribution protocol and the control-response checks (ACCEPTANCE §4) are out of
     scope (S5). Say so in the help text.

5. `scripts/play.py`: a port of WTW's play.py.
   - `--run_dir` (default: the released run), `--robot` (default from the run, else go1).
   - Command args with play.py's defaults: vx 1.5, vy 0, wz 0, body height 0, frequency 3.0,
     gait trot, duration 0.5, footswing 0.08, pitch 0, roll 0, stance width 0.25; plus `--steps` (250).
   - One env.
   - Saves the two-panel plot and the raw arrays (npz) under `runs/play/<timestamp>/`, using
     matplotlib's Agg backend when headless.
   - `--viz kit` shows the GUI when the user runs it directly.

6. Tests:
   - `tests/unit/test_eval.py`:
     - The loader on WTW's released jit files: shapes and finite output.
     - The loader on a `Runner` export from a tiny CPU run (reuse the fake env in `tests/unit/test_vec_env.py` or `tests/unit/test_runner.py`)
       equals the runner's inference policy.
     - `standard_command` values for all 4 gaits.
     - The command indices agree with `_DIMENSIONS`.
     - `EpisodeMetrics` on synthetic tensors:
       - perfect tracking gives 1.0;
       - one hand-computed error case;
       - after termination a row stops counting and survival drops;
       - a timeout counts as survived;
       - the settle window;
       - contact agreement;
       - r_cf/r_cv equal 1 + the reward functions.
     - `evaluate_checks` pass/fail on edge values.
     - `run_fixed_command` on a fake vec env: the command is written before every step and stays fixed.
   - `tests/sim/test_eval.py`, Go1 with the released policy, 16 envs, 2 s, trot at 1.0 m/s:
     - every metric is finite;
     - the env's commands equal the fixed command at the end of every step for live rows (no resampling);
     - the JSON writer round-trips.
     Do not assert parity thresholds in tests: parity is measured by the script.
   - Keep `tests/unit/test_no_sim_imports.py` passing.

CONSTRAINTS:
- The GPU is shared with another user's training. Keep jobs at `num_envs <= 256` and run one at a time.
- Change only:
  - new `wtw_isaaclab/eval/*`;
  - `wtw_isaaclab/config/wtw_cfg.py` (only if item 2 lives there);
  - new `scripts/{play,evaluate,eval_pretrained_wtw}.py`;
  - new `tests/unit/test_eval.py` and `tests/sim/test_eval.py`;
  - `tests/unit/test_no_sim_imports.py`, only if it needs the new package listed.
- Don't edit `docs/`, `tools/`, the env, the learner, or anything in `third_party/`.
- No new dependencies. Don't commit, push, create branches or touch git config. Outputs go under
  `runs/` (gitignored).
- Mark quirks `# WTW-QUIRK:` and intentional differences `# DEVIATION:`. Python 3.12, PEP 604,
  Google-style docstrings with SI units.

TESTS (report pytest summary lines and the printed tables, not just exit codes):
- `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`
- `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q`
- `python3 tools/gpu_bridge.py run -- scripts/eval_pretrained_wtw.py` (256 envs, all §2 suites)
- `python3 tools/gpu_bridge.py run -- scripts/play.py` (released policy, trot 1.5 m/s, 250 steps)
- `python3 tools/gpu_bridge.py run -- scripts/evaluate.py --run_dir <a Go1 run from runs/s3a/> --num_envs 64 --max_trot_speed`
  The policy is barely trained, so this checks the pipeline, not the numbers.
If the GPU runner reports no server, say so and do the CPU work.

DONE WHEN:
- All unit and sim tests pass.
- The three scripts run to completion.
- The parity JSON exists with every §2 check and its value.
- `git status` shows changes only in the files listed under CONSTRAINTS.

REPORT BACK:
- files changed;
- each command with its result lines;
- the full §2 check table from `eval_pretrained_wtw.py` (value, threshold, pass) plus per-suite
  survival and mean v_x;
- the path of the play plot;
- anything skipped, uncertain or different from this brief.
