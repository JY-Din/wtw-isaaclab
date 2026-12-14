# Codex brief S3a: training pipeline (vector-env adapter, train.py, resume, run artifacts)

TASK: Connect the IsaacLab env (`WtwLocomotionEnv`) to the ported WTW learner (`wtw_isaaclab/learn/runner.py`)
and add `scripts/train.py`, the equivalent of WTW's `scripts/train.py`. A run must:
- write WTW-compatible artifacts (metrics, TensorBoard, checkpoints, TorchScript policy, curriculum
  dumps, full config);
- resume from a run directory with its iteration count and curriculum.
Also add a pure helper that applies a WTW `parameters.pkl` config dict onto our config, and a shutdown
watchdog (ISSUE-011) for scripts.

CONTEXT:
- Repo: WTW (IsaacGym) port to IsaacLab v3.0.0 / Isaac Sim 6.2.0. Read `AGENTS.md`, then
  `docs/MIGRATION_PLAN.md` §4-5 (layout, `WtwVecEnv` interface) and `docs/ACCEPTANCE_METRICS.md` ("training keys").
- Spec (read-only):
  - `third_party/walk-these-ways/scripts/train.py`: builds the env, wraps it in `HistoryWrapper`, then
    `Runner(env, device)` and `runner.learn(num_learning_iterations=100000, init_at_random_ep_len=True)`.
  - `go1_gym/envs/wrappers/history_wrapper.py`: the obs-dict contract and `reset()` returning a zero history.
  - `go1_gym_learn/ppo_cse/__init__.py`: the runner.
- Learner, already ported and golden-tested, pure: `wtw_isaaclab/learn/{runner,ppo,actor_critic,rollout_storage,logger,config}.py`.
  - `runner.WtwVecEnvLike` is the exact interface the adapter must provide.
  - `tests/unit/test_runner.py::FakeEnv` shows the expected types: dones and `time_outs` as bool tensors.
  - `Runner._save` writes `checkpoints/ac_weights_<it>.pt`, `ac_weights_last.pt`, `body_latest.jit`,
    `adaptation_module_latest.jit`. `Runner.load` restores weights, the iteration count and curriculum weights.
  - `Logger` writes `metrics.jsonl`, `tb/`, `parameters.yaml` and `curriculum/distribution.pkl`.
- Env:
  - `wtw_isaaclab/envs/wtw_env.py` (`WtwLocomotionEnv`, a `DirectRLEnv`). `step()` returns
    `({"policy","critic","history"}, reward, terminated, time_outs, extras)`.
  - `reset()` runs WTW's full reset (reset all, one zero step, clear history).
  - `get_observations()` returns WTW's `{"obs","privileged_obs","obs_history"}`, with WTW's
    append-again quirk.
  - `extras` carries `train/episode`, `env_bins`, `curriculum/distribution` and `time_outs` (a live buffer).
  - Envs are registered in `wtw_isaaclab/__init__.py` (`WTW-Go1-v0`, `WTW-MiniCheetah-v0`, and the
    `-Play-` variants). Configs: `wtw_isaaclab/envs/{go1,mini_cheetah}_env_cfg.py`, `wtw_isaaclab/config/wtw_cfg.py`.
- Script pattern: `scripts/smoke_test.py` (argparse, then `add_launcher_args`, `sys.argv = [sys.argv[0]]`
  (ISSUE-007), then `with launch_simulation(SimulationCfg(device=args.device), args):`).
- WTW's released run: `third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/`
  (`parameters.pkl` is a plain dict: `{"AC_Args","PPO_Args","RunnerArgs","Cfg"}`; `Cfg` holds sections
  of field dicts). The reviewer found its `Cfg` differs from our `go1_cfg()` in exactly one field
  that our config has: `domain_rand.gravity_range` [-2, 2] vs. train.py's [-1, 1]. All other keys
  it has and we lack are unused by WTW's env code (terrain, cameras, unused priv_observe flags).

CHANGES:

1. `wtw_isaaclab/learn/vec_env.py` (pure: no isaaclab/isaacsim/omni/pxr/carb import), `WtwVecEnv(env)`:
   - Attributes, from the env: `num_envs`, `num_train_envs`, `num_obs` (70), `num_privileged_obs` (2),
     `num_obs_history` (2100), `num_actions` (12), `max_episode_length`, `dt` (WTW's float32 dt), `device`.
   - Pass-throughs: `curricula` and `category_names` (the runner restores weights through them). Also a
     read-only `__getattr__` fallback to the wrapped env, so scripts can read `commands`, `base_lin_vel`,
     `dof_pos`, ...
   - `episode_length_buf`: a property whose getter and setter use the env's buffer. The runner assigns
     a new tensor; keep the env's dtype and device.
   - `reset()` returns `{"obs","privileged_obs","obs_history"}` as WTW's `HistoryWrapper.reset` does
     (obs and privileged obs after the env's full reset, history all zeros).
   - `get_observations()` delegates to the env.
   - `step(actions)` returns the renamed obs dict, rewards, `dones = terminated | time_outs` (bool), and
     `infos = env.extras` (the same dict object).

2. Pure `apply_params(cfg: WtwCfg, params: dict) -> tuple[WtwCfg, list[str]]` in `wtw_isaaclab/config/wtw_cfg.py`:
   - Behaviour: like WTW `play.py` lines 36-46, but on a deep copy. The input config is never
     modified; return the new config and the ignored keys.
   - For every `section -> {field: value}` whose section and field exist on our config, set the value,
     converting numpy scalars and arrays to Python types. Dataclass-valued fields (e.g. nested dicts
     such as `default_joint_angles`) are updated key by key.
   - The ignored keys are the sorted `section.field` names absent from our config.
   - Raise `TypeError` on a type mismatch between an existing value and the new one (e.g. list vs float).
   - The same function must also accept our own saved config (see 3).

3. `scripts/train.py`:
   - Args:
     - `--robot {go1,mini_cheetah}` (default go1);
     - `--num_envs` (default 4000, WTW);
     - `--max_iterations` (default 100000, WTW's `learn` call);
     - `--seed` (default 1);
     - `--run_root` (default `runs/`). The run dir is `<run_root>/<robot>/<YYYY-MM-DD>/train/<HHMMSS.ffffff>`,
       mirroring WTW's `gait-conditioned-agility/%Y-%m-%d/train/%H%M%S.%f`;
     - `--resume PATH` (a run dir or a checkpoint `.pt`);
     - `--wtw_params PATH` (a WTW `parameters.pkl`, applied with `apply_params`; trusted files only, say
       so in the help text, because pickle executes code);
     - `--log_freq` and `--save_interval` overrides (defaults from `RunnerCfg`: 10 and 400);
     - plus `add_launcher_args`. Always headless.
   - Flow:
     1. `sys.argv` reset.
     2. `launch_simulation`.
     3. Build the training env cfg from the registry, then set `num_envs` and `seed`, applying
        `--wtw_params` first if given.
     4. `torch.manual_seed(seed)` before building the policy.
     5. Env via `gym.make(task, cfg=cfg).unwrapped`, wrapped in `WtwVecEnv`.
     6. `Runner(vec_env, run_dir, ACCfg(), PPOCfg(), RunnerCfg(...), device=env.device)`, then
        `runner.learn(max_iterations, init_at_random_ep_len=True)`.
   - Also write to the run dir:
     - `wtw_cfg.yaml`: the full `WtwCfg` as plain data, loadable back through `apply_params`;
     - `run_info.json`: robot, task, seed, num_envs, argv, git commit hash (from `git rev-parse HEAD`,
       tolerate failure), the `resumed_from` and `wtw_params` sources, and the ignored-keys list.
   - Resume always writes to a new run dir; the runner's `load` restores the iteration and curriculum.
   - Print one line per logged iteration: iteration, `time_iter`, `rew_total` mean if present, env-steps/s.
   - Arm the watchdog (item 4) before leaving `launch_simulation`, also on exceptions.
   - `# DEVIATION:` comments: no video recording (headless; `log_video` is already a no-op); no ml_logger.

4. Pure `wtw_isaaclab/app_utils.py`: `arm_exit_watchdog(seconds: float | None = None)`. It calls
   `faulthandler.dump_traceback_later(seconds, exit=True)`, with seconds defaulting to env var
   `WTW_EXIT_WATCHDOG_S`, else 60. Docstring cites ISSUE-011. Use it in `train.py`, `smoke_test.py` and
   `inspect_assets.py`, armed just before the `launch_simulation` context exits (a `try/finally` inside
   the `with`). Leave `tests/sim/conftest.py` as is.

5. Tests:
   - `tests/unit/test_vec_env.py`, with a fake env shaped like `WtwLocomotionEnv`'s API:
     - key renaming;
     - `dones = terminated | time_outs`;
     - `infos is env.extras`;
     - the `episode_length_buf` setter reaches the env;
     - `reset()` returns a zero history;
     - attribute pass-through;
     - `Runner` runs 2 iterations on it on the CPU.
   - `tests/unit/test_config.py`:
     - golden test: `apply_params(go1_cfg(), <pretrained parameters.pkl>["Cfg"])` changes exactly
       `domain_rand.gravity_range` (to [-2, 2]) and nothing else;
     - every ignored key is absent from our config;
     - a round trip: our `wtw_cfg.yaml` data applied to a fresh config gives an equal config (both robots);
     - `TypeError` on a mismatch.
   - `tests/sim/test_train.py` (in-process, Go1, 64 envs, `RunnerCfg(log_freq=1)`, tmp run dir):
     - `learn(3)` writes `metrics.jsonl` rows for iterations 0-2, `tb/`, `parameters.yaml`,
       `checkpoints/{ac_weights_000000.pt, ac_weights_last.pt, body_latest.jit, adaptation_module_latest.jit}`
       and `curriculum/distribution.pkl`;
     - the rows contain the ACCEPTANCE training keys that can appear this early: `train/episode/rew_total/mean`,
       `train/episode/command_area_trot/mean`, `train/episode/max_command_x_vel/mean`,
       `train/episode/max_command_yaw_vel/mean`, `adaptation_loss/mean`. If a key can't appear within
       3 iterations by design, explain why in the report instead of dropping it silently;
     - a second Runner with `resume=True` on that dir: its first logged iteration is 3, and the env's
       curriculum weights equal the last dumped distribution.
     Every number finite.
   - Keep `tests/unit/test_no_sim_imports.py` passing (`vec_env.py` and `app_utils.py` are pure).

CONSTRAINTS:
- The GPU is shared with another user's training. Keep GPU jobs at `num_envs <= 512` and
  `--max_iterations <= 20`.
- Don't change the ported learner (`learn/{runner,ppo,actor_critic,rollout_storage,logger,config}.py`)
  unless something in it blocks this task. If so, keep the change minimal, keep its golden tests
  passing, and justify it in the report.
- Change only:
  - new `wtw_isaaclab/learn/vec_env.py` and `wtw_isaaclab/app_utils.py`
  - `wtw_isaaclab/config/wtw_cfg.py`
  - new `scripts/train.py`; `scripts/smoke_test.py`, `scripts/inspect_assets.py` (watchdog only)
  - new `tests/unit/test_vec_env.py`, `tests/unit/test_config.py`, new `tests/sim/test_train.py`
  - the learner files only under the exception above
- Don't edit `docs/`, `tools/`, or anything in `third_party/`. No new dependencies. Don't commit, push,
  create branches or touch git config. Training output goes under `runs/` (gitignored).
- Mark reproduced quirks `# WTW-QUIRK:` and intentional differences `# DEVIATION:`. Python 3.12, PEP 604,
  Google-style docstrings with SI units.

TESTS (report pytest summary lines and the printed iteration lines, not just exit codes):
- `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`
- `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q`
- `python3 tools/gpu_bridge.py run -- scripts/train.py --robot go1 --num_envs 512 --max_iterations 20 --log_freq 5 --run_root runs/s3a`
- Resume that run: `python3 tools/gpu_bridge.py run -- scripts/train.py --robot go1 --num_envs 512 --max_iterations 5 --log_freq 1 --run_root runs/s3a --resume <run dir from the previous command>`
  Iterations are numbered from 0 (as in WTW and `Runner`): a 20-iteration run trains 0-19 and saves checkpoint 19, so the resumed run must start at iteration 20. Check this and report it.
- `python3 tools/gpu_bridge.py run -- scripts/train.py --robot mini_cheetah --num_envs 512 --max_iterations 10 --log_freq 5 --run_root runs/s3a`
- `python3 tools/gpu_bridge.py run -- scripts/train.py --robot go1 --num_envs 64 --max_iterations 2 --run_root runs/s3a --wtw_params third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/parameters.pkl`
  `run_info.json` must list the ignored keys, and `wtw_cfg.yaml` must show `gravity_range` [-2, 2].
If the GPU runner reports no server, say so and do the CPU work.

DONE WHEN:
- All unit and sim tests pass.
- The four train commands succeed with finite metrics.
- Resume continues at iteration 20 with the curriculum restored.
- `git status` shows changes only in the files listed under CONSTRAINTS (plus untracked `runs/`, which is gitignored).

REPORT BACK: files changed; each command with its result lines; seconds per iteration and env-steps/s
at 512 envs (note the GPU is shared); any learner change and why; anything skipped, uncertain or
different from this brief.
