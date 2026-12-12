# Codex brief S1a: pure-python core of the WTW env, with golden tests against WTW

TASK: Create the package scaffold and port Walk-These-Ways' simulator-independent env logic (config, math, curriculum, gait clock, command sampling, rewards, observations, history, actuators) to pure torch/numpy modules. Each module must be proven equal to WTW's own code by golden unit tests that run on the CPU in seconds.

CONTEXT:
- Repo: `wtw-isaaclab`, a port of Walk-These-Ways (WTW, IsaacGym) to IsaacLab 3.0. Python 3.12, torch 2.11, numpy 2.3. Read `AGENTS.md` (rules), `docs/WTW_TRAINING_EXPLAINED.md` (what WTW does, incl. §16 quirks), and `docs/MIGRATION_PLAN.md` §4–5 (layout and interfaces) first.
- WTW reference source (read-only submodule): `third_party/walk-these-ways` @ 0e7236b. The spec for this slice:
  - `go1_gym/envs/base/legged_robot_config.py` (`Cfg`), `go1_gym/envs/go1/go1_config.py` (`config_go1`), `scripts/train.py` (`train_go1`: the `Cfg.*` overrides actually used for training)
  - `go1_gym/envs/base/curriculum.py` (`Curriculum`, `RewardThresholdCurriculum`)
  - `go1_gym/envs/base/legged_robot.py`: `compute_reward` (263), `compute_observations` (302), `_post_physics_step_callback` (675), `_resample_commands` (710), `_step_contact_targets` (826), `_compute_torques` (907), `_get_noise_scale_vec` (1053), the actuator-net and lag parts of `_init_buffers` (1123–1259), `_init_custom_buffers__` (1260), `_init_command_distribution` (1299), `_prepare_reward_function` (1385)
  - `go1_gym/envs/rewards/corl_rewards.py` (`CoRLRewards`)
  - `go1_gym/envs/wrappers/history_wrapper.py` (`HistoryWrapper`)
  - `go1_gym/utils/math_utils.py`
  - `resources/actuator_nets/unitree_go1.pt` (TorchScript actuator net)
- The IsaacLab env that will use these modules comes in a later slice; nothing here may import `isaaclab`, `isaacsim`, `omni`, `pxr` or `carb`.
- Conventions: joint/foot order `[FR, FL, RR, RL]`; quaternions XYZW (IsaacGym `torch_utils` semantics); `num_envs` batch first; SI units.

CHANGES:
1. `pyproject.toml`: setuptools package `wtw_isaaclab` (version 0.1.0, `requires-python = ">=3.12,<3.13"`, no runtime dependencies listed beyond `torch` and `numpy`). `[tool.pytest.ini_options]`: `testpaths = ["tests"]`, `pythonpath = ["."]`, `norecursedirs = ["third_party", ".sim", "logs"]`, `markers = ["sim: needs Isaac Sim and a GPU (run through tools/gpu_bridge.py)"]`.
2. `wtw_isaaclab/__init__.py` (version string only), `wtw_isaaclab/config/__init__.py`, `wtw_isaaclab/envs/__init__.py` (empty; no simulator imports).
3. `wtw_isaaclab/config/wtw_cfg.py`: plain `@dataclass` sections mirroring WTW's `Cfg` names (`env`, `commands`, `curriculum_thresholds`, `init_state`, `control`, `asset`, `rewards`, `reward_scales`, `normalization`, `obs_scales`, `noise`, `noise_scales`, `domain_rand`, `sim` timing) holding exactly the fields this slice's modules read, plus a top-level `WtwCfg`. Provide `go1_cfg() -> WtwCfg` = WTW `Cfg` defaults → `config_go1(Cfg)` → `train_go1` overrides. Keep WTW's field names and units. Mini Cheetah comes later; don't add it now.
4. `wtw_isaaclab/envs/math_utils.py`: XYZW quaternion helpers with IsaacGym `torch_utils` semantics (`quat_mul`, `quat_conjugate`, `quat_apply`, `quat_rotate`, `quat_rotate_inverse`, `quat_from_angle_axis`, `normalize`, `wrap_to_pi`, `torch_rand_float`) plus WTW's `quat_apply_yaw`, `get_scale_shift` and anything else from `go1_gym/utils/math_utils.py` that the ported code uses.
5. `wtw_isaaclab/envs/curriculum.py`: verbatim port of `Curriculum` and `RewardThresholdCurriculum` (numpy, same `np.random.RandomState(seed)` usage, same method names and signatures), so identical seeds give identical samples.
6. `wtw_isaaclab/envs/state.py`: `WtwState`, a dataclass of the tensors the ported functions read, **using WTW's env attribute names** (`base_lin_vel`, `base_ang_vel`, `projected_gravity`, `commands`, `dof_pos`, `dof_vel`, `last_dof_vel`, `torques`, `actions`, `last_actions`, `last_last_actions`, `joint_pos_target`, `last_joint_pos_target`, `last_last_joint_pos_target`, `contact_forces`, `foot_positions`, `foot_velocities`, `prev_foot_velocities`, `desired_contact_states`, `foot_indices`, `clock_inputs`, `gait_indices`, `base_pos`, `base_quat`, `default_dof_pos`, `dof_pos_limits`, `feet_indices`, `penalised_contact_indices`, `friction_coeffs`, `restitutions`, …: include exactly what is needed, nothing more). Document shape and unit for each field. This is the contract the IsaacLab env will fill in later.
7. `wtw_isaaclab/envs/gait.py`: `step_contact_targets(state_or_args..., cfg, dt)` reproducing `_step_contact_targets` (gait indices update, foot indices, clock inputs incl. the 4 clock variants WTW computes, von-Mises-smoothed `desired_contact_states` with κ, and the pacing-offset branch). Return new tensors; don't mutate inputs in place unless WTW does and the docstring says so.
8. `wtw_isaaclab/envs/commands.py`: `CommandManager` reproducing `_init_command_distribution` + `_resample_commands` exactly: per-gait `RewardThresholdCurriculum` objects, category assignment, curriculum update from `episode_sums`/`command_sums` with WTW's thresholds and `local_range`, sampling from the curriculum, gaitwise transforms, binary phases, the small-command dead zone, and `env_command_bins`/`env_command_categories` bookkeeping. Also a helper that returns the env ids due for resampling given `episode_length_buf` (the `_post_physics_step_callback` rule).
9. `wtw_isaaclab/envs/rewards.py`: every `CoRLRewards._reward_*` term as a function of `(state, cfg)`, and a `RewardManager` reproducing `_prepare_reward_function` (active terms = nonzero scales, scales × dt) and `compute_reward` (batch-level sign bucketing via `torch.sum(rew)`, the ji22 `pos * exp(neg / sigma_rew_neg)` combination, `only_positive_rewards` branch, termination term after clipping, `episode_sums` incl. `"total"`, and `command_sums` incl. the `reward_scale + rew` rule for the two contact-tracking terms and the `lin_vel_raw`/`ang_vel_raw`/residual/`ep_timesteps` entries), plus `reset(env_ids)` that zeroes the sums.
10. `wtw_isaaclab/envs/observations.py`: `compute_observations(state, cfg)` reproducing the obs vector WTW builds for the Go1 training config (70 dims) and the privileged obs (2 dims: friction, restitution with WTW's scaling), clipping included; and `noise_scale_vec(cfg)` reproducing `_get_noise_scale_vec`. Noise is applied by the caller with a generator argument so tests can be deterministic.
11. `wtw_isaaclab/envs/history.py`: `ObservationHistory` reproducing `HistoryWrapper`'s buffer (concat, newest last, `num_obs_history = num_obs * 30`), `reset_idx` and `reset`. Reproduce the quirk that WTW's env never calls `reset_idx` during training (`# WTW-QUIRK:`), i.e. document who should and shouldn't call it.
12. `wtw_isaaclab/envs/actuators.py`: `LagBuffer` (WTW's per-substep FIFO, length/delay as in WTW), `ActuatorNetGo1(path, num_envs, device)` (loads the TorchScript net; input `[e_t, e_{t-1}, e_{t-2}, q̇_t, q̇_{t-1}, q̇_{t-2}]` exactly as `eval_actuator_network`, history never reset), and `compute_torques(...)` reproducing `_compute_torques` for `control_type` `"actuator_net"` and `"P"` (action scale, hip ×0.5 scaling, lag, motor strengths and offsets, torque limits).
13. Tests (see TESTS).

Mark every reproduced WTW oddity with `# WTW-QUIRK: <what and why>` (see WTW_TRAINING_EXPLAINED §16, e.g. gait name swap, batch-level sign bucketing, history never reset, timeout uses `>`).

CONSTRAINTS:
- Only create the files listed above and the test files listed under TESTS. Don't modify `docs/`, `AGENTS.md`, `README.md`, `tools/`, `.gitignore`, or anything under `third_party/`.
- No new dependencies. Don't install anything (your sandbox has no network). Don't commit, push or create branches.
- No `isaaclab`/`isaacsim`/`omni`/`pxr`/`carb` imports anywhere in this slice, including tests.
- Python 3.12, PEP 604 types, Google-style docstrings with SI units for physical quantities.
- CPU only; this slice doesn't need the GPU runner.

TESTS:
- `tests/unit/wtw_ref.py`: a helper that imports WTW's real modules from `WTW_ROOT` (env var; default `<repo>/third_party/walk-these-ways`) without IsaacGym. Put minimal stub modules in `sys.modules` for `isaacgym`, `isaacgym.gymtorch`, `isaacgym.gymapi`, `isaacgym.gymutil`, `params_proto` (`PrefixProto`, `ParamsProto`, `Meta`: plain class bases), `ml_logger`, and `gym` if needed. For `isaacgym.torch_utils`, write an independent reference implementation of the functions WTW uses, from IsaacGym's formulas (don't import ours). Provide a way to call `LeggedRobot` methods unbound on a `types.SimpleNamespace` fake env, and to instantiate `CoRLRewards` on it. Undo `sys.modules` changes after loading so the stubs don't leak into other tests.
- Golden tests (same random inputs fed to WTW's code and ours; `torch.testing.assert_close`, exact for integer/bookkeeping outputs):
  - `test_config.py`: `go1_cfg()` matches WTW. Get WTW's values by building `Cfg` with the stubs, applying `config_go1`, then executing the `Cfg.<section>.<field> = <value>` assignments found in `train_go1` (extract them with `ast`; skip non-`Cfg` statements).
  - `test_math_utils.py`: ours vs the reference `torch_utils`, plus analytic cases (90° yaw/pitch/roll rotations, identity, inverse round trip); assert XYZW order explicitly.
  - `test_curriculum.py`: identical seeds → identical `sample` output and identical weights after a sequence of `update` calls with random rewards.
  - `test_gait.py`: all four gaits (trot, pronk, pace, bound) and random command batches over several steps.
  - `test_commands.py`: `_init_command_distribution` + several `_resample_commands` rounds with random episode sums give identical commands, bins, categories, and curriculum weights (seeded torch and numpy).
  - `test_rewards.py`: every reward term individually, and `compute_reward` totals, `episode_sums`, `command_sums` over a few steps.
  - `test_observations.py`: obs (70) and privileged obs (2) equal to WTW's `compute_observations` with noise disabled; `noise_scale_vec` equal; obs slice layout matches WTW_TRAINING_EXPLAINED §6.
  - `test_history.py`: buffer contents after several steps and resets equal `HistoryWrapper`'s.
  - `test_actuators.py`: torques equal `_compute_torques` (actuator_net and P) over several substeps incl. the lag delay and history carry-over across a reset; actuator net loads from `third_party/walk-these-ways/resources/actuator_nets/unitree_go1.pt`.
  - `test_no_sim_imports.py`: no file under `wtw_isaaclab/` or `tests/unit/` imports `isaaclab`, `isaacsim`, `omni`, `pxr` or `carb`.
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` and make it pass. The whole unit suite must finish in under 60 s.

DONE WHEN:
- All files above exist, and `pytest tests/unit -q` passes (including the existing `tests/unit/test_gpu_bridge.py`).
- Every module listed in CHANGES has at least one golden test comparing it with WTW's code, and none of those tests is skipped.
- Each reproduced quirk is tagged `# WTW-QUIRK:`.

REPORT BACK: the files you created, the test command and its output, every place where WTW's code was ambiguous or where you had to choose (and what you chose), any WTW behavior you could not reproduce exactly, and anything you skipped.
