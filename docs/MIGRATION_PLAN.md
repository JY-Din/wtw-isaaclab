# Migration plan: WTW from IsaacGym to IsaacLab 3.0

Status: **rev 3, environment ready** (rev 2: Codex plugin, GPU runner, all code inside this folder; rev 3: IsaacLab v3.0.0's real pins, Isaac Sim 6.2.0 + torch 2.11/CUDA 13.0, installed and verified). Companion docs:
[WTW_TRAINING_EXPLAINED.md](WTW_TRAINING_EXPLAINED.md) (what we replicate),
[SETUP.md](SETUP.md) (environment), [ACCEPTANCE_METRICS.md](ACCEPTANCE_METRICS.md) (definition of done),
[ISSUES_LOG.md](ISSUES_LOG.md) (problems found and how they were fixed).

## 1. Goal and scope

Re-implement WTW's simulation training stack on **IsaacLab v3.0.0 + Isaac Sim 6.2.0** (Python 3.12, torch 2.11 + CUDA 13.0; IsaacLab's own pins) on Ubuntu 24.04 / RTX 5080, in the conda env `wtw-isaaclab`. Behavior must match the IsaacGym version closely enough that:

1. **WTW's own pretrained Go1 policy runs in our IsaacLab Go1 env** with the gait and velocity tracking listed in the acceptance doc. This is a sim-to-sim parity check of observations, actions, actuators, and physics, with no training needed.
2. **Training from scratch reproduces WTW's learning curves** (tracking-reward growth, curriculum expansion, final command ranges) for Go1.
3. **Mini Cheetah trains with the same structure** (same env class, rewards, curriculum, and learner), using a robot config derived from WTW's predecessor repo.
4. Checkpoints are exported in WTW's format (`body_latest.jit`, `adaptation_module_latest.jit`), so they can be used with `go1_gym_deploy` unchanged.

Out of scope for v1: rough terrain, the train/eval env split (unused by `train.py`), video logging to ml_logger, real-robot deployment code (we stay compatible but don't port it).

**Assumption to confirm:** "both robots" means the two robots shipped in the WTW repo, **Go1** and **Mini Cheetah**.

## 2. Key decisions

| # | Decision | Why | Rejected alternative |
|---|---|---|---|
| D1 | **`DirectRLEnv`** with one env class `WtwLocomotionEnv`, parameterized per robot | WTW's step is stateful and order-dependent: lag FIFO per substep, gait clock, curriculum updates inside command resampling, ji22 reward combination with batch-level sign buckets, persistent extras. A direct env mirrors `legged_robot.py` one-to-one and stays auditable | Manager-based env: the reward manager can't express `pos·exp(neg/σ)` with per-term sign bucketing, and the curriculum/command coupling would be scattered across managers |
| D2 | **Port `go1_gym_learn/ppo_cse` verbatim** (ActorCritic + PPO + RolloutStorage + Runner), replacing `params_proto` with dataclasses and `ml_logger` with TensorBoard + JSONL | The adaptation module's concurrent training, its gradient path, and the export format are WTW-specific. rsl_rl 5.x would change the algorithm | rsl_rl `OnPolicyRunner` (different estimator semantics, different logging) |
| D3 | **Assets from WTW's URDFs**, preprocessed by our own `merge_fixed_joints(keep=["*_foot_fixed"])`, then converted with IsaacLab's URDF importer (`merge_fixed_joints=False`) | IsaacLab 3.0's importer merges *all* fixed joints and ignores `dont_collapse`, which would delete the feet. Our preprocessor reproduces IsaacGym's collapse exactly and keeps WTW's inertias | IsaacLab's Nucleus `go1.usd` (different mass properties; needs a download); `merge_fixed_joints=False` without preprocessing (adds a massless `base` root, separate `trunk`, and extra bodies) |
| D4 | **Explicit torque control in the env**: `IdealPDActuatorCfg(stiffness=0, damping=0)`; the env computes τ every substep (actuator net for Go1, PD for Mini Cheetah) and calls `set_joint_effort_target_index` | WTW injects motor offsets and strength into the error term, uses a 6-substep lag, and never resets the actuator-net history. IsaacLab's `ActuatorNetMLP` can't express those | IsaacLab `ActuatorNetMLPCfg` (no motor offset, history reset on episode reset) |
| D5 | **Flat `plane` terrain on IsaacLab's regular env grid** (`env_spacing` 3 m), then WTW's reset offsets exactly (U(±0.2 m) in x/y, yaw U(±π), root velocities U(±0.5)); inter-env collisions filtered. Revised 2026-12-12: WTW's random central-tile origins put ~60 overlapping robots per 5 m tile; on a flat plane absolute x/y never enter observations, rewards or dynamics, so the grid is physically equivalent and spares PhysX's broadphase the overlapping pairs (tagged `# DEVIATION:`) | WTW's training "trimesh" has zero noise and is flat. A plane is exact and cheaper | Generating the 150 m trimesh (no benefit); reproducing WTW's overlapping tile origins (no physical effect, more broadphase load) |
| D6 | **Replicate WTW quirks by default** (list in WTW_TRAINING_EXPLAINED §16), each tagged `# WTW-QUIRK:` and a few behind config flags | Parity with the pretrained policy and the reference curves comes first. Cleanups can be ablated later | "Fixing" them silently |
| D7 | **Canonical joint/foot order `[FL, FR, RL, RR]`** (IsaacGym's sorted order; corrected from `[FR, FL, RR, RL]` by ISSUE-012), resolved by explicit name lists with `preserve_order=True` | Policy compatibility (pretrained checkpoint, deploy stack, raibert foot offsets); hip-index scaling | IsaacLab default breadth-first order; the Unitree hardware order |
| D8 | Quaternions: **IsaacLab 3.0 is XYZW**, the same as IsaacGym. WTW's math is ported into a pure-torch `envs/math_utils.py` (IsaacGym `torch_utils` semantics: `quat_apply`, `quat_rotate_inverse`, `quat_mul`, `quat_from_angle_axis`, `quat_conjugate`, WTW's `quat_apply_yaw`), so pure modules never import `isaaclab`. A sim-side test cross-checks it against `isaaclab.utils.math` | Avoid accidental WXYZ conversions (older IsaacLab docs assume WXYZ); keep the logic CPU-testable | Importing `isaaclab.utils.math` inside the pure modules |
| D9 | **Global gravity randomization** via `env.sim.physics_sim_view.set_gravity([gx, gy, gz])` (as IsaacLab's PhysX `randomize_physics_scene_gravity` does); the observed `gravity_vec` follows the perturbation | Matches WTW (global, every 8 s, 99% duty) | Per-env external forces (different physics) |
| D10 | **Material randomization** via `robot.root_view.set_material_properties` with one value per env for all its shapes (static = dynamic = μ, restitution e); both robot and ground materials use `average` combine mode. Our sampled (μ, e) tensors feed the privileged obs | Exact WTW semantics; the privileged obs needs the true values | IsaacLab `randomize_rigid_body_material` with buckets (values not exposed per env) |
| D11 | **Everything lives in this folder.** Our code, docs, tests, and vendored assets are tracked here; the two upstream repos are **pinned git submodules** under `third_party/` (`walk-these-ways` @ `0e7236b`, `IsaacLab` @ `v3.0.0`). Only the conda env (Isaac Sim binaries, ~20 GB) stays in `~/miniconda3/envs/wtw-isaaclab` | One clone reproduces the whole setup; versions are pinned in git; the reference spec and the API source are next to the code for Codex and reviewers. `third_party/` is read-only by rule (AGENTS.md), by the GPU runner's jail, and by review (`git status` flags any submodule edit) | Separate clones in `~/Documents` (rev 1): unpinned, easy to drift, and not part of the project |
| D12 | **Codex runs through the Claude Code plugin** (`/codex:rescue`, workspace-write sandbox, no network). **GPU work goes through `tools/gpu_bridge.py`**: Codex submits `pytest`/script jobs; a runner outside Codex's sandbox executes them one at a time in a bubblewrap jail that exposes the GPU (host read-only, project writable except `.git/` and `third_party/`, `HOME` → `.sim/home`, no network). Approved 2026-12-12; verified end to end (Isaac Sim job submitted from inside Codex's sandbox) | Codex's sandbox hides `/dev/nvidia*` and has no option to expose it, so Isaac Sim can't start there; the runner lets Codex run and fix sim tests itself instead of waiting for Claude to relay failures | Full-access Codex (`danger-full-access`: no confinement at all); Claude relays every sim failure (slow loop) |

## 3. IsaacGym → IsaacLab 3.0 mapping

| WTW (IsaacGym) | IsaacLab 3.0 |
|---|---|
| `gym.simulate` × decimation + `post_physics_step` | `DirectRLEnv.step`: `_pre_physics_step` → (`_apply_action` + sim step) × 4 → `_get_dones` → `_get_rewards` → `_reset_idx` → `_get_observations` |
| `post_physics_step` "prepare quantities" + `_post_physics_step_callback` | first thing in `_get_dones()` (counters are already incremented by the base class) |
| `check_termination` | rest of `_get_dones()` → `(terminated, time_out)` |
| `compute_reward` | `_get_rewards()` |
| `reset_idx` | `_reset_idx()`, calling `super()._reset_idx(env_ids)` |
| `compute_observations` + last-action bookkeeping + `HistoryWrapper` | `_get_observations()` returns `{"policy": obs(70), "critic": priv(2), "history": obs_history(2100)}` |
| `_compute_torques` (per substep) | `_apply_action()` (per substep) |
| `root_states[:, 0:3] / 3:7 / 7:10 / 10:13` | `robot.data.root_link_pos_w / root_link_quat_w / root_com_lin_vel_w / root_com_ang_vel_w` (`.torch`) |
| `dof_pos`, `dof_vel` | `robot.data.joint_pos.torch[:, wtw_joint_ids]`, `joint_vel` |
| `rigid_body_state` (feet pos/vel) | `robot.data.body_link_pos_w`, `body_com_lin_vel_w` indexed by `feet_body_ids` |
| `net_contact_force_tensor` | `ContactSensor(prim_path=".../Robot/.*", history_length=1, update_period=0.0)` → `data.net_forces_w.torch` |
| `set_dof_actuation_force_tensor` | `robot.set_joint_effort_target_index(target=τ, joint_ids=...)` |
| `set_actor_root_state_tensor_indexed`, `set_dof_state_tensor_indexed` | `write_root_pose_to_sim_index`, `write_root_velocity_to_sim_index`, `write_joint_position_to_sim_index`, `write_joint_velocity_to_sim_index` |
| `RigidShapeProperties.friction/restitution` | `robot.root_view.set_material_properties(wp materials[N, max_shapes, 3], env_ids)` |
| `props[0].mass += payload; recomputeInertia` | IsaacLab mass API on the base body, scaling inertia proportionally (same as `randomize_rigid_body_mass(recompute_inertia=True)`) |
| `sim_params.gravity` | `physics_sim_view.set_gravity` (PhysX backend) |
| `AssetOptions` (density 0.001, damping 0, armature 0, thickness 0.01, capsules, effort mode, self-collision on) | `UrdfFileCfg`: `fix_base=False`, `merge_fixed_joints=False` (pre-merged), `self_collision=True`, `replace_cylinders_with_capsules=True`, `joint_drive` target `none` with 0 gains, `RigidBodyPropertiesCfg(linear_damping=0, angular_damping=0, max_linear_velocity=1000, max_angular_velocity=1000, max_depenetration_velocity=1.0)`, `ArticulationRootPropertiesCfg(enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0)`, `CollisionPropertiesCfg(contact_offset=0.01, rest_offset=0.0)`, joint armature 0, friction 0 |
| `SimParams` (dt 0.005, TGS, bounce 0.5, contact pairs 2^23) | `SimulationCfg(dt=0.005, render_interval=4, physics=PhysxCfg(solver_type=1, bounce_threshold_velocity=0.5, gpu_max_rigid_contact_count=2**23, ...))`, `physics_material` combine `average` |
| `params_proto` `Cfg` | nested `@configclass` mirroring WTW names (`commands`, `curriculum_thresholds`, `rewards`, `reward_scales`, `domain_rand`, `normalization`, `obs_scales`, `noise`, `noise_scales`, `control`, `asset`) so values can be diffed one-to-one with `train.py` |
| `ml_logger` | `torch.utils.tensorboard.SummaryWriter` + `metrics.jsonl` with **identical keys** (`train/episode/rew_tracking_lin_vel/mean`, `command_area_trot`, …) + `parameters.yaml` + `curriculum/distribution.pkl` |

## 4. Repository layout (target)

```
wtw-isaaclab/
├── AGENTS.md                      # rules for Codex (and any agent)
├── README.md
├── pyproject.toml                 # package `wtw_isaaclab`; installed with `pip install -e .`
├── .gitignore                     # ignores .sim/, logs/, runs/, *.egg-info, .claude/settings.local.json
├── .gitmodules                    # pins the two submodules below
├── docs/                          # this plan, training explainer, setup, metrics, issues log
├── third_party/                   # read-only upstream code (git submodules; never edited)
│   ├── walk-these-ways/           # Improbable-AI/walk-these-ways @ 0e7236b: the spec, golden-test source, asset source
│   └── IsaacLab/                  # isaac-sim/IsaacLab @ v3.0.0: installed editable into the env; API reference
├── tools/
│   └── gpu_bridge.py              # GPU job runner for sandboxed Codex (stdlib only; see SETUP.md §6)
├── wtw_isaaclab/
│   ├── __init__.py                # gym registration: WTW-Go1-v0, WTW-Go1-Play-v0, WTW-MiniCheetah-v0, WTW-MiniCheetah-Play-v0
│   ├── assets/
│   │   ├── urdf_tools.py          # pure python: merge_fixed_joints(urdf_in, urdf_out, keep_patterns) + mass/inertia math
│   │   ├── robots.py              # GO1_WTW_CFG, MINI_CHEETAH_WTW_CFG (ArticulationCfg via UrdfFileCfg) + WTW joint/foot name lists
│   │   └── data/                  # copied from third_party/walk-these-ways by a script (sha256-checked by a test): go1/{urdf,meshes}, mini_cheetah/{urdf,meshes}, actuator_nets/unitree_go1.pt, LICENSES
│   ├── envs/
│   │   ├── wtw_env_cfg.py         # WtwEnvCfg(DirectRLEnvCfg) with nested WTW-named configclasses (defaults = legged_robot_config.Cfg)
│   │   ├── go1_cfg.py             # Go1 = go1_config + train.py overrides; Play variant (DR off, few envs)
│   │   ├── mini_cheetah_cfg.py    # Mini Cheetah derived config (§6); Play variant
│   │   ├── wtw_env.py             # WtwLocomotionEnv(DirectRLEnv)
│   │   ├── gait.py                # pure torch: step_contact_targets(...)
│   │   ├── commands.py            # pure torch/numpy: gaitwise transform, binary phases, dead zone
│   │   ├── curriculum.py          # verbatim port of Curriculum / RewardThresholdCurriculum (numpy)
│   │   ├── rewards.py             # WTW CoRLRewards as functions of an env-state view (pure torch)
│   │   ├── actuators.py           # LagBuffer, ActuatorNetGo1 (TorchScript), PDTorque, motor strength/offset
│   │   ├── math_utils.py          # quat_apply_yaw (WTW), get_scale_shift, wrap_to_pi
│   │   └── history.py             # ObservationHistory (FIFO, newest last)
│   └── learn/
│       ├── config.py              # ACCfg, PPOCfg, RunnerCfg dataclasses (WTW defaults)
│       ├── actor_critic.py        # port of ppo_cse.ActorCritic
│       ├── rollout_storage.py     # port
│       ├── ppo.py                 # port
│       ├── runner.py              # port: learn(), checkpoints, jit export, curriculum dumps, resume
│       ├── logger.py              # TensorBoard + JSONL + params dump
│       └── vec_env.py             # adapter: DirectRLEnv → WTW VecEnv API (obs dict, dones, infos)
├── scripts/
│   ├── train.py                   # AppLauncher; --robot {go1,mini_cheetah} --num_envs --max_iterations --seed --headless --resume
│   ├── play.py                    # WTW play.py equivalent (fixed gait commands, plots, optional video)
│   ├── evaluate.py                # metric suite → JSON (see ACCEPTANCE_METRICS.md)
│   ├── eval_pretrained_wtw.py     # run WTW's pretrained jit policy in our Go1 env (parity)
│   ├── inspect_assets.py          # print/assert bodies, joints, masses, limits after conversion
│   └── smoke_test.py              # 64 envs, 200 random steps, assert shapes/finite values, timing
└── tests/
    ├── unit/                      # CPU only, no Isaac Sim (Codex runs these directly)
    └── sim/                       # GPU + Isaac Sim, marked @pytest.mark.sim (Codex runs these through tools/gpu_bridge.py)
```

Not tracked (in `.gitignore`): `.sim/` (runner queue and the jailed `HOME` with Isaac Sim/warp/CUDA caches), `logs/`/`runs/` (training output), `.claude/settings.local.json` (this machine's plugin install).

The WTW reference lives at `third_party/walk-these-ways` (read-only; used by the golden tests, the asset copy script, and the parity script). Tests locate it through `WTW_ROOT`, defaulting to that path. Our package never imports from `third_party/` at runtime, so an installed `wtw_isaaclab` works without the submodules.

## 5. Core interfaces

```python
# envs/wtw_env.py
class WtwLocomotionEnv(DirectRLEnv):
    cfg: WtwEnvCfg
    # public state used by rewards / runner / scripts (all torch, device = sim device)
    commands: torch.Tensor            # (N, 15)
    gait_indices, foot_indices, clock_inputs, desired_contact_states
    base_pos, base_quat, base_lin_vel, base_ang_vel, projected_gravity, gravity_vec
    dof_pos, dof_vel, torques, actions, last_actions, last_last_actions
    joint_pos_target, last_joint_pos_target, last_last_joint_pos_target
    foot_positions, foot_velocities, prev_foot_velocities, contact_forces (N, num_bodies, 3)
    friction_coeffs (N,1), restitutions (N,1), payloads (N,), motor_strengths (N,12), motor_offsets (N,12)
    curricula: list[RewardThresholdCurriculum]; category_names; env_command_bins; env_command_categories
    obs_history: torch.Tensor         # (N, 30*70)
    def get_observations(self) -> dict[str, torch.Tensor]   # {"obs","privileged_obs","obs_history"}

# learn/vec_env.py
class WtwVecEnv:
    num_envs, num_train_envs, num_obs=70, num_privileged_obs=2, num_obs_history=2100, num_actions=12
    max_episode_length, episode_length_buf (settable), dt
    def reset(self) -> dict; def get_observations(self) -> dict
    def step(self, actions) -> tuple[dict, torch.Tensor, torch.Tensor, dict]   # dones = terminated|timeout; infos has time_outs, env_bins, train/episode, curriculum/distribution
    curricula / category_names (passthrough, for resume)

# envs/gait.py
def step_contact_targets(gait_indices, commands, dt, kappa, pacing_offset=False
    ) -> tuple[gait_indices, foot_indices, clock_inputs, desired_contact_states]

# envs/actuators.py
class LagBuffer:   __init__(num_envs, num_joints, lag_steps, device); push(x) -> delayed; reset(env_ids)
class ActuatorNetGo1: __init__(path, num_envs, device); __call__(pos_err, vel) -> torque  # keeps own (t-1, t-2) history, never reset
def pd_torque(q_target, q, qd, kp, kd, kp_factor, kd_factor, motor_offset) -> torch.Tensor

# assets/urdf_tools.py
def merge_fixed_joints(urdf_in: Path, urdf_out: Path, keep_joint_patterns: list[str],
                       min_link_mass: float = 1e-3) -> MergeReport   # rewrites mesh paths, returns links/joints/total mass/COM
```

Step-hook ordering inside `WtwLocomotionEnv` (mirrors `legged_robot.py`):

* `_pre_physics_step(a)`: save `prev_base_*` and `prev_foot_velocities`; `actions = clip(a, ±10)`; `a_scaled = actions·0.25`, hips ×0.5.
* `_apply_action()` (×4): `q* = q_default + lag.push(a_scaled)`; τ = actuator(q, q̇, q*, offsets) × strength, clipped; `set_joint_effort_target_index`.
* `_get_dones()`: read sim state and cache base/foot quantities (observed gravity uses `gravity_vec`); callback (interval command resample with curriculum update, `step_contact_targets`, motor DR every 201 steps, gravity schedule 401/397); terminated = base contact > 1 N or z < 0.05; time_out = `episode_length_buf > max_episode_length` (1001). All WTW step counts come from `WtwCfg.dt` (float32-rounded, see WTW_TRAINING_EXPLAINED §2 and §16.15), not from IsaacLab's `step_dt`.
* `_get_rewards()`: WTW terms → ji22 combination → `episode_sums`, `command_sums`.
* `_reset_idx(ids)`: WTW `reset_idx` (resample + curriculum, motor DR, joints `q_default·U(0.5,1.5)`, root pose/vel, buffers, lag reset, `gait_indices=0`, `extras["train/episode"]`), then `super()._reset_idx(ids)`.
* `_get_observations()`: 70-d obs from **cached pre-reset base quantities and post-reset joint state** (WTW behavior) + noise + clip; priv obs; history update; then the last-action/target bookkeeping.

## 6. Mini Cheetah configuration (derived; not from WTW, so validate)

| item | value | source / rationale |
|---|---|---|
| URDF | `mini_cheetah_simple.urdf` → our merge (keep `*_foot_fixed`); foot mass 0 → 1e-3 kg | Has foot links (needed by the gait rewards); simple cylinder collisions |
| joint and foot order | `[FL, FR, RL, RR]` by name (the URDF's own order) | same convention as Go1 |
| init z | 0.32 m | rapid-locomotion-rl |
| default joints | hips FL/RL +0.1, FR/RR −0.1; thighs −0.8; calves +1.62 | rapid-locomotion-rl |
| actuation | PD Kp 20, Kd 0.5; τ_max from URDF (18/18/26 N·m); same lag and motor DR | rapid-locomotion-rl + WTW |
| action scale / hip reduction / decimation | 0.25 / 0.5 / 4 | rapid-locomotion-rl |
| `base_height_target` | 0.27 m | Go1 uses 0.30 ≈ 0.91 × its nominal 0.33 m standing height; MC nominal ≈ 0.29 m |
| body-height command | [−0.22, 0.13] | Go1 range × 0.88 |
| footswing height | [0.03, 0.30] | |
| stance width / length | [0.09, 0.39] / [0.35, 0.45] | hip y-spacing 0.222 vs 0.255 m (×0.87); hip x-spacing ≈ equal |
| contacts | penalize thigh, calf; terminate base | WTW-Go1 style |
| self-collision filter | Mini Cheetah only: FL_hip↔FR_hip and RL_hip↔RR_hip excluded; their capsules overlap at every pose, an artifact of capsule sizing (ISSUE-010). Stored as `RobotSpec.filtered_collision_pairs` and baked into the cached USD | S2b |
| Play control | P (WTW's play script forces `actuator_net`, which exists only for Go1) | S2c |
| everything else | identical to Go1 (`train.py`) | "same training structure" requirement |

## 7. Milestones, delivered as Codex build-loop slices

Each slice: Claude writes a self-contained brief → Codex implements and runs the CPU tests → Claude reviews the diff, runs the CPU and GPU tests, and logs problems in `ISSUES_LOG.md` → up to 3 fix rounds per slice.

| # | Slice | Codex delivers | Done when (Claude verifies) |
|---|---|---|---|
| M0 | **Environment** (Claude + user, not Codex) | — | **done 2026-12-12** (SETUP.md "Setup record"): Isaac Sim 6.2 starts headless, IsaacLab Anymal-C direct task runs 10 iterations, GPU runner verified, existing envs untouched |
| S1 | **Pure-python core** (done 2026-12-12 as S1a core, S1b learner, S1c URDF tools; 88 unit tests; S1c's GPU capsule check pending) | scaffold (`pyproject`, `.gitignore`, package), `curriculum.py`, `gait.py`, `commands.py`, `rewards.py`, `history.py`, `actuators.py`, `math_utils.py`, `urdf_tools.py`, `learn/*` (minus the vec env), unit tests | `pytest tests/unit` green. **Golden tests** against the WTW reference code (imported from `third_party/walk-these-ways` with isaacgym stubbed out): curriculum sampling/update with the same seed; gait clock and desired contacts; each reward on random tensors; PPO update on a fixed seed with synthetic data. URDF merge preserves total mass and COM; Go1 → 17 bodies, 12 joints |
| S2 | **Assets + env** (done 2026-12-12; 4096-env scale check with DR on passed 2026-12-13. S2a assets; S2b core env + fixes for ISSUE-009/010/011; S2c physics DR (per-env friction/restitution, base payload with mass-ratio inertia, 401/397 gravity schedule with WTW's startup quirk) and Play tasks. 102 unit + 44 sim tests; 4000-env Go1 ≈ 236k env-steps/s before DR, on an idle GPU) | `assets/robots.py`, asset data copy, `wtw_env_cfg.py`, `go1_cfg.py`, `mini_cheetah_cfg.py`, `wtw_env.py`, registration, `inspect_assets.py`, `smoke_test.py`, `tests/sim/*` | GPU: assets convert; joint and foot order assertions; masses/limits match the URDF; 64-env smoke test runs 200 steps with finite values; obs layout test (70/2/2100); zero-action standing test (robot stays up 5 s, no DR) |
| S3 | **Learner integration + scripts** (done 2026-12-13. S3a: `WtwVecEnv`, `train.py` with resume and `--wtw_params`, exit watchdog for scripts. S3b: `wtw_isaaclab/eval/` (jit policy loader, fixed-command rollout, ACCEPTANCE metrics and checks), `play.py`, `evaluate.py`, `eval_pretrained_wtw.py`. 512 envs ≈ 20–27k env-steps/s on a shared GPU) | `vec_env.py`, `runner.py` wiring, `logger.py`, `scripts/train.py`, `play.py`, `evaluate.py`, `eval_pretrained_wtw.py` | GPU: `train.py --num_envs 512 --max_iterations 20` runs, writes metrics.jsonl/TB/checkpoints/jit; resume works; `eval_pretrained_wtw.py` produces a JSON report |
| S4 | **Parity fixes** (S4a done 2026-12-13: ISSUE-012 joint/foot order → released policy passes all 23 §2 checks at 256 envs × 20 s. Remaining: the 1000-iteration §3 band check) | fixes from the pretrained-policy parity report and short training runs | Parity thresholds (ACCEPTANCE §2) met; 1000-iteration Go1 run within the reference band (ACCEPTANCE §3) |
| S5 | **Full Go1 run** (Claude launches in the background; long-running) | fixes only if needed | ≥ 25k iterations; curriculum expansion and final-policy metrics (ACCEPTANCE §3–4) |
| S6 | **Mini Cheetah** | config tuning if needed | ACCEPTANCE §5 |
| S7 | **Docs** | README usage, results tables, plots | docs reflect the final code; ISSUES_LOG complete |

## 8. Test strategy

* **Unit (CPU, seconds):** run by Codex inside its sandbox and by Claude in review. No Isaac Sim import. Golden comparisons against the WTW source wherever logic is pure (curriculum, gait, rewards, PPO math, storage/GAE, history, lag, PD/actuator net, URDF merge).
* **Sim (GPU, minutes):** `pytest -m sim tests/sim`. Codex runs them with `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q` (its own sandbox has no GPU device); Claude re-runs them in review. If the runner isn't approved, Claude runs them and relays failures. Asset structure, ordering, obs layout, reset semantics, termination, DR application (read back friction/mass from PhysX), gravity schedule, effort-mode torque passthrough.
* **Parity (GPU):** `eval_pretrained_wtw.py`, run with WTW's released policy, DR off.
* **Learning (GPU, hours):** short runs (1k iterations) compared against the WTW reference curve; the full run compared on curriculum expansion; final `evaluate.py`.

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Joint/body order mismatch (IsaacLab breadth-first) | policy garbage, wrong hip scaling, wrong gait feet | explicit name lists + `preserve_order=True`; a sim test asserts names in order |
| IsaacLab 3.0's URDF importer dropped `replace_cylinders_with_capsules` (deprecated no-op); WTW relies on IsaacGym's cylinder→capsule swap. Go1 has 4 cylinder hip colliders, Mini Cheetah 16 (hips, thighs, calves) | contact geometry differs, mainly for Mini Cheetah's thigh/calf contacts | our URDF preprocessor emits each capsule as cylinder + 2 sphere caps with `isaac:source_geometry` breadcrumbs, which the Isaac Sim 6.2 importer rebuilds into a `UsdGeom.Capsule` (see ISSUES_LOG RISK-11; IsaacGym's exact capsule dimensions to confirm); `inspect_assets.py` lists collider types |
| PhysX folding the decimation loop into one call (IsaacLab 3.0 `physics_manager.handles_decimation()`) | WTW's per-substep torque/lag would run once per policy step | PhysX returns False (only Newton folds); a sim test asserts `env._physics_handles_decimation is False` |
| URDF importer behavior (fixed-joint merge, inertia, armature, joint velocity limits) | different dynamics | own preprocessor; `inspect_assets.py` dumps PhysX masses, inertias, limits and compares with the URDF; set armature/friction = 0 explicitly; check the PhysX max joint velocity against the URDF |
| Actuator-net input sign / history semantics | wrong torques | golden test vs WTW's `eval_actuator_network`; standing test; pretrained parity |
| Contact force semantics (IsaacLab sensor vs IsaacGym net force) | contact rewards and termination differ | sensor on all robot bodies, `history_length=1`, `update_period=0`; foot-force sanity test while standing (Σ F_z ≈ m·g) |
| Material combine mode / per-env materials (PhysX 64k material limit) | friction DR wrong | `average` on both; read back via `get_material_properties`; 4000 unique values ≪ 64k |
| Gravity API differs between backends | DR missing | PhysX backend only (asserted); test reads back the sim gravity |
| Velocity frame (COM vs link) | tracking reward offsets | use `root_com_lin_vel` (IsaacGym root velocity is the COM velocity); note in ISSUES_LOG; parity test |
| Throughput / VRAM (GPU shared with another job) | long wall-clock | 4000 envs ≈ WTW; benchmark in S3; fall back to 2048 envs with the same samples per iteration via `num_steps_per_env=48` only if needed (documented deviation) |
| numpy curriculum on the CPU every step | slowdown | same as WTW; optimize only if profiling shows > 15% overhead |
| Codex sandbox can't run Isaac Sim (verified: no `/dev/nvidia*` inside it) | Codex can't check its own sim code | GPU runner (D12); fallback: Claude runs sim tests and relays failures |
| Jobs from the runner run Codex-written code outside Codex's sandbox | a buggy test could damage files | bubblewrap jail: host read-only, only the project folder writable (minus `.git/`, `third_party/`), no network, jobs limited to `pytest` and project `.py` scripts, one at a time with a timeout; everything it can touch is in git and reviewed |

## 10. Build-loop logistics

* **Codex invocation.** Through the Codex plugin for Claude Code (`openai/codex-plugin-cc` 1.0.6), installed for this project only (`.claude/settings.local.json`). It needs Node ≥ 18.18 and a `codex` binary on `PATH`: Node 24.24.0 and Codex CLI 0.177.3 live in `~/.local/opt/` and are linked from `~/.local/bin/` (SETUP.md §6). Each slice: `/codex:rescue --fresh <brief>`; fix rounds: `/codex:rescue --resume <fix list>`. Codex runs in its workspace-write sandbox: it can write this folder (not `.git/`), read the rest of the disk, and has no network.
* **GPU jobs.** At the start of each slice that needs the GPU, Claude starts the runner (`python3 tools/gpu_bridge.py serve --env wtw-isaaclab`, background; approved 2026-12-12); Codex calls `python3 tools/gpu_bridge.py run -- …` for sim tests and smoke runs. Long training runs (S5) are started by Claude directly, not through the runner.
* **Branching.** Commit the planning docs on `main` as the base commit, then work on `codex/wtw-isaaclab-port`. Codex never commits; Claude commits only when you approve.
* **Issue logging.** Every failure found in review or testing gets an `ISSUES_LOG.md` entry (symptom, root cause, fix, verification command) before the fix brief goes to Codex.
