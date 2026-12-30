# Migration plan: WTW from IsaacGym to IsaacLab 3.0

Status: **rev 4, the plan's queue ended 2026-12-26 and its verdicts are recorded; the second Go2 training (seed 2, owner's word of 2026-12-26) is scored (2026-12-27, §13): it passes §7.3 and both parts of §7.4, with its last checkpoint written inside a clipping episode of the training; the first run's verdict stays, and how the two runs combine is the owner's decision (SESSIONS §4)** (rev 2: Codex plugin, GPU runner, all code inside this folder; rev 3: IsaacLab v3.0.0's real pins, Isaac Sim 6.2.0 + torch 2.11/CUDA 13.0, installed and verified; rev 4, 2026-12-14: Codex's independent review adopted, see §12 and `docs/audits/2026-12-14_independent_review_triage.md`; its code slices S5c, S5d, S5e and R1 are written and unit-tested, GPU checks pending; 2026-12-16: the Go1 rerun was lost and was repeated from scratch; 2026-12-17: the fresh run finished, §3 `marginal`; 2026-12-18: it passes §4, NOTE-S5f; 2026-12-21: Mini Cheetah passes §5 under criteria v3, NOTE-S6c; 2026-12-23: Go2 extension started, §13: reference checked out and read, ACCEPTANCE §7 frozen as criteria v4, Go2 slices G2 and G3a written and checked on the CPU, simulator checks queued; replication audit by Claude and Codex, NOTE-A2 and `docs/audits/2026-12-23_replication_triage.md`; its diagnostics slices A3a and A3b applied, NOTE-A3; the same day the simulator suite passed 81 of 81 after the Go2 stance tests were corrected (ISSUE-017), the released Go2 policy passed §7.2, and frozen-checkpoint rollouts established the mechanism of the late shift, NOTE-A4; an off-by-default switch that clears the observation history at an episode reset was added and tried in short replays, NOTE-X1; 2026-12-25: the full Go1 run with that switch finished without the late shift, NOTE-X1; a second Go1 seed with WTW's behaviour did not learn at all (curve check `fail` in 12 of 16 rows, NOTE-S5h; a 1,060-iteration rerun of seed 1 on today's code equals the run of 2026-12-17 in every logged value and in the saved weights at 0, 400 and 800, so the code changes since then are not the cause; of five seeds run to 1,060 iterations with WTW's behaviour, four are inside the tracking bands at 1,000 and seed 2 is not, an early clipping episode began in three of the five and ended in two, and seed 2 learns when the history is cleared at a reset; the failure rate behind one event in five is not established), the Go2 final-policy scorer G3b is frozen and the released Go2 policy is measured under the final protocol, NOTE-G2; 2026-12-26: the Go2 full run passes §7.3 and §7.4(a) and fails §7.4(b) in the two body-height response rows, §13, NOTE-G5 to NOTE-G7; the queue of 34 jobs ended at 11:19 with none failed; 21:50: the owner ordered a second Go2 training with seed 2, scored by the same frozen rule and reported beside the first, §13; 2026-12-27: that run ended 07:28 and is scored, §7.3 16 of 16, §7.4(a) 23 of 23, §7.4(b) flat 27 of 27 and DR 4 of 4, its training not settled at the end, NOTE-G8). Companion docs:
[WTW_TRAINING_EXPLAINED.md](WTW_TRAINING_EXPLAINED.md) (what we replicate),
[SETUP.md](SETUP.md) (environment), [ACCEPTANCE_METRICS.md](ACCEPTANCE_METRICS.md) (definition of done),
[ISSUES_LOG.md](ISSUES_LOG.md) (problems found and how they were fixed).

## 1. Goal and scope

Re-implement WTW's simulation training stack on **IsaacLab v3.0.0 + Isaac Sim 6.2.0** (Python 3.12, torch 2.11 + CUDA 13.0; IsaacLab's own pins) on Ubuntu 24.04 / RTX 5080, in the conda env `wtw-isaaclab`. Behavior must match the IsaacGym version closely enough that:

1. **WTW's own pretrained Go1 policy runs in our IsaacLab Go1 env** with the gait and velocity tracking listed in the acceptance doc. This is a sim-to-sim parity check of observations, actions, actuators, and physics, with no training needed.
2. **Training from scratch reproduces WTW's learning curves** (tracking-reward growth, curriculum expansion, final command ranges) for Go1.
3. **Mini Cheetah trains with the same structure** (same env class, rewards, curriculum, and learner), using a robot config derived from WTW's predecessor repo.
4. Checkpoints are exported in WTW's format (`body_latest.jit`, `adaptation_module_latest.jit`, and from S5d a `parameters.pkl` holding the `Cfg` mapping that `go1_gym_deploy` reads), so they can be used with `go1_gym_deploy` unchanged. This is checked offline against the upstream reader; no hardware test is in scope.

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
| `AssetOptions` (density 0.001, damping 0, armature 0, thickness 0.01, capsules, effort mode, self-collision on) | `UrdfFileCfg`: `fix_base=False`, `merge_fixed_joints=False` (pre-merged), `self_collision=True`, `replace_cylinders_with_capsules=True`, `joint_drive` target `none` with 0 gains, `RigidBodyPropertiesCfg(linear_damping=0, angular_damping=0, max_linear_velocity=1000, max_angular_velocity=1000, max_depenetration_velocity=1.0)`, `ArticulationRootPropertiesCfg(enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0)`, `CollisionPropertiesCfg(contact_offset=0.01, rest_offset=0.0)`, joint armature 0, friction 0. `thickness` has no counterpart here; public documentation points to it having no effect under PhysX, which is not shown (RISK-14) |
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
| S1 | **Pure-python core** (done 2026-12-12 as S1a core, S1b learner, S1c URDF tools; 88 unit tests; S1c's capsule output is rebuilt since S2a and verified on the GPU, ISSUES_LOG RISK-11) | scaffold (`pyproject`, `.gitignore`, package), `curriculum.py`, `gait.py`, `commands.py`, `rewards.py`, `history.py`, `actuators.py`, `math_utils.py`, `urdf_tools.py`, `learn/*` (minus the vec env), unit tests | `pytest tests/unit` green. **Golden tests** against the WTW reference code (imported from `third_party/walk-these-ways` with isaacgym stubbed out): curriculum sampling/update with the same seed; gait clock and desired contacts; each reward on random tensors; PPO update on a fixed seed with synthetic data. URDF merge preserves total mass and COM; Go1 → 17 bodies, 12 joints |
| S2 | **Assets + env** (done 2026-12-12; 4096-env scale check with DR on passed 2026-12-13. S2a assets; S2b core env + fixes for ISSUE-009/010/011; S2c physics DR (per-env friction/restitution, base payload with mass-ratio inertia, 401/397 gravity schedule with WTW's startup quirk) and Play tasks. 102 unit + 44 sim tests; 4000-env Go1 ≈ 236k env-steps/s before DR, on an idle GPU) | `assets/robots.py`, asset data copy, `wtw_env_cfg.py`, `go1_cfg.py`, `mini_cheetah_cfg.py`, `wtw_env.py`, registration, `inspect_assets.py`, `smoke_test.py`, `tests/sim/*` | GPU: assets convert; joint and foot order assertions; masses/limits match the URDF; 64-env smoke test runs 200 steps with finite values; obs layout test (70/2/2100); zero-action standing test (robot stays up 5 s, no DR) |
| S3 | **Learner integration + scripts** (done 2026-12-13. S3a: `WtwVecEnv`, `train.py` with resume and `--wtw_params`, exit watchdog for scripts. S3b: `wtw_isaaclab/eval/` (jit policy loader, fixed-command rollout, ACCEPTANCE metrics and checks), `play.py`, `evaluate.py`, `eval_pretrained_wtw.py`. 512 envs ≈ 20–27k env-steps/s on a shared GPU) | `vec_env.py`, `runner.py` wiring, `logger.py`, `scripts/train.py`, `play.py`, `evaluate.py`, `eval_pretrained_wtw.py` | GPU: `train.py --num_envs 512 --max_iterations 20` runs, writes metrics.jsonl/TB/checkpoints/jit; resume works; `eval_pretrained_wtw.py` produces a JSON report |
| S4 | **Parity fixes** (done 2026-12-14. S4a: ISSUE-012 joint/foot order → released policy passes all 23 §2 checks at 256 envs × 20 s. 1000-iteration Go1 run with the released run's config passes all three §3 checks, and its reward terms match WTW's log within single-seed noise; NOTE-S4. S4b–S4d, 2026-12-14: GPT-6.3-Astra audit, 33 findings triaged and fixed; ISSUE-014) | fixes from the pretrained-policy parity report and short training runs | Parity thresholds (ACCEPTANCE §2) met; 1000-iteration Go1 run within the reference band (ACCEPTANCE §3) |
| S5 | **Full Go1 run** (Claude launches in the background; long-running) | fixes only if needed | ≥ 25k iterations; curriculum expansion and final-policy metrics (ACCEPTANCE §3–4). *2026-12-14: the run on pre-audit code passes §3 (NOTE-S5b); S5a added the §4 evaluator, S5b fixed the Kit shutdown race; §4 shows a robustness and top-speed gap. The old angular-speed cap (ISSUE-014 A-02) is a credible contributor, but the rerun also changes episode synchronization and timeout bootstrapping, so it cannot isolate the cap (NOTE-S5c, ISSUE-015). Final policy: the rerun on fixed code started 2026-12-14 20:48 and was killed at iteration 9,370 when the desktop app quit (ISSUE-016); it was removed at the user's request. 2026-12-17: the fresh 25,000-iteration run finished (`runs/go1/2026-12-17/train/161725.469534`, exit 0, 7.6 h). §3 scores `marginal` (NOTE-S5e). 2026-12-18: §4 passes on the run's own grid, flat 27 of 27 and DR survival 4 of 4, with pace under DR passing on the three-seed mean only (0.957; seed 1 at 0.944). On WTW's grid it matches or exceeds the released policy on flat tracking; the first run fails §4 (NOTE-S5f). Open: the owner's decision on the `marginal` §3. Verdicts follow ACCEPTANCE "Scoring rules" (criteria v2); §12.* |
| S5c | **Evaluation protocol** (ISSUE-015; brief `S5c_eval_protocol.md`) | acceptance-eligibility in `--final` reports; `--distribution` (WTW's own grid or the run's); the released policy runs `--final`; seeded, logged gravity traces shared by all policies and three seeds for DR survival; guards for gait settings; WTW's `observe_gait_commands` guard; shared command postprocessing and first-episode bookkeeping; corrected paper references | unit tests green; sim tests pass once the GPU is free; a one-env, one-step `--final` report cannot say PASS. *2026-12-14: code reviewed, unit tests green. 2026-12-17: the three new sim tests ran and pass (NOTE-S5e); 2026-12-18: the protocol produced the evaluation matrix (NOTE-S5f).* |
| S5d | **Training provenance, resume, guards, deploy export** (ISSUE-015; brief `S5d_train_provenance.md`) | final curriculum record saved with the final model; atomic checkpoint writes; `run_info.json` with commit, diff digest, `source.diff` and package versions; resume validates grids, bounds the curriculum by the checkpoint iteration and loads a WTW export's own `parameters.pkl`; robot/controller guards before Kit starts; `parameters.pkl` export for `go1_gym_deploy` | unit tests green, including a 400-iteration checkpoint beside a 500-iteration grid and the upstream deploy reader loading our export. *2026-12-14: done (ISSUE-015).* |
| S5e | **Scoring tools and tidy** (after S5c and S5d; brief `S5e_scoring_tools.md`) | `scripts/check_curves.py` with the frozen §3/§5 rule; evaluation reports record the same code identity as training runs; one shared scene-setup helper for the scripts | unit tests green; the tool reproduces the review's table for both Go1 runs. *2026-12-14: done; first run `pass`, rerun `incomplete` with one `marginal` at iteration 5,100 (ISSUE-015).* |
| R1 | **GPU runner: parallel jobs** (planned 2026-12-14; see §11) | `serve --slots N`. Each request declares its GPU memory need (`run --gpu-mem MiB`, default 4000); the server starts a job only if `nvidia-smi` free memory minus 1 GiB covers it, and keeps a started job's need reserved until its measured use reaches it. Oldest job first, but a short job (timeout ≤ 1 h) may start ahead of a job waiting for memory, unless that job has waited 30 min. Per-job peak GPU memory, peak RSS and mean CPU go into the result JSON. `status` lists running jobs and free memory. Old requests and clients keep working. A failed `nvidia-smi` query admits nothing until the next good reading; only a machine without `nvidia-smi` falls back to one unchecked job at a time. Sampling runs at most once per 2 s while jobs run or wait and once per 30 s when idle. Also (ISSUE-015 B8): a client that gives up because the server stopped withdraws its request if it is still unclaimed | unit tests for admission, reservation, backfill and accounting; after the Go1 rerun ends, two short sim jobs run at once with their peak memory recorded. *2026-12-14: code reviewed over two rounds, unit tests green. 2026-12-16: the new runner is live with two slots and ran two CPU-only jobs at once; 2026-12-17: two GPU jobs ran at once, a Go1 `--final` evaluation (1,000 envs; 2.8–3.3 GB measured) beside Mini Cheetah training (4,000 envs; 5.9–6.1 GB measured), so the check is closed (NOTE-S6a).* |
| S6 | **Mini Cheetah** (runs in runner slot A after the Go1 rerun, and only once S5d's guards and the §5 scoring rule are in; §11, §12) | config tuning if needed | ACCEPTANCE §5. *2026-12-17 23:08: the 25,000-iteration run started beside the Go1 §4 evaluation (`runs/mini_cheetah/2026-12-18/train/040843.006444`; NOTE-S6a).* *2026-12-21 (NOTE-S6b): the run ended with exit 0 after 8.0 h. The policy checks (10 of 10), the standing test and the curriculum check pass. The adaptation-loss clause of the stability row fails (1.104 over 9,500–9,990 against 1.000 over 0–490); WTW's own Go1 log fails the same clause (0.992 against 0.926). Under criteria v2 S6 is not passed; whether to replace the clause (criteria v3) is the owner's decision.* *2026-12-21, later (NOTE-S6c): the owner adopted criteria v3 for that clause (mean over 1,000–1,990 below the mean over 0–490, and mean over 9,500–9,990 below the row at iteration 0; changed after the result was known). Rescored: curves `pass`, 6 of 6 rows. **S6 passes ACCEPTANCE §5 under criteria v3.*** |
| S7 | **Docs and release** | README usage, results tables, plots, known differences; the curriculum's CPU share measured once (ACCEPTANCE §6) | docs reflect the final code; ISSUES_LOG complete; a clean checkout passes the unit suite and, through the GPU runner, the sim suite |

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
| Throughput / VRAM (GPU shared with another job) | long wall-clock | measured budgets and parallel-job rules in §11; 4000 envs ≈ WTW; benchmark in S3; fall back to 2048 envs with the same samples per iteration via `num_steps_per_env=48` only if needed (documented deviation) |
| numpy curriculum on the CPU every step | slowdown | same as WTW; optimize only if profiling shows > 15% overhead |
| Codex sandbox can't run Isaac Sim (verified: no `/dev/nvidia*` inside it) | Codex can't check its own sim code | GPU runner (D12); fallback: Claude runs sim tests and relays failures |
| Jobs from the runner run Codex-written code outside Codex's sandbox | a buggy test could damage files | bubblewrap jail: host read-only, only the project folder writable (minus `.git/`, `third_party/`), no network, jobs limited to `pytest` and project `.py` scripts, one at a time (two after R1) with a timeout; everything it can touch is in git and reviewed |

## 10. Build-loop logistics

* **Codex invocation.** Through the Codex plugin for Claude Code (`openai/codex-plugin-cc` 1.0.6), installed for this project only (`.claude/settings.local.json`). It needs Node ≥ 18.18 and a `codex` binary on `PATH`: Node 24.24.0 and Codex CLI 0.177.3 live in `~/.local/opt/` and are linked from `~/.local/bin/` (SETUP.md §6). Each slice: `/codex:rescue --fresh <brief>`; fix rounds: `/codex:rescue --resume <fix list>` (resume finds only threads the same chat started and whose job records are still on disk; after an app restart or from another chat, a fix round goes out with `--fresh` as a self-contained brief). Since 2026-12-25 the roles are split across three chats (`docs/SESSIONS.md`): the review chat alone sends Codex jobs, the training chat alone starts and feeds the GPU runner. Codex runs in its workspace-write sandbox: it can write this folder (not `.git/`), read the rest of the disk, and has no network.
* **GPU jobs.** At the start of each slice that needs the GPU, Claude starts the runner (`python3 tools/gpu_bridge.py serve --env wtw-isaaclab`, background; approved 2026-12-12); Codex calls `python3 tools/gpu_bridge.py run -- …` for sim tests and smoke runs. Long training runs go through the runner too (a direct launch outside it was refused on 2026-12-14). Claude submits them from a script in `.sim/scratch/` that waits until the GPU has room. How many jobs run at once, and when, follows §11.
* **Branching.** Commit the planning docs on `main` as the base commit, then work on `codex/wtw-isaaclab-port`. Codex never commits; Claude commits only when you approve.
* **Issue logging.** Every failure found in review or testing gets an `ISSUES_LOG.md` entry (symptom, root cause, fix, verification command) before the fix brief goes to Codex.

## 11. GPU resource plan (measured 2026-12-14)

One RTX 5080 (16.3 GB), 24 CPU cores and 46 GB RAM, shared with training runs from your other projects.

**Measured per job**

| job | GPU memory | CPU | RAM | time |
|---|---|---|---|---|
| Go1 training, 4000 envs | 6.1 GB | 1.3 cores | 6.4 GB | 1.08 s/iteration alone (≈ 89k env-steps/s; 25k iterations ≈ 7.5 h). 1.82 s/iteration while another training shares the GPU (25k ≈ 12.6 h) |
| G1 humanoid training from the symm-rl project, 512 envs (for comparison) | 6.1 GB | 1.2 cores | 7.2 GB | — |
| Short Kit jobs, ≤ 2048 envs: sim tests, smoke tests, `evaluate.py`, `play.py`, `eval_pretrained_wtw.py` | ≈ 3.4–3.5 GB (estimate from the 1024- and 2048-env memory probes of 2026-12-13; not yet measured per job) | ≈ 1 core | ≈ 5 GB (estimate) | sim suite ≈ 1 min, one sim test file ≈ 15 s, smoke test 12 s, `play.py` 10 s, `eval_pretrained_wtw.py` 1.5 min, `evaluate.py` 3 min, each `evaluate.py --final` ≈ 5 min |
| Mini Cheetah training, 4000 envs (measured 2026-12-17) | 5.9–6.1 GB | 1.4 cores | 6.8 GB | 1.6–1.7 s/iteration beside a 1,000-env evaluation |
| Go2 training, 6,800 envs (measured 2026-12-25, NOTE-G4) | 7.9 GB | 1.5 cores | 9.0 GB | 1.73 s/iteration alone (≈ 94k env-steps/s; 20,000 iterations ≈ 9.6 h) |
| `play.py --video` clip, one env with RTX rendering (measured 2026-12-29, NOTE-V1, NOTE-V1b, NOTE-V1c) | 4.5–4.6 GB for Go1, Go2 and Mini Cheetah | 2.1 cores (8.9 on the first rendering run) | 9.6 GB (15.4 GB on the first rendering run) | 25–27 s for a 10 s clip and 18 s for a 5 s clip once the render caches exist; 119 s for the first rendering run |
| `evaluate.py --final`, 1,000 envs (measured 2026-12-17) | 2.8–3.3 GB flat, 3.5 GB peak with `--dr train` | 1.2 cores | 4.9–5.1 GB | beside a 4,000-env training: flat 8.6–10 min, `--dr train` (three seeds) 7.2–7.8 min |
| Video recording | not implemented yet. It needs camera rendering, so measure it before running it beside other jobs | | | |

Sources: `nvidia-smi` and `ps` while both trainings ran (2026-12-14 22:13). Iteration times come from the logs of both 25k runs (1,443 samples alone, 1,406 shared). Durations are medians of the runner's results in `.sim/bridge/results/`.

**What limits parallel jobs**

- *GPU memory sets how many.* Keeping 1 GiB free: two trainings fit (12.2 GB) with nothing else beside them; one training plus two short jobs fits (≈ 13.1 GB); three trainings don't.
- *GPU time sets how fast.* The GPU takes turns between processes. With two trainings it showed 86% utilization but drew only 91 of 360 W: the kernels are small, and the processes wait for each other rather than for compute. Our training slowed by 69% while another training shared the GPU. If the other run slows by the same factor, two trainings together take ≈ 1.7× as long as one, against 2× back to back: about 15% saved, not half.
- *CPU and RAM are not limits.* Load ≈ 3 of 24 cores, and 22 GB of RAM free with two trainings running.
- CUDA MPS would let the processes' kernels overlap instead of taking turns. It is a system-wide daemon that would also affect your other projects, so it is not planned.

**Rules**

1. At most two of our GPU jobs at once (runner `--slots 2`, slice R1).
2. A job starts only when free GPU memory, minus 1 GiB, covers its declared need: 6.5 GB for a 4000-env training, 4 GB for anything else. Your own runs count against this, and ours never stop theirs.
3. Waiting jobs start oldest first. A short job may start ahead of a training that is waiting for memory, unless that training has waited 30 min.
4. Run two trainings at once only when both are needed anyway (for example the Mini Cheetah run beside a second Go1 seed). It saves ≈ 15%, not half.
5. Evaluations and tests run beside a training. They cost it minutes, and they no longer wait hours for the slot.
6. Never restart the runner while a job runs: stopping the server kills its job (`Server.run_job`).

**Schedule**

| phase | slot A | slot B, and CPU work |
|---|---|---|
| until the symm_rl_isaaclab project was done (2026-12-17 10:14) | nothing of ours | nothing of ours on the GPU |
| 2026-12-17 11:14–18:52, started by the gate below | Done: sim suite 58 passed; §2 parity 23/23; fresh S5 Go1 run, 25,000 iterations, exit 0 | — |
| 2026-12-17 23:06 to 2026-12-18 00:42 | S6 Mini Cheetah training (started 23:08, NOTE-S6a) | Done: §3 scored on the CPU, `marginal` (NOTE-S5e). §4 evaluation matrix, 11 jobs one after another: the fresh run passes (NOTE-S5f) |
| after the Go1 run (S6 started 2026-12-17 23:08, while the §4 evaluation matrix runs in slot B) | S6 Mini Cheetah 25k training (≈ 7.5 h alone) | R1 check: two short jobs at once, with their measured memory replacing the estimates above. Go1 §3 curve checks (CPU). Then the §12 evaluation matrix (≈ 1.5 h of short jobs beside the training) |
| during the Mini Cheetah run | MC training. Check §5 stability at 2k iterations | If Go1 §4 fails: diagnosis jobs. If it passes narrowly: optionally a second Go1 seed (≈ 12.6 h beside MC) |
| after the Mini Cheetah run | MC evaluation (§5). *Done 2026-12-21: one clause fails under criteria v2 (NOTE-S6b); all of §5 passes under criteria v3 (NOTE-S6c)* | S7 docs, plots and results tables |

**Order between projects (user decision, 2026-12-16).** Our queued work starts only after the symm_rl_isaaclab project has finished its own. `.sim/queue/after_symm_rl.py` (not tracked by git) enforces it:

- It opens when every queue folder of that project ends with "scheduler finished" and none of its processes has run for 60 minutes. Follow-up queues added later count too. A queue that died unfinished is not "finished": the gate then holds.
- It checks again between our tests and our training. If that project starts something new after our training has begun, both share the GPU; nothing is stopped.
- State: `.sim/queue/status.txt`. Start without waiting: create `.sim/queue/START_NOW`. Cancel: kill the process in `.sim/queue/gate.pid`.
- The gate and the runner run detached from the desktop app, so quitting the app doesn't end them (ISSUE-016). Logging out or rebooting does.
- Don't edit the code while this is pending: the jobs run the working tree as it is when they start.

## 12. Changes adopted from the independent review (rev 4, 2026-12-14)

Codex reviewed the project state on 2026-12-14 (`docs/audits/2026-12-14_independent_review.md`). Claude verified its claims and adopted all of them, five in reduced form (`docs/audits/2026-12-14_independent_review_triage.md`; ISSUE-015). What changes in this plan:

**What was wrong in the plan's own execution**

- S5's evaluator and two of its thresholds were finished after the first policy existed, and the curve scorer lived in an untracked scratch file with a rule the acceptance doc did not state. From now on a long run starts only when its scoring rule and evaluator are frozen (ACCEPTANCE "Scoring rules").
- The reference for §4 used our run's command grid because the docs claimed WTW's run saved none. It does. The reference is re-measured on WTW's grid.
- The DR-survival comparison rested on three unpaired gravity draws per gait, and "traced to the angular-speed cap" claimed more than one changed run can show.

**Order of work**

1. Now, CPU only, while the rerun trains: S5c and S5d in parallel (disjoint files), then S5e and R1. *Done 2026-12-14: 303 unit tests pass.*
2. *Changed 2026-12-16: the rerun was lost (ISSUE-016).* The sim suite and the §2 parity suite now run before the fresh Go1 run. When that run ends, score it. First `scripts/check_curves.py` (§3), then the evaluation matrix below. No tuning before this verdict.
3. Evaluation matrix, each cell a `--final` flat report and a three-seed DR report:

   | policy | on WTW's grid (49,500) | on its own final grid |
   |---|---|---|
   | WTW released | reference | same grid |
   | first port run (pre-audit code) | comparison | diagnostic (grid 500 iterations older than the model) |
   | fresh Go1 run (fixed code) | comparison | **acceptance verdict** |

   Plus the §2 parity suite for the released policy on the new code (23 checks).

   *Done 2026-12-18 (NOTE-S5f): the fresh run passes both acceptance reports (flat 27/27, DR 4/4, pace DR narrowly); the released policy passes 27/27 and 4/4 on its own grid; the first run fails (flat 25/27 on its own grid, DR 2/4 on both). The first run's own-grid reports carry role `acceptance`, not diagnostic: the grid is 499 iterations older than the model, inside the limit. Parity: 23/23 (NOTE-S5e).*
4. Resume-continuity diagnostic (Claude's addition): resume WTW's released checkpoint in our env for 200 iterations and compare the first logged reward terms with WTW's last rows. It tells whether the large late-training penalty difference (joint limits −0.5 here, −52 in WTW at 20k) is learned behaviour or a difference in our joint-limit and collision accounting.

   *Done 2026-12-18 (NOTE-S5g): no gross accounting gap. Our simulator logs −6.2 (joint limits) and −3.6 (collisions) per episode for WTW's policy, against −19.9 and −7.7 in WTW's last rows, and −7.5 and −2.4 for our own policy under the same conditions. The factor of 100 at 20k is timing: WTW's run shifts into the high-penalty regime at about iteration 7,500, ours at about 23,900. A control resume of our own run moved the logged rows by up to 7 times, so this test cannot resolve the remaining factor of 2–3.*
5. S6 Mini Cheetah starts once S5d's guards are in, alongside steps 2–4.
6. If the fresh Go1 run fails §4: locate the failures by speed, yaw rate and gravity before changing anything. A causal claim about the cap needs a training run with only the cap changed.
7. S7 closes the release. A repeatability claim would need two more Go1 seeds (≈ 20 GPU-hours or more); they are not scheduled unless you ask for them. One qualifying run supports "the port can reproduce WTW's result", not equivalence of training distributions.

## 13. Go2 extension (started 2026-12-23 on the owner's go-ahead)

**Goal.** Add the Unitree Go2 as a third trainable robot, and show that it works as well as the public Go2 version of WTW does.

**Reference ("the online version", confirmed by the owner 2026-12-23).** `github.com/Teddy-Liao/walk-these-ways-go2` at commit `d003207` (MIT): a copy of WTW for IsaacGym with `go1_gym` renamed to `go2_gym`. It is in `third_party/walk-these-ways-go2` as a pinned, read-only submodule with a partial, sparse checkout: 64 files, 66 MB, plus 32 MB of git data (the whole repository is 1.1 GB of videos, 52 checkpoints and the Unitree SDK). The fork's own `AGENTS.md` is not checked out and would not be instructions for this repo.

| item | what the reference does (read from the checkout, 2026-12-23) |
|---|---|
| training code | after undoing the rename, `legged_robot.py`, `curriculum.py`, `corl_rewards.py`, `history_wrapper.py`, all of `ppo_cse/*` and the helpers have **0 changed lines** against WTW @ `0e7236b`. Differences: the Go2 config, the terrain tile size (1.0 m instead of 5.0 m in `train.py`, defaults 0.5 instead of 8 in `legged_robot_config.py`) and the graphics device in `base_task.py`. The world is a flat plane, so the tile size changes only where robots spawn |
| robot | `resources/robots/go2/urdf/go2.urdf`: 15.02 kg, 12 joints with Go1's joint names, sphere feet of radius 0.022 m, box collisions on base and thighs, two extra `calflower` cylinders per calf, and `Head_upper` / `Head_lower` kept as separate bodies (`dont_collapse`) |
| `config_go2` | start height 0.34 m; default angles as Go1 (hip ±0.1, thigh 0.8 front and 1.0 rear, calf −1.5 rad); Kp 25, Kd 0.6; 4,096 envs |
| actuator | `train.py:32` sets `control_type = "actuator_net"` after `config_go2`, and `legged_robot.py:1239` loads `unitree_go1.pt`, byte-identical to WTW's file. **The Go2 is trained with Go1's actuator network**; Kp and Kd matter only on the real robot |
| released policy | `runs/gait-conditioned-agility/pretrain-go2/train/142238.667503`: 20,000 iterations. **It was not trained with the public `train.py`.** Its `parameters.pkl` has the learner settings of WTW's Go1 release, and its env config differs from that release in: 6,800 envs (not 4,000), start height 0.42 m (not 0.34), `reward_scales.torques` −0.0002 (not −0.0001), gravity range ±1 (not ±2), `terrain.curriculum` on, and `use_terminal_roll_pitch` on with `terminal_body_ori` 1.6. The last two are read nowhere in `legged_robot.py`; the terrain curriculum only adds a logged `terrain_level` and changes the spawn tile. Kp 20 / Kd 0.5 in the file are unused |
| its log | 2,000 rows to iteration 19,990. The command range grows earlier and further than in WTW's Go1 release: first trot growth at iteration 1,280 (Go1: 2,850), trot area 0.316 at the end (Go1 at 19,990: 0.185), largest v_x command 3.06 m/s |

**Reference files are data, never code** (ISSUES_LOG NOTE-G1). Every binary file of the release was inspected without loading it: the three pickles reference only `OrderedDict`, numpy array constructors and torch storage; the weights file is a plain state dict; the two TorchScript files and the actuator network contain only standard `torch.nn` code. Even so, nothing from the fork is executed or unpickled. `scripts/import_go2_reference.py` (G3a) converts the release once, with a data-only decoder, into a run directory in our own format (`runs/reference/go2/142238.667503`), and all tests, evaluations and trainings read that copy.

**Method.** R1: the released Go2 policy inside our simulator (no training). R2: the release's log against our training curve. R3: our 20,000-iteration policy against the released one under one protocol. Thresholds: ACCEPTANCE §7 (criteria v4, frozen 2026-12-23 before any Go2 simulation of ours).

| # | Slice | Who | Delivers | Done when |
|---|---|---|---|---|
| G0 | **Reference checkout** | Claude | the submodule above; AGENTS.md rules for it | done 2026-12-23 |
| G1 | **Read the reference** | Claude, CPU only | the code diff, the release's config, log and grids (decoded as data), ACCEPTANCE §7, this section | done 2026-12-23 |
| G2 | **Assets, config, task** | Codex (`docs/codex_briefs/G2_go2_assets_config.md`) | `copy_wtw_assets.py` vendors the Go2 URDF, meshes and license with checksums; `GO2` robot spec (Go1's actuator network); `go2_cfg()` and `robot_cfg()`; tasks `WTW-Go2-v0` and its Play variant; `--robot go2` in the training-side scripts; unit and sim tests | unit suite green; sim suite green through the runner; smoke test |
| G3a | **Reference import, parity suites, curves** | Codex | the data-only pickle decoder as a tested module; `scripts/import_go2_reference.py`; `train.py --wtw_params <yaml>`; Go2 fixed-command suites (§7.2); `check_curves.py` for Go2 (§7.3); criteria label v4 | the converted reference exists with recorded hashes; unit tests cover decoder, converter and scorer |
| G3b | **Final-policy comparison** | Codex | `evaluate.py --final` for Go2 with `--reference_report` and the §7.4(b) margins; eligibility rules for Go2 | unit tests cover the comparative scorer. **Frozen before the long run starts** |
| G4 | **Parity and a short run** | Claude, GPU | sim tests; the released Go2 policy in our simulator (§7.2); a 1,000-iteration Go2 run at 6,800 envs (memory, speed, early curve rows) | §7.1, §7.2 and the first rows of §7.3. A parity failure is root-caused before any long run |
| G5 | **Full run** | Claude, GPU, on the owner's go-ahead | the 20,000-iteration run with the release's parameters, the curve checks, and the final evaluation of both policies | ACCEPTANCE §7 |

Status of the slices, 2026-12-23 afternoon: G2 and G3a meet their "done when" (unit suite 488 passed; simulator suite 81 passed after the three stance tests were corrected, ISSUE-017; Go2 smoke test passed). Of G4, the simulator tests and §7.2 are done (the released Go2 policy passes 23 of 23 checks, `runs/eval/go2_20261223-124509.json`); the 1,000-iteration run at 6,800 envs is not started. §7.1 is met except the height clause of the standing test as worded in criteria v4 (the Go2 dips to 0.245 m and stands at 0.260 to 0.268 m; a criteria v5 is proposed in ISSUE-017 and waits for the owner). G3b and G5 were not started then.

Status of the slices, 2026-12-25: G3b is done and frozen (ISSUES_LOG NOTE-G2: unit suite 556 passed, simulator suite 83 passed, the released policy's two reference reports are in `runs/eval/go2_final/`). The owner's instruction of 2026-12-25 ("start the training if the GPU is idle, queue them and run them until our plan finished") is the go-ahead for G5. The queue (`.sim/queue/jobs_plan.txt`, one job at a time, each started once the GPU has been idle for five minutes) holds the G4 short run (6,800 envs, 1,060 iterations, so that the §7.3 rows at 100 and 1000 exist with their ±50 windows) behind the Go1 run with the history switch; `.sim/queue/go2_gate.py` appends the G5 run after the short run if that run ended with exit 0, its rows at 100 and 1000 did not fail, and 20,000 iterations fit in 13 hours at the measured speed (the runner's largest timeout is 14 hours). Otherwise G5 waits for a diagnosis. 2026-12-25 11:15: the G4 short run is done (exit 0; the §7.3 rows at 100 and 1000 pass; GPU peak 7.9 GB, 1.73 s per iteration; ISSUES_LOG NOTE-G4, written by the training chat). The gate queued the G5 run (9.6 h estimated at that speed) behind two rehearsal evaluations of the short run's policy against the released policy's reports and the second Go1 seed. Both rehearsals ran the `--reference_report` comparison in the simulator (flat, and with training randomization) by 11:34: role `diagnostic` for the one expected reason (checkpoint 1,059, not 19,999), and all 31 reference values and thresholds equal the released policy's reports (NOTE-G4). The runner's largest timeout is 14 h, so G5 would be stopped if another training shared the GPU for more than about two thirds of the run; it writes a checkpoint every 400 iterations. The G5 run (`runs/go2/2026-12-26/train/020316.514549`) ran from 2026-12-25 21:03 to 2026-12-26 06:19: exit 0, 9 h 16 min, 7.9 GB, 1.67 s per iteration; its first 1,050 iterations equal the short run's. The curve check of ACCEPTANCE §7.3 is `pass` in all 16 rows (`runs/eval/curves_go2_20261226-062254.json`, NOTE-G5). **Go2 verdict under criteria v4 (main chat, 2026-12-26 07:15; reports in `runs/eval/go2_final/`, record in NOTE-G5).** §7.2 pass (23 of 23, 2026-12-23). §7.3 pass (16 of 16). §7.4(a) pass (23 of 23, `ours_fixed.json`). §7.4(b): the DR report passes (4 of 4, role `acceptance`; survival 0.987 to 0.997 against the released policy's 0.959 to 0.993), the flat report fails (25 of 27, role `acceptance`): the body-height response is 0.0269 m and 0.0293 m against 0.0393 m and 0.0441 m of the released policy, 68.3% and 66.3% where 70% is required. §7.4 requires both parts, so **§7.4 is `fail` and the Go2 acceptance is not met as measured**. The threshold is not changed and the evaluation is not repeated to get another number (Scoring rules). What the result supports: the Go2 trains in this simulator to a policy that matches or exceeds the released one in every tracking, gait and survival row and in three of four control responses; it moves its body 0.056 m over 0.2 m of height command where the released policy moves 0.083 m. Limits: one training seed and one evaluation seed; the Go1 trainings showed this response between 0.021 and 0.043 m from run to run; §7.1's standing-height clause still waits for criteria v5 (ISSUE-017). What to do about the body-height rows is the owner's decision (SESSIONS §4). Diagnostics behind the verdict (NOTE-G6 and NOTE-G7; none is a scoring, all reports are `diagnostic` or `reference`): the two failing rows repeat over evaluation seeds 1 to 3 within 0.05 mm for our policy and 0.02 mm for the released one, against shortfalls of 0.65 mm and 1.65 mm, so the evaluation's spread does not account for them; our run's checkpoints had a larger response at 8,000, 12,000 and 16,000 (span 0.061, 0.063, 0.071 m) than at 19,600 and 19,999 (0.056 m; the released policy 0.083 m), so the end state is settled and lower than earlier states of the same run; on one stream of commands in our simulator our policy pays less of the collision and joint-limit terms than the released one (0.70 and 0.90 times) and 8% more of the height term; the height term, its target and the sampled command equal the release's, and no cause in the port's code was found. One training seed per side: whether another seed of ours would end above 70% is not known.

Second training seed (owner's decision of 2026-12-26 21:50, "Queue seed 2"; written before any result of it exists). One more Go2 training: the line of the first run with `--seed 2` and `--run_root runs/go2_seed2`, 6,800 envs, 20,000 iterations, the release's parameters, the same code (the 136-file snapshot of `.sim/scratch/preflight_g3b_20261225/` verifies) and the same frozen evaluator. Why: one training seed per side cannot tell a matter of the seed from a systematic difference in the body-height response. Rules fixed in advance: (1) the run is scored once by criteria v4 as the first was, §7.3, §7.4(a) and §7.4(b) against the same reference reports, reports in `runs/eval/go2_final_seed2/`; (2) the verdict above stays on record whatever the second run shows, and the second result is reported beside it; (3) criteria v4 do not say how two training seeds combine, so no combined Go2 verdict is formed here without the owner; (4) a run that does not learn (as Go1's seed 2, NOTE-S5h) is a result and is reported as such; the health alarm does not stop the run; (5) no third seed and no repeated evaluation without the owner's word. The run and its scoring are runs-eval's; the verdict text is the main chat's. Started 2026-12-26 21:59:43 as `train_go2_seed2`, run folder `runs/go2_seed2/go2/2026-12-27/train/025949.508952` (stored seed 2; `wtw_cfg.yaml` and `parameters.yaml` equal the first run's).

Result of the second seed (main chat, 2026-12-27 09:10; pass counts read from the reports and the log figures recomputed by the main chat; record in NOTE-G8). The training ran from 2026-12-26 21:59:43 to 2026-12-27 07:28:25 (9 h 29 min, exit 0) on the first run's code (the 136-file snapshot and the four evaluator hashes verify), and each scoring job ran once. Under criteria v4, last checkpoint 19,999: §7.3 `pass` (16 of 16, `runs/eval/curves_go2_20261227-072950.json`); §7.4(a) pass (23 of 23); §7.4(b) flat pass (27 of 27, role `acceptance`), with body-height responses of 0.0357 m and 0.0368 m against the required 0.0275 m and 0.0309 m, that is 90.9% and 83.3% of the released policy's (first run: 68.3% and 66.3%); §7.4(b) DR pass (4 of 4: 0.994, 0.993, 0.978, 0.992). §7.4 is therefore `pass` for this run. Reports: `runs/eval/go2_final_seed2/`, hashes in `.sim/queue/go2_final_seed2_reports.sha256`; the six reports of the first run are untouched (their hashes hold). The two runs side by side: seed 1 fails §7.4 in two rows of 27, seed 2 passes every row. By rule (2) the first verdict stays on record; by rule (3) no combined Go2 verdict is formed here. What the pair supports: the body-height response differs by 8.9 mm and 7.5 mm between the two training seeds, against 0.05 mm between scene seeds, so the first run's shortfall (0.65 mm and 1.65 mm) lies inside the spread over training seeds and is not shown to be a property of the port. A limit the rule does not score: seed 2's training did not end in a settled state. Its learning rate starts down between rows 6,800 and 7,600 (seed 1: near 15,000), first reaches the floor of 1.0e-5 in row 11,220 and is at the floor in 417 logged rows, 410 of them from row 15,000 on (seed 1: none). The share of clipped action means is above 3% in rows 16,000 to 16,380, briefly near 18,500 and 18,850, and from 19,850 to the last row, where it is 15.2% and rising with a mean KL of 4.7 (seed 1: at most 0.15% in a ten-row mean after 2,200, KL 0.015); in those rows the joint-limit and collision terms reach 30 and 20 times their medians. The scored checkpoint was written about 150 iterations into the last episode; the evaluator uses the action means, and the policy passes all the same. The release's own log has no such row after iteration 5,000 (joint-limit and collision terms at most 2.2 times their medians), and neither has seed 1 (at most 3.6 times); one logged run per side does not say how often either simulator does this. No other checkpoint of seed 2 is scored: that would be choosing a checkpoint after the result. Open for the owner (SESSIONS §4): how the Go2 result is worded from two runs. The cause of the late episodes is being looked for on the owner's word of 2026-12-27 (review-audit, existing logs and checkpoints only, no new training; RISK-15). State of 2026-12-27 21:30 (NOTE-G9, from logs, checkpoints and CPU probes; not yet measured in the simulator): no fault found in the port; the weights hardly move during an episode, which is read as environments held in a self-sustaining answer to clipped actions in the kept history; the ingredients are WTW's design reproduced line for line. Measured on 2026-12-27 by 17 frozen rollouts of existing checkpoints (NOTE-G8b, read in NOTE-G9 against outcomes fixed before): the two checkpoints written inside an episode, 16,000 and 19,999, hold environments by themselves with no update running (share of environments with an action at the clip in more than half of their steps from step 61 after a fall: 0.204 and 0.282, against at most 0.053 at the neighbouring checkpoints and at most 0.004 for seed 1); the hold stays with the history cleared at a reset (0.313 and 0.390) and needs no fall, so WTW's kept history is not its entry. Open: what carries it over a reset (the terminal action, the old gravity or the actuator history, all three WTW's own behaviour) and what sets off an entry while walking. A CPU probe without physics (2026-12-28, NOTE-G9) points to the terminal action: one reset frame carrying a held environment's last action brings the hold back in the policy's own loop at 16,000 and 19,999, and the old gravity alone does not; the simulator test of it ran on 2026-12-28 on the owner's word (four frozen rollouts of checkpoint 16,000 through a scratch wrapper that acts only at a reset; meanings fixed before; RISK-15 has the numbers). Measured: the unchanged rollout equals the existing report in every value; with the terminal action zeroed at a reset the share of held environments in the first five steps after a reset is 0.000 against 0.035 (after a timeout) and 0.281 (after a fall), and over all steps 0.003 against 0.050; with the actuator history zeroed instead it is 0.039 and 0.265. These numbers are not a reading: one of the preconditions fixed before the runs fails for the actuator-history arm (in robots that were never reset it differs from the unchanged arm in six of 1.4 million action elements, steps 31 to 60, with equal reset logs), and the fixed rule then reads nothing of the patched arms (NOTE-G9; `review-audit` infers a coupling through the shared GPU physics scene, which is not shown). So the last action of the old episode, which WTW's reset rule leaves in the first observation of the new one, is the candidate the numbers point to, as the CPU probe did, and it is not established by this test. An earlier version of this paragraph (commit debdabf) stated it as established; that was the main chat's error. No code is changed; what is done next is the owner's decision (`docs/DECISION_SHEET.md`, D1).

**Risks.**

- *Go1's actuator network on a Go2.* Replicating the online version means copying this choice, and the code marks it (`# GO2-REF:`). PD control stays available through `control.control_type = "P"`, as for Mini Cheetah, but is not part of acceptance.
- *Collision geometry.* Boxes, three cylinders per calf after the merge, and head bodies. IsaacGym replaces cylinders with capsules; our URDF tool has done that for single cylinders only (ISSUE-008). Checked by the sim tests in G2.
- *6,800 envs.* 4,000 envs take 6.1 GB on this GPU; 6,800 take 7.9 GB at 1.73 s per iteration (measured on the short run of 2026-12-25, NOTE-G4).
- *Parity may fail at first.* Go1's released policy fell in our simulator until the joint order was fixed (ISSUE-012). G4 budgets for a diagnosis round. The released Go2 policy has only ever run in IsaacGym and on the robot.

**GPU budget.** Sim tests and parity: minutes. 1,000 iterations at 6,800 envs: about 30 min. The 20,000-iteration run: 9.6 h alone at the 1.73 s per iteration measured on the short run (the estimate before it was roughly 10 h, from 1.08 s per iteration at 4,000 envs; the reference took 30 h on its own machine). Final evaluation of two policies: about 1 h. The order between projects (§11) applies. The runner has to be started again first: it stopped on 2026-12-22 05:21, and the machine restarted on 2026-12-23 09:03.

**Open from the first three robots, not blocking Go2:** the Go1 §3 verdict `marginal`, S7 (docs and release), and the working tree is uncommitted since `9db4346`.
