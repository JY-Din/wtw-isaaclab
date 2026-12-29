# How Walk-These-Ways (WTW) training works

This is a reference for the IsaacGym version of WTW. The IsaacLab port in this repository has to match it.
Every number below was read from the WTW source, not from memory, unless it is marked *(paper)*.

| Source | Version |
|---|---|
| Code | `Improbable-AI/walk-these-ways` @ `0e7236b` (2024-06-16) |
| Effective training config | `scripts/train.py`, which overrides `go1_gym/envs/go1/go1_config.py`, which overrides `go1_gym/envs/base/legged_robot_config.py` |
| Environment | `go1_gym/envs/base/legged_robot.py`, `go1_gym/envs/rewards/corl_rewards.py`, `go1_gym/envs/base/curriculum.py`, `go1_gym/envs/wrappers/history_wrapper.py` |
| Learner | `go1_gym_learn/ppo_cse/{actor_critic,ppo,rollout_storage,__init__}.py` |
| Reference run | `runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/` (`metrics.pkl`, checkpoints) |
| Paper | Margolis & Agrawal, *Walk These Ways*, CoRL 2022, arXiv:2212.03238 |
| Mini Cheetah config | Not in WTW. The original is in `Improbable-AI/rapid-locomotion-rl` @ `f5143ef`, `mini_gym/envs/mini_cheetah/mini_cheetah_config.py` |

> **The code is the source of truth.** Where the paper and the code disagree (Section 15), we replicate the code. The paper's results are used only as evaluation targets.

---

## 1. Big picture

```
            ┌───────────────────────────── one policy step (dt = 0.02 s, 50 Hz) ─────────────────────────────┐
 obs_history│ (30 × 70 = 2100) ──► adaptation module (MLP 256-128) ──► latent ẑ (2: friction, restitution)   │
            │        └──────────────────────────────┬───────────────────────────┘                             │
            │                               concat [obs_history, ẑ] (2102) ──► actor MLP 512-256-128 ──► μ (12)
            │                                                                   a ~ N(μ, σ), σ = learned vector
            │  a ─clip ±10─► ×0.25 (hips ×0.5) ─► 6-sim-step lag FIFO ─► q* = q_default + a_lagged             │
            │                     4 × sim step (0.005 s): τ = ActuatorNet(q − q* + offset, q̇ history) × strength, clip ±τmax
            │  critic: concat [obs_history, privileged_obs (2)] ──► MLP 512-256-128 ──► V                      │
            └──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

* The **actor sees only proprioception plus commands**, through a 30-step history, plus the adaptation module's *estimate* of 2 privileged quantities.
* The **critic is asymmetric**. It sees the same history plus the *true* privileged quantities.
* The **adaptation module** is trained by supervised regression onto the true privileged values. This is "concurrent state estimation" (Ji et al. 2022), which is why the learner folder is named `ppo_cse`. The module is trained *at the same time* as PPO, not in a second RMA phase. The PPO loss also back-propagates into it through the actor (Section 13).
* A **15-dimensional command** encodes velocity, gait timing, posture, and foot placement. A **gait clock** turns the timing commands into 4 sinusoidal clock inputs and 4 smooth "desired contact" signals, which the rewards use.
* A **grid-adaptive curriculum**, with one grid per gait category, widens the (v_x, ω_z) command range when the policy tracks it well.

---

## 2. Timing

| Quantity | Value | Where |
|---|---|---|
| Physics dt | 0.005 s | `Cfg.sim.dt` |
| Decimation | 4 | `go1_config` |
| Policy dt (`self.dt`) | 0.019999999552965164 s, i.e. 0.02 s (50 Hz) rounded through float32: IsaacGym's `SimParams.dt` is a C `float`, so `sim_params.dt` reads back as 0.004999999888241291. The slightly short dt pushes every `ceil(seconds / dt)` count below up by one | `decimation * sim_params.dt` |
| Episode length | 20 s, so `max_episode_length = ceil(20/dt) = 1001` (not 1000, because of the float32 dt). Timeout fires when `episode_length_buf > 1001`, i.e. after 1002 steps | `Cfg.env.episode_length_s` |
| Command resample | every 10 s = 500 steps (`int(10/dt)` truncates, so still 500; `episode_length_buf % 500 == 0`) and on reset | `commands.resampling_time` |
| Motor strength and offset re-randomization | every 4 s → `ceil(4/dt)` = 201 steps (`episode_length_buf % 201 == 0`) and on reset | `domain_rand.rand_interval_s` |
| Gravity re-randomization | every 8 s → `ceil(8/dt)` = 401 *global* steps. Reset to zero offset at `counter ≡ ceil(401 × 0.99) = 397 (mod 401)`, so the offset is active 99% of the time | `gravity_rand_interval_s`, `gravity_impulse_duration` |
| Rollout length | 24 policy steps per env per PPO iteration | `RunnerArgs.num_steps_per_env` |
| Envs | 4000 (`go1_config`). The paper says 4096 | |
| Samples per iteration | 4000 × 24 = 96,000 | |

`init_at_random_ep_len=True` is meant to stagger episodes, but in WTW it has no effect on the simulation. `learn()` runs `self.env.episode_length_buf = torch.randint_like(...)` (`go1_gym_learn/ppo_cse/__init__.py:114–116`) on the `HistoryWrapper`, a `gym.Wrapper` with no `__setattr__` (gym 0.23.1). That stores a new attribute on the wrapper; the robot env keeps its own counters. So every episode starts in sync, and the first timeouts, command resamples and motor re-randomizations all fall on the same step (audit finding B-01, verified 2026-12-14).

---

## 3. Robots, joint order, foot order

### 3.1 Canonical ordering (critical for the port)

IsaacGym orders DOFs and bodies **depth-first with sibling links sorted by name**, not in the order the URDF lists them. `go1.urdf` lists the legs FR, FL, RR, RL, but IsaacGym (and therefore every WTW policy) uses:

| idx | joint | idx | joint | idx | joint | idx | joint |
|---|---|---|---|---|---|---|---|
| 0 | FL_hip | 3 | FR_hip | 6 | RL_hip | 9 | RR_hip |
| 1 | FL_thigh | 4 | FR_thigh | 7 | RL_thigh | 10 | RR_thigh |
| 2 | FL_calf | 5 | FR_calf | 8 | RL_calf | 11 | RR_calf |

* **Feet** (bodies whose name contains `foot`), in body order: `[FL_foot, FR_foot, RL_foot, RR_foot]`.
* Evidence (ISSUE-012): WTW's deploy code lists the policy joints as `FL, FR, RL, RR` (`go1_gym_deploy/envs/lcm_agent.py:64`) and remaps the robot's hardware order `FR, FL, RR, RL` with `joint_idxs = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]` (`utils/cheetah_state_estimator.py:55`). The raibert reward's nominal foot offsets `y = [+w/2, −w/2, +w/2, −w/2]` put foot 0 on the left; the comment above them in `corl_rewards.py:168` ("[FR, FL, RR, RL]") is wrong. The released policy walks in our env only in this order (all ACCEPTANCE §2 checks pass), and falls within ~1.5 s in the hardware order.
* `mini_cheetah_simple.urdf` already lists `FL, FR, RL, RR`, so file order and sorted order agree for Mini Cheetah.
* `hip_scale_reduction` is applied to action indices `[0, 3, 6, 9]` (hips in either order).
* The gait-clock foot assignment (Section 5.2) uses foot indices 0..3 in this order.

> **IsaacLab orders joints breadth-first by default** (all hips, then all thighs, then all calves). The port must resolve joints and feet by explicit name lists with `preserve_order=True` and keep the table above. A unit test enforces this.

### 3.2 Go1 (from `go1_config.py`, with `train.py` overrides)

| Item | Value |
|---|---|
| URDF | `resources/robots/go1/urdf/go1.urdf` (total link mass 11.31 kg) |
| Fixed-joint handling | IsaacGym `collapse_fixed_joints=True`. Foot joints have `dont_collapse="true"`, so the feet remain separate bodies. `trunk`, `imu_link`, and `*_thigh_shoulder` merge into their parents |
| Init base pos | z = 0.34 m, identity orientation |
| Default joint angles | hips: FL/RL +0.1, FR/RR −0.1; thighs: front 0.8, rear 1.0; calves −1.5 [rad] |
| Joint limits (URDF) | hip ±0.803, thigh [−1.047, 4.189], calf [−2.697, −0.916] rad; effort 33.5 N·m; velocity 50/28/28 rad/s |
| Soft limits | `soft_dof_pos_limit = 0.9` (90% of the range, centered), used by the `dof_pos_limits` reward |
| Actuation | `control_type = "actuator_net"` (`resources/actuator_nets/unitree_go1.pt`) |
| Contacts | penalize `thigh`, `calf`; terminate on `base` |
| Self-collisions | **enabled** (`self_collisions = 0` means enabled in IsaacGym) |
| `base_height_target` | 0.30 m (`train.py`), used by the `jump` reward |

### 3.3 Mini Cheetah (assets in WTW; config only in the predecessor repo)

WTW ships `resources/robots/mini_cheetah/urdf/{mini_cheetah.urdf, mini_cheetah_simple.urdf}`, but `mini_cheetah_config.py` was removed. The original (`rapid-locomotion-rl`) gives:

| Item | Value (rapid-locomotion-rl) |
|---|---|
| URDF | `mini_cheetah.urdf` (no foot links; feet are part of the calves; `foot_name="calf"`) |
| Init base pos | z = 0.32 m |
| Default joint angles | hips: FL/RL +0.1, FR/RR −0.1; thighs −0.8; calves +1.62 [rad] (opposite sign convention to Go1) |
| Actuation | PD: Kp = 20, Kd = 0.5, `action_scale = 0.25`, `hip_scale_reduction = 0.5`, decimation 4 |
| Joint limits | hip ±1.6, thigh ±2.6, knee ±2.6 rad; effort 18 / 18 / 26 N·m |
| Contacts | terminate on `base`, `thigh` |

`mini_cheetah.urdf` joint order is `FR, FL, RR, RL` (the same as Go1). `mini_cheetah_simple.urdf` declares `FL, FR, RL, RR` but **has foot links** (calf → foot fixed joint at z = −0.19 m, sphere r = 0.0175 m, mass 0). This matters because WTW's gait rewards need real foot positions and velocities. The port's Mini Cheetah choices are listed in `MIGRATION_PLAN.md` §6.

---

## 4. Action space

| Step | Detail |
|---|---|
| Policy output | 12-d Gaussian sample (training) or mean (deployment) |
| Clip | `±clip_actions = ±10` (`train.py`) |
| Scale | `a_scaled = a × 0.25`, then `a_scaled[:, [0,3,6,9]] ×= 0.5` (hips) |
| **Latency** | `lag_buffer` is a list of `lag_timesteps + 1 = 7` tensors. **Every sim substep** it shifts by one and appends `a_scaled`, so the applied target lags by **6 sim steps = 30 ms** (paper: ~20 ms measured). `randomize_lag_timesteps=True` only *enables* the fixed lag; nothing is randomized. On `reset_idx` the buffer is zeroed for the reset envs |
| Target | `q* = q_default + lag_buffer[0]` (`joint_pos_target`, used by the smoothness rewards) |
| Go1 torque | `actuator_net(x)` with `x = [e_t, e_{t-1}, e_{t-2}, q̇_t, q̇_{t-1}, q̇_{t-2}]` per joint (6 inputs → 1 torque), where `e = q − q* + motor_offset`. The history is updated every sim substep and is **not** reset on episode reset |
| Mini Cheetah torque | `τ = Kp·Kp_factor·(q* − q + motor_offset) − Kd·Kd_factor·q̇` |
| Post-processing | `τ ×= motor_strength`, then `clip(τ, −τ_max, τ_max)` with `τ_max` = URDF effort |
| Drive mode | effort (IsaacGym `DOF_MODE_EFFORT`); joint armature 0; no joint friction |

---

## 5. Command space and gait clock

### 5.1 The 15 commands (`num_commands = 15`)

| idx | name | train.py sampling range | curriculum limit | bins | obs scale |
|---|---|---|---|---|---|
| 0 | v_x [m/s] | [−1, 1] initially | [−5, 5] | **21** | 2.0 |
| 1 | v_y [m/s] | [−0.6, 0.6] | [−0.6, 0.6] | 1 | 2.0 |
| 2 | ω_z [rad/s] | [−1, 1] initially | [−5, 5] | **21** | 0.25 |
| 3 | body height offset [m] | [−0.25, 0.15] | same | 1 | 2.0 |
| 4 | gait frequency [Hz] | [2.0, 4.0] | same | 1 | 1.0 |
| 5 | gait phase θ₁ | [0, 1] | same | 1 | 1.0 |
| 6 | gait offset θ₂ | [0, 1] | same | 1 | 1.0 |
| 7 | gait bound θ₃ | [0, 1] | same | 1 | 1.0 |
| 8 | gait duration (stance fraction) | [0.5, 0.5] | same | 1 | 1.0 |
| 9 | footswing height [m] | [0.03, 0.35] | same | 1 | 0.15 |
| 10 | body pitch [rad] | [−0.4, 0.4] | same | 1 | 0.3 |
| 11 | body roll [rad] | [0, 0] | same | 1 | 0.3 |
| 12 | stance width [m] | [0.10, 0.45] | same | 1 | 1.0 |
| 13 | stance length [m] | [0.35, 0.45] | same | 1 | 1.0 |
| 14 | aux reward coef (unused) | [0, 0.01] | same | 1 | 1.0 |

After sampling, three post-processing steps run (in `_resample_commands`):

1. **Gait-wise transform** (`gaitwise_curricula=True`), per category:
   * `pronk`: θᵢ ← (θᵢ/2 − 0.25) mod 1, for θ₁, θ₂, θ₃
   * `trot`: θ₁ ← θ₁/2 + 0.25; θ₂ = θ₃ = 0
   * `pace`: θ₂ ← θ₂/2 + 0.25; θ₁ = θ₃ = 0
   * `bound`: θ₃ ← θ₃/2 + 0.25; θ₁ = θ₂ = 0
2. **Binary phases** (`binary_phases=True`): θᵢ ← round(2θᵢ)/2 mod 1. The four categories then become exactly `(0,0,0)`, `(0.5,0,0)`, `(0,0.5,0)`, `(0,0,0.5)`.
3. **Small-velocity dead zone**: if ‖(v_x, v_y)‖ ≤ 0.2, both are set to 0.

### 5.2 Gait clock (`_step_contact_targets`, every policy step)

```
g        ← (g + dt · f) mod 1                                # global phase, f = cmd[4]
foot_idx = [g+θ₁+θ₂+θ₃, g+θ₂, g+θ₃, g+θ₁]   for feet [FL, FR, RL, RR]   (pacing_offset=False)
self.foot_indices = foot_idx mod 1                           # saved BEFORE the duration warp; rewards use this
duration warp (d = cmd[8] = 0.5):  stance part [0,d) → [0,0.5), swing part (d,1) → (0.5,1)
                                   (identity when d = 0.5; modifies foot_idx in place)
clock_inputs[i]  = sin(2π · foot_idx[i])                     # 4 observations
desired_contact[i] = Φ(r)(1−Φ(r−0.5)) + Φ(r−1)(1−Φ(r−1.5)),  r = foot_idx[i] mod 1,  Φ = Normal(0, κ=0.07).cdf
```

`desired_contact ≈ 1` during stance (first half of the cycle) and ≈ 0 during swing, with smooth edges.

**Naming quirk (keep it; document it).** With feet `[FL, FR, RL, RR]` (the mirrored order gives the same gait types):

| θ | commanded with | Feet in phase | Physical gait | WTW category label |
|---|---|---|---|---|
| (0, 0, 0) | — | all four | pronk | `pronk` ✔ |
| (0.5, 0, 0) | θ₁ | FL+RR / FR+RL | trot | `trot` ✔ |
| (0, 0.5, 0) | θ₂ | FL+FR / RL+RR | **bound** | `pace` ✘ |
| (0, 0, 0.5) | θ₃ | FL+RL / FR+RR | **pace** | `bound` ✘ |

`scripts/play.py` labels them correctly: bounding = `[0, 0.5, 0]`, pacing = `[0, 0, 0.5]`. The curriculum *category* names in training logs (`command_area_pace`, `command_area_bound`) are swapped relative to the physical gaits. The port keeps WTW's labels so logs stay comparable, and documents the physical meaning.

---

## 6. Observation space (actor input per step: 70-d)

Built in `compute_observations` with `observe_command=True`, `observe_two_prev_actions=True`, `observe_clock_inputs=True`, and everything else off (`observe_vel=False`, so **no base velocity**).

| slice | content | scale | noise (uniform ±, `noise_level=1`) |
|---|---|---|---|
| 0:3 | projected gravity = `quat_rotate_inverse(base_quat, gravity_vec)`. `gravity_vec` is the **perturbed, normalized** gravity direction (Section 11) | 1 | 0.05 |
| 3:18 | commands × `commands_scale` (Section 5.1) | per dim | 0 |
| 18:30 | q − q_default | 1.0 | 0.01 |
| 30:42 | q̇ | 0.05 | 1.5 × 0.05 = 0.075 |
| 42:54 | `actions`: the current (just applied) action, clipped to ±`clip_actions` = ±10 and not yet scaled | 1 | 0 |
| 54:66 | `last_actions` | 1 | 0 |
| 66:70 | `clock_inputs` | 1 | 0 |

Then `obs = clip(obs, ±100)`. Base linear velocity is **not** observed. The paper says velocity is estimated, but in this config the estimator only predicts friction and restitution (Section 7).

**Action-buffer quirk.** In `post_physics_step` the order is: compute reward → `reset_idx` (sets `last_actions[reset]=0`) → compute obs → `last_last_actions ← last_actions` → `last_actions ← actions`. So the first obs after a reset has `last_actions = 0`, but on the step after that `last_actions` holds the *pre-reset* action. Keep this for parity with the pretrained policy.

---

## 7. Privileged observations (critic input and adaptation target: 2-d)

| idx | quantity | normalization (`get_scale_shift`: scale = 2/(hi−lo), shift = (hi+lo)/2) |
|---|---|---|
| 0 | robot friction coefficient (per env) | range [0, 1], so `(μ − 0.5) × 2`. μ ∈ [0.1, 3.0] maps to [−0.8, 5.0] |
| 1 | robot restitution (per env) | range [0, 1], so `(e − 0.5) × 2` |

Clipped to ±100. All other `priv_observe_*` flags are False in `train.py` (`num_privileged_obs = 2`).

---

## 8. History buffer (`HistoryWrapper`)

* `obs_history ∈ R^{N × 2100}` = the last 30 observations of 70 dims each, **oldest first, newest last**: `obs_history ← cat(obs_history[:, 70:], obs)`.
* It is zeroed on `env.reset()` (all envs) and is **not** zeroed per episode. `HistoryWrapper.reset_idx` is never called, as the WTW source itself notes. The port keeps this behaviour and has no switch for it.
* `step()` returns `{"obs", "privileged_obs", "obs_history"}`. The actor and adaptation module use only `obs_history`. The critic uses `obs_history ⊕ privileged_obs`.

---

## 9. Rewards

### 9.1 Active terms (`train.py` effective; every scale is multiplied by `dt ≈ 0.02` in `_prepare_reward_function`; the table rounds dt to 0.02)

| term | formula (per env) | scale | ×dt |
|---|---|---|---|
| tracking_lin_vel | exp(−‖v_cmd,xy − v_xy‖² / 0.25) (body-frame velocity) | 1.0 | 0.02 |
| tracking_ang_vel | exp(−(ω_cmd − ω_z)² / 0.25) | 0.5 | 0.01 |
| lin_vel_z | v_z² | −0.02 | −4e-4 |
| ang_vel_xy | ‖ω_xy‖² | −0.001 | −2e-5 |
| torques | ‖τ‖² | −1e-4 | −2e-6 |
| dof_vel | ‖q̇‖² | −1e-4 | −2e-6 |
| dof_acc | ‖(q̇_{t−1} − q̇_t)/dt‖² | −2.5e-7 | −5e-9 |
| action_rate | ‖a_{t−1} − a_t‖² | −0.01 | −2e-4 |
| collision | Σ 1[‖F_contact‖ > 0.1] over thigh+calf bodies | −5.0 | −0.1 |
| dof_pos_limits | Σ out-of-soft-limit distance | −10.0 | −0.2 |
| jump | −(z_base − (cmd[3] + 0.30))² | +10.0 | +0.2 (the value is ≤ 0, so it lands in the negative bucket) |
| tracking_contacts_shaped_force | −¼ Σᵢ (1 − C*ᵢ)(1 − exp(−‖Fᵢ‖² / 100)) | +4.0 | +0.08 (value ≤ 0) |
| tracking_contacts_shaped_vel | −¼ Σᵢ C*ᵢ (1 − exp(−‖v_footᵢ‖² / 10)) | +4.0 | +0.08 (value ≤ 0) |
| feet_slip | Σᵢ c_filtᵢ · ‖v_footᵢ,xy‖², with `c_filt = contact ∨ last_contact`. **This term updates `env.last_contacts` as a side effect** | −0.04 | −8e-4 |
| feet_clearance_cmd_linear | Σᵢ (h*ᵢ − z_footᵢ)² (1 − C*ᵢ), with h* = cmd[9]·phaseᵢ + 0.02 and phaseᵢ = 1 − \|1 − 2·clip(2·foot_idxᵢ − 1, 0, 1)\| | −30.0 | −0.6 |
| orientation_control | ‖g_xy − g*_xy‖², with g* = gravity seen from the commanded pitch/roll attitude (`quat_from_angle_axis`, `quat_mul`) | −5.0 | −0.1 |
| raibert_heuristic | ‖p_foot,body-yaw-frame − p*_foot‖², Raibert foot targets from stance width/length commands and velocity × phase/frequency | −10.0 | −0.2 |
| action_smoothness_1 | ‖q*_t − q*_{t−1}‖², masked on the first step (`last_actions != 0`) | −0.1 | −2e-3 |
| action_smoothness_2 | ‖q*_t − 2q*_{t−1} + q*_{t−2}‖², masked on the first two steps | −0.1 | −2e-3 |

Zero-scale terms are removed (orientation, base_height, feet_air_time, dof_pos, feet_impact_vel, termination, …). C* = `desired_contact_states`. F = net contact force on each foot. Foot heights are absolute world z (flat ground).

### 9.2 Combination: "ji22 style" (`only_positive_rewards_ji22_style=True`, `sigma_rew_neg=0.02`)

```
for each term:  rew = f() * scale_dt
                if sum(rew over ALL envs) >= 0: pos += rew     # batch-level sign test (quirk)
                else:                           neg += rew
r = pos * exp(neg / 0.02)
```

In practice `pos` = the two tracking terms and `neg` = everything else, so the total reward is always ≥ 0 and grows only through task tracking. The penalties scale it down multiplicatively. The paper writes this as `r_task · exp(c_aux · r_aux)`.

### 9.3 Command sums (curriculum input)

Each term also accumulates into `command_sums`. For the two contact terms the accumulator adds `scale_dt + rew`, which maps the value into `[0, scale_dt]` as "fraction of max". The sums are reset whenever that env's commands are resampled.

---

## 10. Terminations, timeouts, bootstrapping

* **Terminate** if ‖F_contact(base)‖ > 1 N (the current step only, not a history max), or if base z − measured_height < 0.05 m (`measure_heights=False`, so measured height = 0).
* **Timeout** if `episode_length_buf > 1001` (`max_episode_length`, see Section 2). `send_timeouts=True` exposes `time_outs`, and PPO adds `γ·V(s)·time_out` to the reward of timed-out transitions (bootstrapping).
* **Stale timeout mask.** `reset_idx` returns early when no env resets (`legged_robot.py:158–161`), and only a non-empty reset republishes `extras["time_outs"]` (`:233–234`). `extras` itself is created once (`:1161`). On a step where no env resets, PPO therefore adds γ·V again for the envs flagged at the most recent reset step, although they are now in new episodes (audit finding A-01 = B-02, verified 2026-12-14).
* `use_terminal_roll_pitch` is set in `train.py` but **not implemented** in `check_termination` (dead config).

On reset (`reset_idx`): commands are resampled (with a curriculum update), motor strength and offset are re-randomized, the lag buffer is zeroed, `last_actions` and `last_last_actions` are zeroed, `feet_air_time = 0`, `gait_indices = 0`. Joints are set to `q_default × U(0.5, 1.5)` (per joint) with zero velocity. The root goes to the env origin + U(±0.2 m) in x and y, yaw U(±π), and **all 6 root velocities U(−0.5, 0.5)**.

Env origins: the trimesh terrain is 30 × 30 tiles of 5 m (150 m square, flat because the noise magnitude is 0). `center_robots=True` with span 4 picks a random tile among the central 8 × 8 tiles (rows and columns 11..18). Robots in different envs never collide.

---

## 11. Domain randomization (`train.py` effective)

| parameter | range | when | in privileged obs |
|---|---|---|---|
| robot friction (all shapes, one value per env) | U[0.1, 3.0] | startup only (`randomize_rigids_after_start=False`) | ✔ |
| robot restitution | U[0.0, 0.4] | startup only | ✔ |
| added base mass | U[−1, 3] kg (`recomputeInertia=True`) | startup only | ✘ |
| motor strength (one value per env, all joints) | U[0.9, 1.1] | reset + every 201 steps | ✘ |
| motor offset (per joint) | U[−0.02, 0.02] rad | reset + every 201 steps | ✘ |
| gravity offset (**global, all envs**) | U[−1, 1] m/s² per axis, added to (0, 0, −9.8) | every 401 global steps, cleared for the last 4 steps of each interval | ✘ |
| action latency | fixed 6 sim steps | always | ✘ |
| ground | static = dynamic friction 1.0, restitution 0 | fixed | — |
| observation noise | Section 6 | every step | — |
| off | COM displacement, Kp/Kd factors, pushes, terrain height | — | — |

PhysX combines friction and restitution with the **average** rule by default, so the effective foot-ground friction is (μ_robot + 1)/2 ∈ [0.55, 2.0]. The port must use `average` on both materials.

The *observed* gravity direction is the perturbed one: `gravity_vec = normalize(g_offset + (0,0,−9.8))`. Quirk: `_init_buffers` overwrites `gravity_vec` with (0, 0, −1) after the startup randomization, so for the first 401 steps the sim gravity is perturbed but the observed direction is not.

PhysX settings: TGS solver, 4 position and 0 velocity iterations, contact_offset 0.01, rest_offset 0, bounce threshold 0.5 m/s, max depenetration 1.0 m/s, `max_gpu_contact_pairs = 2^23`. Asset: no linear or angular damping, max velocities 1000, armature 0, thickness 0.01, `replace_cylinder_with_capsule=True`.

---

## 12. Curriculum (grid-adaptive, gait-wise)

* **Structure.** One `RewardThresholdCurriculum` per category in `['pronk', 'trot', 'pace', 'bound']`. Each is a 15-D grid over the command dimensions (bins from Section 5.1), so 21 × 1 × 21 × 1 × … = **441 cells** per category. Each cell has a weight in [0, 1].
* **Initialization.** `set_to(low, high)` gives weight 1 to every cell whose centroid lies inside the initial sampling ranges. Bin width in v_x and ω_z is 10/21 ≈ 0.476. Centroids inside [−1, 1] are {−0.952, −0.476, 0, 0.476, 0.952}, so 5 × 5 = 25 cells and `command_area = 25/441 = 0.0567`. This exactly matches the reference log at iteration 0.
* **Sampling (on resample).** Each resampled env is assigned a category uniformly at random. A cell is drawn with probability ∝ weight, and the command is drawn uniformly inside that cell; 1-bin dimensions are uniform over their whole range. The gait transform, binary phases, and dead zone (Section 5.1) are applied afterwards.
* **Update (before resampling).** For the envs being resampled in category k:
  `task_reward[key] = command_sums[key] / ep_len` with `ep_len = min(1001, 500) = 500`, for key ∈ {tracking_lin_vel, tracking_ang_vel, tracking_contacts_shaped_force, tracking_contacts_shaped_vel}.
  Success means `task_reward[key] > threshold[key] × scale_dt[key]` for **all** keys, with thresholds lin 0.8, ang 0.7, force 0.9, vel 0.9.
  For each successful old cell, its weight += 0.2 (clipped to 1). Every cell within `local_range` = [0.55, 0.55, 0.55, 0.55, 0.35, 0.25, 0.25, 0.25, 0.25, 1, 1, 1, 1, 1, 1] in every dimension also gets += 0.2. In practice that is the 3 × 3 neighborhood in (v_x, ω_z).
  Resets triggered right after a 500-step resample see sums over only a few steps, so they fail and change nothing.
* **Logged metrics.** `command_area_<cat> = Σ weights / 441`, plus `min/max_command_*` over the current commands.
* **State.** The weights are numpy arrays on the CPU, seeded with `curriculum_seed=100`. They are saved to `curriculum/distribution.pkl` every 500 iterations and restored on resume.

The paper (Table 8) gives the same thresholds (0.8 / 0.7 / 0.95 / 0.95 there; `train.py` uses 0.9 / 0.9 for the contact terms) and describes the same grid method.

---

## 13. Algorithm: PPO with a concurrently trained adaptation module

### 13.1 Networks (`AC_Args`)

| network | input | hidden | output | activation |
|---|---|---|---|---|
| adaptation module | obs_history (2100) | 256, 128 | 2 (ẑ) | ELU |
| actor body | [obs_history, ẑ] (2102) | 512, 256, 128 | 12 (μ) | ELU |
| critic body | [obs_history, privileged_obs] (2102) | 512, 256, 128 | 1 (V) | ELU |
| std | — | — | 12 learned parameters, init 1.0, no clamp | — |

PyTorch default initialization (no orthogonal init). No observation normalization.

### 13.2 Rollout (24 steps, under `torch.inference_mode`)

```
a ~ N(actor(h ⊕ adapt(h)), σ);   V = critic(h ⊕ p);   store (h, p, a, log π(a), μ, σ, V)
step env → r, done, time_outs
r ← r + γ · V · time_out                                   # timeout bootstrapping
```

### 13.3 Returns

GAE with γ = 0.99 and λ = 0.95, bootstrapping from `critic(h_T ⊕ p_T)`. The advantage is normalized over the whole 96k batch.

### 13.4 Update (5 epochs × 4 minibatches of 24,000 = 20 gradient steps per iteration)

For each minibatch:
1. Recompute π and V on the stored `(h, p)`.
2. **Adaptive LR**: KL(old‖new) between diagonal Gaussians. If KL > 2 × 0.01, lr /= 1.5 (min 1e-5). If KL < 0.01/2, lr *= 1.5 (max 1e-2). This applies to the main optimizer only.
3. Loss = clipped surrogate (ε = 0.2) + 1.0 × clipped value loss (ε = 0.2) − 0.01 × entropy.
4. One Adam step over **all** parameters, with grad-norm clipping at 1.0. Because the actor consumes `adapt(h)`, **the PPO gradient also updates the adaptation module.**
5. **Adaptation step** (`num_adaptation_module_substeps = 1`): MSE(adapt(h), p) on the first 80% of the minibatch, logged as `adaptation_loss`; the last 20% gives the separately logged test loss (`mean_adaptation_module_test_loss`) and no gradient. A separate Adam optimizer (lr 1e-3, constant) steps the adaptation module only; the other parameters have no gradient.

### 13.5 Checkpoints and export

Every 400 iterations the full state dict is saved as `checkpoints/ac_weights_XXXXXX.pt` and `ac_weights_last.pt`, and the adaptation module and actor body are exported as **TorchScript** (`adaptation_module_latest.jit`, `body_latest.jit`). The deploy code (`go1_gym_deploy`) and `scripts/play.py` use exactly these two files: `action = body(cat(h, adapt(h)))`.

> If the port keeps the obs layout, joint order, history convention, and these two `.jit` files, **policies trained in IsaacLab run unchanged on WTW's real-robot deploy stack**, and WTW's pretrained policy can run in our IsaacLab env (the sim-to-sim parity test).

### 13.6 Hyperparameters

| | value |
|---|---|
| lr (init) | 1e-3, adaptive (desired KL 0.01) |
| epochs × minibatches | 5 × 4 |
| clip | 0.2 |
| entropy | 0.01 |
| value coef | 1.0 (clipped value loss) |
| γ, λ | 0.99, 0.95 |
| max grad norm | 1.0 |
| adaptation lr | 1e-3 |
| iterations | `learn(100000)` called; the reference run reached ~49,800 iterations (≈ 4.78B samples). Paper: 2.58B samples |

---

## 14. Reference learning curves (`pretrain-v0/metrics.pkl`)

Episode sums are per reset batch, already multiplied by dt. For example, the maximum of `rew_tracking_lin_vel` per 1002-step episode is about 20.0 (1002 × 1.0 × dt ≈ 20.04).

| iteration | samples | rew_total | rew_tracking_lin_vel | rew_tracking_ang_vel | rew_contacts_force | rew_contacts_vel | area_trot | area_pronk | area_pace | area_bound | max cmd v_x | max cmd ω_z | adaptation_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.1M | 0.00 | 0.00 | 0.02 | −0.10 | −0.05 | 0.057 | 0.057 | 0.057 | 0.057 | 1.19 | 1.19 | 2.13 |
| 100 | 9.7M | 0.12 | 3.16 | 1.95 | −11.6 | −2.65 | 0.057 | 0.057 | 0.057 | 0.057 | 1.19 | 1.19 | 0.93 |
| 500 | 48M | 0.35 | 4.62 | 2.23 | −6.36 | −4.16 | 0.057 | 0.057 | 0.057 | 0.057 | 1.19 | 1.19 | 0.92 |
| 1000 | 96M | 0.93 | 7.79 | 3.08 | −7.28 | −3.83 | 0.057 | 0.057 | 0.057 | 0.057 | 1.19 | 1.19 | 0.68 |
| 2000 | 192M | 3.04 | 12.71 | 4.61 | −6.82 | −3.14 | 0.057 | 0.057 | 0.057 | 0.057 | 1.19 | 1.19 | 0.74 |
| 3000 | 288M | 2.53 | 11.12 | 4.42 | −6.47 | −3.20 | 0.059 | 0.057 | 0.057 | 0.057 | 1.19 | 1.19 | 0.79 |
| 4000 | 384M | 4.65 | 13.85 | 5.25 | −5.63 | −2.69 | 0.068 | 0.059 | 0.057 | 0.057 | 1.65 | 1.66 | 0.78 |
| 24910 | 2.39B | 2.41 | 7.65 | 3.14 | −4.08 | −2.03 | 0.198 | 0.145 | 0.145 | 0.145 | 2.62 | 3.05 | 1.11 |
| 49810 | 4.78B | 0.20 | 1.14 | 0.51 | −1.79 | −0.86 | 0.210 | 0.152 | 0.155 | 0.154 | 2.61 | 3.08 | 1.15 |

Reading the table: tracking is learned within ~2k iterations. The curriculum starts expanding at ~3k iterations (trot first, as the paper's Fig. 4 also shows). By ~25k iterations the trot area is ~3.5× its initial size and commands reach v_x ≈ 2.6 m/s and ω_z ≈ 3 rad/s. Per-episode reward sums *fall* late in training because commands get harder. Use the command areas and command ranges, not the reward sums, to judge late-stage parity.

**How one logged row is built** (`go1_gym/envs/base/legged_robot.py:181-187`, `go1_gym_learn/ppo_cse/__init__.py:156-158, 226-228`; the port does the same in `wtw_env.py::_log_reset` and `learn/runner.py`). On every step the environment writes, for each reward term, the mean episode sum over the environments that reset on that step. The runner stores this value on every step, so on a step without a reset the previous value is stored again. Every `log_freq` = 10 iterations (240 steps) the logger writes the mean of the stored values. A row is therefore a mean over steps of a mean over reset groups, not a mean over episodes. A step on which three robots fell counts as much as a step on which hundreds of episodes timed out, so falls weigh far more than their share of episodes. `max_action` and `min_action` are the extremes over all environments and joints after clipping to ±10. Two logs can be compared row by row only while their mix of falls and timeouts is similar.

**Extra keys in the port's log** (`train/health/*`, since 2026-12-23, `wtw_isaaclab/learn/health.py`; WTW's log has none of them). They do not change training. Per iteration, averaged over the log window: learning rate and KL statistics, gradient norm, action standard deviation, shares of clipped actions and of saturated environments, the largest absolute action mean and estimator output, falls, timeouts, episode length, and each reward term as a mean per environment step (`step/rew_<term>`) and as a mean over finished episodes with equal weights (`episode/rew_<term>`). `scripts/check_curves.py` also prints when a log leaves the healthy phase (first iteration of permanent clipping, of the joint-limit term below −1, and of tracking below 11); these flags enter no acceptance check. `scripts/diagnose_checkpoints.py` rolls saved checkpoints out without learning and reports the same three reductions on identical transitions.

---

## 15. Paper vs. code (we follow the code)

| topic | paper | code (`train.py`) |
|---|---|---|
| command dims | 3 task + 8 behavior = 11 | 15 (adds duration, roll, stance length, aux) |
| behavior ranges | f ∈ [1.5, 4], h_z ∈ [0.10, 0.45] m (absolute), swing height ∈ [0.03, 0.25], stance width ∈ [0.05, 0.45] | f ∈ [2, 4], h offset ∈ [−0.25, 0.15] around 0.30 m, swing height ∈ [0.03, 0.35], stance width ∈ [0.10, 0.45] |
| v_x / ω_z max, bin size | ±3 / ±5, 0.5 | ±5 / ±5, 0.476 (21 bins) |
| contact thresholds | 0.95 / 0.95 | 0.90 / 0.90 |
| estimator targets | body velocity + friction | friction + restitution (2-d) |
| rollout length, envs | 21 steps, 4096 envs | 24 steps, 4000 envs |
| ground friction DR | 0.40–1.00 (ground) | robot-side 0.1–3.0, ground 1.0 (average combine) |
| restitution DR | 0–1.0 | 0–0.4 |
| gait sampling | Gaussian around 4 gait centers | uniform category + binary phases |
| latency | ~20 ms | 30 ms (6 × 5 ms) |
| PD | Kp 20, Kd 0.5 | actuator net (Go1); Kp/Kd only in configs |

---

## 16. WTW behaviors the port must reproduce (with flags where useful)

1. Joint and foot order `[FL, FR, RL, RR]`, IsaacGym's sorted order (Section 3.1, ISSUE-012).
2. Lag buffer shifted every sim substep; zeroed on reset.
3. Actuator-net error/velocity history **not** reset on episode reset.
4. Observation history **not** reset per episode (`reset_history_on_episode_reset=False`). Consequence measured in the port (ISSUES_LOG NOTE-A4): the first 30 steps of an episode see the end of the previous one. Late in training the policy answers a history that shows a fall with saturated actions and falls again, in a loop that holds a few percent of the environments; WTW's released policy does the same more weakly. The port has a switch for experiments that clears the history at an episode reset, `env.reset_history_on_episode_reset` (`scripts/train.py --reset_history_on_episode_reset`); it is off by default, so the quirk is reproduced unless the switch is turned on (ISSUES_LOG NOTE-X1).
5. `last_actions` reset ordering (Section 6).
6. Batch-level sign bucketing in the ji22 reward combination.
7. `feet_slip` mutates `last_contacts`.
8. Contact-reward `command_sums` add `scale_dt + rew`.
9. Gait category labels `pace`/`bound` are physically swapped (logging only).
10. Observed gravity direction = perturbed direction (with the 401-step startup quirk).
11. Timeout uses `>` (1002-step episodes).
15. Policy dt is float32-rounded (`0.019999999552965164` s), which sets the step counts in Section 2: episode limit 1001, motor DR every 201 steps, gravity every 401 / cleared at 397. The port computes these counts from `WtwCfg.dt`, never from IsaacLab's `step_dt` (exactly 0.02 s).
12. Termination uses the current-step base contact force only.
13. `init_at_random_ep_len=True`, which never reaches the simulator: episodes start in sync (Section 2, B-01).
16. Stale `time_outs` on steps without any reset: PPO re-bootstraps the previously flagged envs (Section 10, A-01 = B-02).
14. Curriculum update on reset uses `ep_len = 500` even for short sums.

## 17. Unitree Go2: what the public Go2 fork changes (reference `third_party/walk-these-ways-go2` @ `d003207`)

The fork renames `go1_gym` to `go2_gym` and adds a Go2 robot. **Sections 1–16 apply to the Go2 unchanged**: after undoing the rename, the environment, rewards, curriculum, history wrapper and learner have no changed line against WTW @ `0e7236b` (ISSUES_LOG NOTE-G1). What differs is the robot and a few numbers.

| topic | Go1 (WTW) | Go2 (fork) | source in the fork |
|---|---|---|---|
| URDF | `go1.urdf`, 11.31 kg, trunk 4.8 kg | `go2.urdf`, 15.02 kg, base 6.92 kg | `resources/robots/go2/urdf/go2.urdf` |
| joints | 12, hip / thigh / calf per leg | the same 12 names, so the policy order `[FL, FR, RL, RR]` and the observation layout carry over | URDF |
| joint limits (rad) | hip ±0.803, thigh −1.047…4.189, calf −2.697…−0.916 | hip ±1.047; thigh −1.571…3.491 (front) and −0.524…4.538 (rear); calf −2.723…−0.838 | URDF |
| torque and speed limits | 33.5 N·m on every joint; 50 rad/s hip, 28 rad/s thigh and calf | 23.7 N·m hip and thigh, 35.55 N·m calf; 30.1 and 20.07 rad/s | URDF |
| bodies after merging fixed joints | base, and hip / thigh / calf / foot per leg: 17 | the same plus `Head_upper` and `Head_lower`: 19. Head contact is not base contact, so it does not end the episode | `dont_collapse` in the URDF; `terminate_after_contacts_on = ["base"]` |
| collision shapes | trunk box, hip cylinders, thigh and calf boxes, foot spheres r = 0.02 m | base box, hip cylinders, thigh boxes, three cylinders per calf (the calf and two `calflower` parts), foot spheres r = 0.022 m, head cylinder and sphere | URDF |
| default joint angles | hip ±0.1, thigh 0.8 front / 1.0 rear, calf −1.5 rad | the same | `go2_config.py` |
| actuator model | the Go1 actuator network `unitree_go1.pt` | **the same Go1 network** (the file is byte-identical); no Go2 network exists in the fork | `scripts/train.py:32`, `go2_gym/envs/base/legged_robot.py:1239` |
| PD gains | Kp 20, Kd 0.5, used on the robot only | Kp 25, Kd 0.6 in `go2_config.py` (Kp 20, Kd 0.5 in the released run's file), used on the robot only | `go2_config.py:31-32` |
| envs | 4,000 | 4,096 in the public config; **6,800 in the released run** | `go2_config.py:74`; the release's `parameters.pkl` |
| start height | 0.34 m | 0.34 m in the public config; **0.42 m in the released run** | `go2_config.py:11`; `parameters.pkl` |
| torque penalty | −0.0001 | −0.0001 in the public script; **−0.0002 in the released run** | `parameters.pkl` |
| gravity randomization | ±1 m/s² in `train.py`, ±2 in the released Go1 run (NOTE-S3) | ±1 m/s² in both | `scripts/train.py`; `parameters.pkl` |
| terrain | flat plane, 5 m tiles for spawning | flat plane, 1 m tiles; the released run has `terrain.curriculum = True`, which only adds a logged `terrain_level` and changes the spawn tile | `scripts/train.py`; `legged_robot.py` `_get_env_origins` |
| run length | released run: 49,820 iterations logged | released run: 20,000 iterations | `metrics.pkl` |

Three things follow for the port.

1. **The Go2 is simulated with Go1's motors.** The actuator network maps position-error and velocity history to torque and was fitted to Go1 hardware. The fork applies it to a heavier robot with different torque limits. We copy that choice, because the aim is to reproduce the online version, and mark it `# GO2-REF:`.
2. **The released policy and the public script disagree** on the env count, the start height and the torque penalty. `go2_cfg()` mirrors the public script. The acceptance run uses the released run's parameters, as the Go1 acceptance run did.
3. **The observation and action interfaces are identical to Go1's** (70 values per frame, 30 frames, 12 actions, action scale 0.25 with the hip scale 0.5), so the learner, the history buffer and the curriculum of sections 6–13 need no Go2 case.

Reference learning curve of the released Go2 run: ACCEPTANCE §7.3 and ISSUES_LOG NOTE-G1.
