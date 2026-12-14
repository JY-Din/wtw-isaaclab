# Acceptance metrics: when the port counts as "replicating WTW"

IsaacGym doesn't run on Ubuntu 24.04, so we can't produce new IsaacGym numbers on this machine. The references are therefore:

* **R1, WTW's released pretrained Go1 policy** (`runs/gait-conditioned-agility/pretrain-v0/.../checkpoints/{body,adaptation_module}_latest.jit`). We run it *inside our IsaacLab env*. If our env reproduces WTW's obs/action/physics semantics, this policy should walk, track, and hold every gait.
* **R2, WTW's own training log** of that policy (`metrics.pkl`; table in [WTW_TRAINING_EXPLAINED.md §14](WTW_TRAINING_EXPLAINED.md)).
* **R3, the paper's results**: Table 4 (in-distribution task rewards per gait) and Table 7 / Fig. 3–4 (curriculum, agility).

All metrics are produced by `scripts/eval_pretrained_wtw.py` and `scripts/evaluate.py` as JSON, and by the training logger.

## Metric definitions

| name | definition (per env, averaged over steps, then over envs) |
|---|---|
| `r_vxy` | exp(−‖v_cmd,xy − v_xy‖² / 0.25), range [0, 1] ("fraction of max", the paper's convention) |
| `r_wz` | exp(−(ω_cmd − ω_z)² / 0.25) |
| `r_cf` | 1 + (WTW `tracking_contacts_shaped_force` raw value), range [0, 1] |
| `r_cv` | 1 + (WTW `tracking_contacts_shaped_vel` raw value), range [0, 1] |
| `survival` | fraction of envs not terminated during the episode (timeouts count as survival) |
| `vx_err` | mean \|v_x − v_x,cmd\| over the last 15 s of a 20 s episode [m/s] |
| `contact_agreement` | fraction of (step, foot) pairs where `F_z > 1 N` equals `desired_contact > 0.5` |
| `max_trot_speed` | the largest v_x,cmd ∈ {1.0, 1.5, …, 3.5} (trot, f = 4 Hz) with survival ≥ 0.95 and mean v_x ≥ 0.8·cmd |
| training keys | identical to WTW: `train/episode/rew_<term>/mean` (episode sums ×dt), `train/episode/command_area_<cat>/mean`, `max_command_x_vel`, `max_command_yaw_vel`, `adaptation_loss/mean` |

The standard eval command, used unless stated otherwise, follows WTW `play.py`: f = 3 Hz, duration 0.5, body height 0, footswing 0.08 m, pitch 0, roll 0, stance width 0.25 m, stance length 0.40 m, v_y = 0, ω_z = 0. Gaits are set via θ: pronk (0,0,0), trot (0.5,0,0), bound (0,0.5,0), pace (0,0,0.5). DR is off, 256 envs, 20 s.

## 1. Structural gates (must all pass, CPU + GPU tests)

* Joint order `[FL_hip, FL_thigh, FL_calf, FR_…, RL_…, RR_…]` and foot order `[FL, FR, RL, RR]` (IsaacGym's order, ISSUE-012), asserted from the live articulation.
* The released WTW policy survives a short trot in our env (regression gate for policy-order parity, ISSUE-012).
* Go1: 17 bodies (base + 4 × hip/thigh/calf/foot), 12 joints. Total mass within 1% of 11.31 kg. Joint limits and effort equal to the URDF.
* Obs 70, privileged 2, history 2100, action 12. Obs slices match WTW_TRAINING_EXPLAINED §6 (layout test with known states).
* Golden unit tests vs the WTW source: curriculum (same seed gives identical samples and weights), gait clock, rewards, actuator-net torques, GAE.
* Standing test: zero action, DR off, 5 s. The base stays above 0.25 m (Go1) and Σ foot F_z is within ±10% of m·g.

## 2. Sim-to-sim parity with WTW's pretrained policy (R1). Go1, DR off

| check | threshold | reference |
|---|---|---|
| survival, each of the 4 gaits at v_x = 1.0 | ≥ 0.98 | policy is stable in IsaacGym |
| `vx_err`, trot at v_x = 1.0 / 2.0 | ≤ 0.15 / ≤ 0.30 m/s | `play.py` plot behavior |
| `r_vxy`: trot / other gaits (v_x = 1.0) | ≥ 0.85 / ≥ 0.75 | paper Table 4: 0.92 / 0.83–0.88 |
| `r_wz`, trot, ω_z = 1.0 rad/s, v_x = 0.5 | ≥ 0.60 | Table 4: 0.70 |
| `r_cf`, `r_cv`, each gait | ≥ 0.92, ≥ 0.90 | Table 4: 0.96–0.98, 0.94–0.95 |
| `contact_agreement`, each gait | ≥ 0.85 | — |

If parity fails while all structural gates pass, the difference is in physics or actuation (asset conversion, contact, actuator net, friction combine). Log it and bisect with the standing test, torque traces, and the friction read-back.

## 3. Learning-curve parity (R2). Go1, 4000 envs, `train.py` config

The reference is a single seed with visibly noisy curves (for example `rew_total` 3.04 at iteration 2000 but 2.53 at 3000), so the bands are wide.

| iteration | check | band | R2 value |
|---|---|---|---|
| 100 | `adaptation_loss` | < 1.5 (falling from ~2) | 0.93 |
| 1000 | `rew_tracking_lin_vel` | 5.5 – 10.5 | 7.79 |
| 1000 | `rew_tracking_ang_vel` | 2.0 – 4.5 | 3.08 |
| 2000 | `rew_tracking_lin_vel` | ≥ 9.5 | 12.71 |
| 2000 | `rew_tracking_contacts_shaped_force` | ≥ −9.0 | −6.82 |
| 4000 | `rew_tracking_lin_vel` | ≥ 10.5 | 13.85 |
| ≤ 6000 | `command_area_trot` | > 0.0567 (expansion started) | first > 0.0567 at ~3000 |
| 25000 | `command_area_trot` | ≥ 0.15 | 0.198 |
| 25000 | all 4 `command_area_*` | > 0.0567 | 0.145–0.198 |
| 25000 | `max_command_x_vel`, `max_command_yaw_vel` | ≥ 2.2, ≥ 2.5 | 2.62, 3.05 |

## 4. Final Go1 policy (≥ 25k iterations), paper Table 4 protocol (R3)

Commands are sampled per gait from that gait's *final curriculum distribution* (in-distribution), DR off, 1000 envs × 20 s.

| check | threshold | paper |
|---|---|---|
| `r_vxy`: trot / pronk / pace / bound | ≥ 0.85 / 0.78 / 0.77 / 0.80 | 0.92 / 0.85 / 0.83 / 0.88 |
| `r_wz`, all gaits | ≥ 0.58 | 0.63–0.70 |
| `r_cf`, all gaits | ≥ 0.94 | 0.96–0.98 |
| `r_cv`, all gaits | ≥ 0.92 | 0.94–0.95 |
| survival, flat | ≥ 0.98 | 1.00 (Table 3, flat) |
| survival with training DR | ≥ 0.95 | — |
| `max_trot_speed` | ≥ 2.5 m/s | curriculum max 2.6 (R2); 3 m/s trot at 4 Hz on hardware (Fig. 3) |
| body-height control (cmd ±0.1 m) | measured Δh ≥ 70% of commanded | qualitative (Fig. 1) |
| footswing control (0.05 vs 0.15 m) | peak swing height differs ≥ 0.05 m | qualitative |
| stance-width control (0.20 vs 0.40 m) | measured width differs ≥ 0.10 m | qualitative |
| pitch control (±0.3 rad) | correct sign, ≥ 50% of magnitude | qualitative |

## 5. Mini Cheetah (no WTW reference exists)

| check | threshold |
|---|---|
| training stability | ≥ 10k iterations, no NaN/Inf, `adaptation_loss` falling |
| curriculum | `command_area_trot` > initial by 15k iterations |
| trot at v_x = 1.0 | `r_vxy` ≥ 0.80, survival ≥ 0.95 (DR off) |
| each gait at v_x = 0.5 | `r_cf` ≥ 0.90, `r_cv` ≥ 0.88 |
| standing test | base > 0.22 m, Σ F_z within ±10% of m·g |

## 6. Throughput (informational)

Report env-steps/s and seconds per iteration at 4000 envs, and the share of time spent in the CPU curriculum. These numbers give the wall-clock estimate for §3–4 runs.
