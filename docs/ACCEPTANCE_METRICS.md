# Acceptance metrics: when the port counts as "replicating WTW"

IsaacGym doesn't run on Ubuntu 24.04, so we can't produce new IsaacGym numbers on this machine. The references are therefore:

* **R1, WTW's released pretrained Go1 policy** (`runs/gait-conditioned-agility/pretrain-v0/.../checkpoints/{body,adaptation_module}_latest.jit`). We run it *inside our IsaacLab env*. If our env reproduces WTW's obs/action/physics semantics, this policy should walk, track, and hold every gait.
* **R2, WTW's own training log** of that policy (`metrics.pkl`; table in [WTW_TRAINING_EXPLAINED.md §14](WTW_TRAINING_EXPLAINED.md)).
* **R3, the paper's results** (arXiv 2212.03238): appendix Table 5 (flat-ground task rewards per gait), Table 8 (curriculum parameters) and Fig. 3 (agility). Table 4 is the platform-terrain study; its flat-ground values, in parentheses there, come from a different command set and are higher. The paper's survival is the mean fraction of a 10 s episode survived. Ours is the fraction of robots that survive the whole 20 s, which is stricter. The thresholds below are therefore **project criteria informed by the paper**, not the paper's protocol.

All metrics are produced by `scripts/eval_pretrained_wtw.py` and `scripts/evaluate.py` as JSON, and by the training logger. How a report is scored, and when it counts for acceptance, is fixed in "Scoring rules" at the end.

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
| `r_vxy`: trot / other gaits (v_x = 1.0) | ≥ 0.85 / ≥ 0.75 | paper Table 5: 0.92 / 0.83–0.88 |
| `r_wz`, trot, ω_z = 1.0 rad/s, v_x = 0.5 | ≥ 0.60 | Table 5: 0.70 |
| `r_cf`, `r_cv`, each gait | ≥ 0.92, ≥ 0.90 | Table 5: 0.96–0.98, 0.94–0.95 |
| `contact_agreement`, each gait | ≥ 0.85 | — |

If parity fails while all structural gates pass, the difference is in physics or actuation (asset conversion, contact, actuator net, friction combine). Log it and bisect with the standing test, torque traces, and the friction read-back.

## 3. Learning-curve parity (R2). Go1, 4000 envs, the released run's config

Run `scripts/train.py --robot go1 --num_envs 4000 --max_iterations 25000 --wtw_params third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/parameters.pkl`. `--max_iterations` is required: the default is WTW's 100,000. The R2 curves come from that run, which randomized gravity over ±2 m/s², not the ±1 m/s² in WTW's `train.py` (NOTE-S3). WTW's gravity "impulse" lasts 397 of every 401 steps, so the tilt is on nearly all the time, and with `train.py`'s ±1 m/s² training is measurably easier (NOTE-S4).

The reference is a single seed with visibly noisy curves (for example `rew_total` 3.04 at iteration 2000 but 2.53 at 3000), so the bands are wide. For a term-by-term comparison, WTW's full log (`metrics.pkl`, 4,982 rows, one per 10 iterations) loads without `dill` if the unpickler maps `dill._dill._get_attr` to `getattr` and `dill._dill._import_module` to `importlib.import_module`; our `metrics.jsonl` has the same keys.

| iteration | check | band | R2 value |
|---|---|---|---|
| 100 | `adaptation_loss` | < 1.5 (falling from ~2) | 0.93 |
| 1000 | `rew_tracking_lin_vel` | 5.5 – 10.5 | 7.79 |
| 1000 | `rew_tracking_ang_vel` | 2.0 – 4.5 | 3.08 |
| 2000 | `rew_tracking_lin_vel` | ≥ 9.5 | 12.71 |
| 2000 | `rew_tracking_contacts_shaped_force` | ≥ −9.0 | −6.82 |
| 4000 | `rew_tracking_lin_vel` | ≥ 10.5 | 13.85 |
| ≤ 6000 | `command_area_trot` | > 0.0567 (expansion started) | first > 0.0567 at ~3000 |
| 24,890–24,990 | `command_area_trot` | ≥ 0.15 | 0.198 |
| 24,890–24,990 | all 4 `command_area_*` | > 0.0567 | 0.145–0.198 |
| 24,890–24,990 | `max_command_x_vel`, `max_command_yaw_vel` | ≥ 2.2, ≥ 2.5 | 2.60, 3.03 |

## 4. Final Go1 policy (≥ 25k iterations): project criteria informed by paper Table 5 (R3)

Commands are sampled per gait from a saved curriculum distribution, DR off, 1000 envs × 20 s. Two distributions are used and reported separately: **WTW's own final grid** (the released run's `curriculum/distribution.pkl`, iteration 49,500), which is the common test for every policy, and **the evaluated run's own final grid**. The acceptance verdict uses the run's own grid. The report's suite names keep the prefix `table4_` from before the citation was corrected.

| check | threshold | paper |
|---|---|---|
| `r_vxy`: trot / pronk / pace / bound | ≥ 0.85 / 0.78 / 0.77 / 0.80 | 0.92 / 0.85 / 0.83 / 0.88 |
| `r_wz`, all gaits | ≥ 0.58 | 0.63–0.70 |
| `r_cf`, all gaits | ≥ 0.94 | 0.96–0.98 |
| `r_cv`, all gaits | ≥ 0.92 | 0.94–0.95 |
| survival, flat | ≥ 0.98 | 1.00 (Table 4, flat value; mean fraction of a 10 s episode) |
| survival with training DR, mean of 3 seeds | ≥ 0.95 | — |
| `max_trot_speed` | ≥ 2.5 m/s | curriculum max 2.6 (R2); 3 m/s trot at 4 Hz on hardware (Fig. 3) |
| body-height control (cmd ±0.1 m) | measured Δh ≥ 0.02 m each way | WTW released, our sim: 0.031 / 0.029 m |
| footswing control (0.05 vs 0.15 m) | 95th-percentile foot height differs ≥ 0.03 m | WTW released, our sim: 0.043 m |
| stance-width control (0.20 vs 0.40 m) | measured width differs ≥ 0.10 m | WTW released, our sim: 0.138 m |
| pitch control (±0.3 rad) | correct sign, ≥ 50% of magnitude | WTW released, our sim: 0.214 / 0.222 rad |

The control-response thresholds are 70% of what WTW's released policy achieves in our simulator, rounded (2026-12-14, `.sim/scratch/release_final_reference.py`, which ran this protocol on the released policy with commands from our first 25k run's grid at iteration 24,500). That choice was a mistake: the released run does save its curriculum, and 383 of those 4,000 draws came from cells outside WTW's final grid, so the released policy was tested partly out of distribution. The reference numbers here are to be re-measured on WTW's own grid (S5c). *Re-measured 2026-12-17 (`runs/eval/final_20261217/released_flat.json` and `released_dr.json`, ISSUES_LOG NOTE-S5f): on its own grid the released policy passes all 27 flat rows (closest: pace `r_vxy` 0.780, pronk `r_cf` 0.9425), survives training DR at 0.989–0.995 as the mean of three seeds, and trots at the 3.5 m/s command. The control responses are unchanged, since they use fixed commands, so the thresholds stand.* The first version took 70% of the commanded change from the paper's figures, but the released policy itself moves its body only ~30% of a body-height command and its feet ~43% of a footswing change. WTW's reward weights explain this: `jump` and `feet_clearance_cmd_linear` are small against the tracking terms. On that protocol the released policy passed every tracking row (pace `r_vxy` 0.772, just above 0.77), survives training DR at 0.973–0.993, and trots at 3.5 m/s.

```bash
python scripts/evaluate.py --run_dir <run> --final
python scripts/evaluate.py --run_dir <run> --final --dr train
```

The second command checks survival only, over three seeds. Gravity is global in WTW, so the 1,000 robots of one rollout share the same three gravity draws. Each seed therefore uses a fresh scene and a logged gravity trace that depends only on the seed and the gait, so every policy faces identical gravity. The check uses the mean over seeds, and the report flags any seed whose verdict differs. Survival counts timeouts as successes and first-episode terminations as falls. Control tests use up to 256 envs at 1 m/s trot and 3 Hz. After 5 s, average live first-episode samples per env, excluding the done step, then average across envs. Base height is world z (m) above the flat plane. Swing height averages each foot’s 95th percentile of world z over time (m). Stance width averages |y_FL − y_FR| and |y_RL − y_RR| in the yaw-aligned base frame (m). Command pitch is −asin(projected gravity x) in rad.

## 5. Mini Cheetah (no WTW reference exists)

| check | threshold |
|---|---|
| training stability | ≥ 10k iterations, no NaN/Inf, and two `adaptation_loss` clauses (criteria v3). Early drop: its mean over iterations 1,000–1,990 is below its mean over 0–490. Bounded later: its mean over 9,500–9,990 is below its logged row at iteration 0 |
| curriculum | `command_area_trot` at iteration 15,000 > its value at iteration 0 |
| trot at v_x = 1.0 | `r_vxy` ≥ 0.80, survival ≥ 0.95 (DR off) |
| each gait at v_x = 0.5 | `r_cf` ≥ 0.90, `r_cv` ≥ 0.88 |
| standing test | base > 0.22 m, Σ F_z within ±10% of m·g |

Why two clauses (v3, 2026-12-21): the v2 clause asked for the mean over 9,500–9,990 to be below the mean over 0–490. WTW's released Go1 log fails that (0.992 against 0.926), and so does our Go1 run (1.043 against 0.910). In every 25k log we have, the loss falls for the first 1,000–2,000 iterations and then rises while the command curriculum widens the range the estimator must cover, so a late mean above the first 500 iterations is WTW's normal behavior, not a fault. The v3 clauses test what the v2 clause was meant to test: the estimator learns (early drop) and does not diverge (later mean below the untrained value at iteration 0). Measured values and the v2 verdict: ISSUES_LOG NOTE-S6b.

Train with `scripts/train.py --robot mini_cheetah --num_envs 4000 --max_iterations 25000` and no `--wtw_params`: WTW's parameter files are Go1-specific (actuator network, joint angles, heights).

## 6. Throughput (informational)

Report env-steps/s and seconds per iteration at 4000 envs, and the share of time spent in the CPU curriculum. These numbers give the wall-clock estimate for §3–4 runs.

Measured 2026-12-14 (RTX 5080, both 25k Go1 runs): 1.08 s/iteration alone (≈ 89k env-steps/s, so 25k iterations ≈ 7.5 h) and 1.82 s/iteration while another training shares the GPU (≈ 12.6 h). The curriculum's share of the time is not measured yet. Memory and parallel-job limits: MIGRATION_PLAN §11.

## 7. Unitree Go2 (criteria v4; reference: the public Go2 fork's released run)

**Reference.** `third_party/walk-these-ways-go2` @ `d003207` (a fork of WTW for IsaacGym; MIGRATION_PLAN §13), run `runs/gait-conditioned-agility/pretrain-go2/train/142238.667503`: 20,000 iterations with 6,800 envs. The fork's training code is WTW's, line for line, so every metric keeps its definition from the table at the top. No paper covers the Go2 policy and IsaacGym does not run on this machine, so the references are: **R1** the released Go2 policy run in our simulator, **R2** the release's training log, **R3** our trained policy against the released one under one protocol.

The fork's files are untrusted data (AGENTS.md). `scripts/import_go2_reference.py` converts the release once into `runs/reference/go2/142238.667503`: config, log and curriculum grids through a data-only pickle decoder that executes nothing, the weights through `torch.load(weights_only=True)` into our own network, and the TorchScript pair exported again by our code. Every Go2 check reads the converted copy; `run_info.json` there records the sha256 of each input and output.

### 7.1 Structural gates (Go2)

* 19 bodies: `base`, `Head_upper`, `Head_lower` and 4 × hip/thigh/calf/foot (the URDF keeps the head parts and the feet as separate bodies with `dont_collapse`). 12 joints in the policy order `[FL, FR, RL, RR]`. Total mass within 1% of 15.02 kg. Joint limits, effort and velocity limits equal to the URDF.
* Go1's actuator network drives the Go2, as in the fork (`scripts/train.py:32`, `go2_gym/envs/base/legged_robot.py:1239`). Observation 70, privileged 2, history 2100, action 12, as Go1.
* `go2_cfg()` differs from `go1_cfg()` in three fields only: 4,096 envs, Kp 25 and Kd 0.6 (the gains are unused under the actuator network). The release's own parameters change five fields of `go2_cfg()`: 6,800 envs, start height 0.42 m, `reward_scales.torques` −0.0002, and Kp 20 / Kd 0.5 (unused).
* Standing test: zero action, DR off, 5 s. The base stays above 0.25 m and Σ foot F_z is within ±10% of m·g.

### 7.2 Sim-to-sim parity of the released Go2 policy (R1). DR off

The rows and thresholds of §2, unchanged: the same suites (each gait at v_x = 1.0, trot at 2.0, trot with ω_z = 1.0), the standard eval command, 256 envs, 20 s. Reason: the rewards and commands are the same as Go1's, WTW's Go1 release meets these rows in our simulator, and there is no Go2-specific publication to take other numbers from.

```bash
python scripts/evaluate.py --run_dir runs/reference/go2/142238.667503
```

If a row fails while §7.1 passes, the cause is found before any long run (as for ISSUE-012).

### 7.3 Learning-curve parity (R2). Go2, the release's config

Run `scripts/train.py --robot go2 --num_envs 6800 --max_iterations 20000 --wtw_params runs/reference/go2/142238.667503/release_params.yaml`, seed 1: the release's 6,800 envs, start height and torque penalty. Each band has the same ratio to the Go2 release's value as the §3 band has to WTW's Go1 value (the ratio is in the last column), so no Go2 number is chosen by hand.

| iteration | check | band | R2 value (Go2 release) | §3 ratio |
|---|---|---|---|---|
| 100 | `adaptation_loss` | < 1.3 | 0.80 (1.83 at iteration 0) | 1.61 |
| 1000 | `rew_tracking_lin_vel` | 8.1 – 15.5 | 11.47 | 0.706 – 1.348 |
| 1000 | `rew_tracking_ang_vel` | 3.0 – 6.7 | 4.59 | 0.649 – 1.461 |
| 2000 | `rew_tracking_lin_vel` | ≥ 10.0 | 13.38 | 0.747 |
| 2000 | `rew_tracking_contacts_shaped_force` | ≥ −10.3 | −7.79 | 1.320 |
| 4000 | `rew_tracking_lin_vel` | ≥ 9.9 | 13.04 | 0.758 |
| ≤ 2,700 | `command_area_trot` | > 0.0567 (expansion started) | first > 0.0567 at 1,280 | 2.1 |
| 19,890–19,990 | `command_area_trot` | ≥ 0.24 | 0.316 | 0.758 |
| 19,890–19,990 | all 4 `command_area_*` | > 0.0567 | 0.256 – 0.316 | — |
| 19,890–19,990 | `max_command_x_vel`, `max_command_yaw_vel` | ≥ 2.6, ≥ 3.7 | 3.06, 4.48 | 0.846, 0.825 |

The Go2 release widens its command range earlier and further than WTW's Go1 release did (trot area 0.316 after 20,000 iterations against 0.185 for Go1 at the same point). It also trained with 6,800 envs against 4,000, so the two logs are not comparable per iteration, and the Go2 bands are taken from the Go2 log alone.

### 7.4 Final Go2 policy (20,000 iterations) against the released one (R3)

Two parts, both required.

**(a) Fixed commands.** Our policy meets the §7.2 rows: `python scripts/evaluate.py --run_dir <run>`.

**(b) Same protocol, both policies.** The §4 protocol: commands sampled per gait from a saved curriculum grid, DR off, 1,000 envs × 20 s, then survival with training DR over three seeds, the trot speed sweep and the four control responses. Both policies get their commands from **the released run's final grid** (iteration 19,500), with the same seeds, so they face the same commands and the same gravity draws. Our policy passes a row when its value is at least the released policy's value, measured in our simulator, minus the margin:

| row | margin below the released policy | where the margin comes from |
|---|---|---|
| `r_vxy`, each gait | 0.07 | §4 thresholds are 0.06–0.08 below the paper's values |
| `r_wz`, each gait | 0.05 | §4: 0.58 against the paper's lowest 0.63 |
| `r_cf`, `r_cv`, each gait | 0.02 | §4: 0.94 and 0.92 against 0.96 and 0.94 |
| survival, flat, each gait | 0.02 | §4: 0.98 against 1.00 |
| survival with training DR, mean of 3 seeds, each gait | 0.04 | §4: 0.95 against the 0.989–0.995 that WTW's Go1 release reaches in our simulator |
| `max_trot_speed` | 0.5 m/s (one step of the sweep) | — |
| body-height, footswing, stance-width and pitch responses | at least 70% of the released policy's response, with the same sign | the §4 rule |

A control response that the released policy itself does not show (its response is zero or has the wrong sign) is reported and not checked. Our policy's results on its own final grid are reported beside these as a diagnostic.

```bash
python scripts/evaluate.py --run_dir runs/reference/go2/142238.667503 --final
python scripts/evaluate.py --run_dir runs/reference/go2/142238.667503 --final --dr train
python scripts/evaluate.py --run_dir <run> --final --distribution runs/reference/go2/142238.667503 --reference_report <released flat report>
python scripts/evaluate.py --run_dir <run> --final --dr train --distribution runs/reference/go2/142238.667503 --reference_report <released DR report>
```

## Scoring rules (criteria v4 of 2026-12-23; v3 is of 2026-12-21; v2 was frozen 2026-12-14 before the rerun's final results existed)

These rules exist because the first S5 scoring left choices open that changed verdicts (independent review, `docs/audits/2026-12-14_independent_review.md`). v3 differs from v2 in one place only, the §5 `adaptation_loss` clause, and that change was made after the Mini Cheetah result was known (changelog below). §§1–4 are unchanged, so Go1 results scored under v2 stand. v4 adds §7 (Go2) and changes nothing in §§1–6; it was frozen on 2026-12-23, before any Go2 simulation or training of ours had run.

**Learning curves (§3, §5).** The logger writes one row per 10 iterations. The value checked is the **logged row at the named iteration**, which is also how the R2 column was read. The mean of the rows within ±50 iterations is reported beside it. Where the two disagree on pass or fail, the check is recorded as **marginal**, not as a pass. End-of-run rows use the rows from 24,890 to 24,990 for our run and the same rows of WTW's log. The run must have finished: exit 0, a checkpoint at iteration 24,999, every logged scalar finite. `scripts/check_curves.py` (S5e) implements this. `.sim/scratch/s5_checks.py`, which used the ±50 mean as the verdict, is retired.

How the tool applies the rule (no change to the rule):

- Run it as `python scripts/check_curves.py --run_dir <run>` (CPU, no Isaac Sim). It writes `runs/eval/curves_<robot>_<time>.json` with the criteria version, the code identity and the sha256 of both logs. `--strict` exits 1 unless the overall status is `pass`.
- Overall status: `fail` if any check fails, else `incomplete` if any is pending, else `marginal`, else `pass`.
- It checks the last logged iteration (≥ 24,990) and the checkpoint iteration (≥ 24,999). It cannot see the training process's exit code: read that from the runner's result file and record it with the verdict.
- On a run that is still training, a row check read less than 50 iterations after its named row uses a partial window. Treat it as provisional and score again later.

**Final policy (§4).** A report counts for acceptance only if the protocol was complete: 1,000 envs per gait, 20 s episodes, the run's own checkpoints at iteration ≥ 24,999, a TorchScript pair that reproduces `ac_weights_last.pt`, the run's own curriculum record no more than 500 iterations older than the model, and three seeds for the DR report. Anything else is a diagnostic report and says why. S5 needs an eligible flat report and an eligible DR report, both passing. Values are reported at full precision.

A `--final` report carries `protocol.role` (`acceptance`, `diagnostic` with the reasons, or `reference` for the released policy), `checks_pass` (thresholds only) and `overall_pass` (thresholds and an acceptance role). Each DR suite lists its seeds with their command seed and gravity draws; a check whose verdict differs between a seed and the pooled value is flagged `reversal`. `episode_fraction` is the mean share of rollout steps a robot was live. It leaves out the step on which the episode ends, so a robot that lasts to the timeout on the last step reads (steps − 1)/steps.

**Go2 (§7).** The same rules with Go2's numbers. Curves: the logged row decides and the ±50 mean beside it can make a row `marginal`; end-of-run rows are 19,890 to 19,990 in our log and in the converted reference log; the run must have finished (exit 0, a checkpoint at iteration 19,999, every logged scalar finite). Final policy: a report of our policy counts for acceptance only with 1,000 envs per gait, 20 s episodes, the run's own checkpoints at iteration ≥ 19,999, a TorchScript pair that reproduces `ac_weights_last.pt`, three seeds for the DR report, the released run's grid at iteration 19,500 as the command source, and a reference report of the released policy made with the same grid, seeds, env count, episode length and DR mode. The thresholds of §7.4(b) are computed from that reference report and stored in our policy's report beside the values. The released policy's own `--final` reports have the role `reference` and carry measurements without a verdict. Go2 is accepted when §7.1, §7.2, §7.3 and both parts of §7.4 pass; the result is for one training seed.

If the released Go2 policy cannot meet §7.2 in our simulator and the cause is not a fault of the port, it cannot serve as the yardstick of §7.4(b). The criteria then need a new version, with the reason, before the long run starts.

**Changelog.**

| version | date | change |
|---|---|---|
| v1 | 2026-12-14 | S5a brief: body-height Δ ≥ 0.07 m, footswing Δ ≥ 0.05 m (70% of the commanded change, guessed from the paper's figures). §3 scored by `.sim/scratch/s5_checks.py` with ±50-iteration means. First run: 23/27 flat checks |
| v2 | 2026-12-14 | body-height Δ ≥ 0.02 m and footswing Δ ≥ 0.03 m (70% of the released policy's own response in our simulator; changed after the first policy's results were known). §3 scored by the logged row. Protocol eligibility, three-seed DR survival and WTW's own grid added. First run rescored: 25/27 flat, 1/4 DR (single seed, unpaired gravity) |
| v3 | 2026-12-21 | §5 `adaptation_loss` clause replaced; nothing else changes, so §§1–4 results under v2 stand. v2 asked for the mean over 9,500–9,990 to be below the mean over 0–490. WTW's released Go1 log fails that (0.992 against 0.926), and so does our Go1 run (1.043 against 0.910): the loss falls for 1,000–2,000 iterations and then rises as the command range widens. v3: the mean over 1,000–1,990 is below the mean over 0–490, and the mean over 9,500–9,990 is below the row at iteration 0. **Changed after the Mini Cheetah result was known** (v2 verdict: fail on this clause, 1.104 against 1.000; NOTE-S6b), on the owner's decision of 2026-12-21. Mini Cheetah rescored: curves `pass`, 6 of 6 rows (NOTE-S6c) |
| v4 | 2026-12-23 | §7 added: Unitree Go2 against the public Go2 fork's released run (structural gates, parity of the released policy, curve bands at the §3 ratios, and the final policy within fixed margins of the released one on the released run's grid). Nothing changes in §§1–6, so Go1 and Mini Cheetah results stand. Frozen before any Go2 simulation or training of ours ran; the only Go2 numbers known were the release's own log, config and grids (ISSUES_LOG NOTE-G1) |

Results under v1, v2, v3 and v4 are kept apart in ISSUES_LOG. A threshold changes only with a new version and a stated reason.
