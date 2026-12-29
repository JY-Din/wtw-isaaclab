# Walk These Ways on IsaacLab — independent progress review and release plan

**Decision on December 14, 2026 — keep S5 running and leave acceptance open.** The released Go1 policy works in the port. The first policy trained here learned four gaits but missed five current final checks. The corrected policy is still training. Mini Cheetah has completed short training runs. Its sustained learning remains unverified.

This review covers the working tree, including the 57 staged files on top of `9db4346`, from the planning baseline `333b6a8`. The reference is WTW `0e7236b` and the framework is IsaacLab `e3f7d9f` (v3.0.0). The [evidence snapshot](2026-12-14_evidence.json) records the source paths, file hashes, scoring windows, raw summaries and rescored failures. Times are Eastern. Training folder names use UTC.

## Goal and progress

The [migration plan](../MIGRATION_PLAN.md#L8-L19) and Claude's project record agree on flat-ground simulation in the isolated `wtw-isaaclab` environment. The plan still calls the robot pair an assumption. This review follows the two implemented tasks, Unitree Go1 and MIT Mini Cheetah. Go2, terrain generalization and physical deployment have no acceptance evidence here.

**Proposed release goal.** A fresh checkout with the pinned submodules and documented environment can train and evaluate both robots with WTW's observation history, actions, rewards, curriculum and PPO adaptation. Go1 must pass the released-policy test, reproduce the declared learning milestones and pass the final behavior tests. Mini Cheetah must meet its own stability, expansion and gait targets. An offline test must establish exactly what the upstream Go1 loader can consume. Each claim must link to a reproducible report.

| Claim | Evidence | Verdict |
|---|---|---|
| M0–S3 environment, algorithms and integration | Fresh CPU run, 174 passed in 5.33 s. [Saved GPU suite](../../.sim/bridge/results/20261214-152336-2-f0cf086a480c48c29160eadbbb91fec9.log) recorded 54 passed in 74.52 s and exit 0. Includes asset, standing, timing, quaternion, training and evaluation tests. | Strong evidence for implementation and short runs. The GPU is occupied by S5, so I used its prior test log. |
| S4 released policy | [WTW fixed commands](../../runs/eval/pretrained_wtw_20261214-144407.json) passed 23/23, with 100% survival in all six suites, 256 environments × 20 s. Both policy hashes match the pinned files. | Good evidence of compatibility on these commands. No paired IsaacGym physics measurements. |
| S5 first Go1 run | [093259.552543](../../runs/go1/2026-12-14/train/093259.552543) finished 25,000 updates, 4,000 × 24 samples each, in 36,212 s. About 66,300 environment steps/s. Its [fixed tests](../../runs/eval/go1_20261214-145144.json) passed 23/23. | Useful baseline. Superseded by three training changes. Final checks failed. |
| S5 corrected Go1 run | [014819.707073](../../runs/go1/2026-12-15/train/014819.707073) logged iteration 3,500 at the 22:15 snapshot (14%), 336,096,000 samples, no nonfinite logged scalars. Seed 1 and released settings, including ±2 m/s² gravity. | Early learning and expansion observed. No final policy verdict. |
| S6 Mini Cheetah | [Latest short run](../../runs/s4a/mini_cheetah/2026-12-13/train/180247.689273) has 512 environments and a checkpoint at index 9. Standing has simulator coverage. | Ten updates demonstrate the training path. The 10k/15k milestones and trained gait evaluations are open. |
| S7 documentation and export | Training explainer and setup guide exist. [README](../../README.md) still reports implementation in progress. | Finish release instructions, evidence, open issues and compatibility scope. |

![Trot curriculum growth and survival with training randomization](2026-12-14_go1_comparison.png)

## How much do the measurements establish?

### Training

I compared the port's JSONL with 4,982 records in the released `metrics.pkl`. Each single iteration below is an existing summary row. The last window uses the same 11 logged rows for each completed run. Labels start at zero. Logged command maxima describe requested speeds. A separate speed sweep measures what the robot achieved.

| Measurement | WTW | First Go1 | Corrected Go1 | Project criterion |
|---|---:|---:|---:|---:|
| Adaptation loss at 100 | 0.929 | 0.954 | 1.054 | <1.5 |
| Linear / angular tracking at 1,000 | 7.787 / 3.083 | 7.051 / 2.736 | 9.363 / 3.502 | 5.5–10.5 / 2.0–4.5 |
| Linear tracking at 2,000 | 12.714 | 10.961 | 12.792 | ≥9.5 |
| Contact-force reward at 2,000 | −6.821 | −8.168 | **−8.99684** | ≥−9 |
| Same reward, 1,950–2,050 mean | −6.952 | −8.728 | **−9.12515** | Same cutoff in local script |
| First trot area above 0.0567 | 2,850 | 2,610 | 3,200 | By 6,000 |
| Linear tracking at 4,000 | 13.853 | 13.092 | Pending | ≥10.5 |
| Trot area at 24,890–24,990 | 0.198 | 0.256 | Pending | ≥0.15 |
| Max requested forward / yaw at 24,890–24,990 | 2.60 / 3.03 | 2.61 / 3.56 | Pending | ≥2.2 m/s / 2.5 rad/s |

The [written test](../ACCEPTANCE_METRICS.md#L55-L66) names iteration 2,000. The [local comparison script](../../.sim/scratch/s5_checks.py#L26-L47) averages across 1,950–2,050. That choice flips the corrected result. Its main end comparison also aligns each log to its own end, comparing 25k with 49.8k. Its later diagnostic section does include the common window. Preserve both readings for this run and publish a versioned scoring rule before evaluating another seed.

The first run met the listed learning milestones using the last available window. Broader curve agreement remains unproven. Over 19,900–20,100 the mean joint-limit penalty was −0.51 here versus −51.65 in WTW. Collision was −1.37 versus −34.56. Inspect actual falls, episode lengths and per-step penalties by command difficulty before interpreting lower penalty sums as better dynamics.

### Final policy behavior

I rescored the saved [flat](../../runs/eval/go1_20261214-145716.json) and [randomized](../../runs/eval/go1_20261214-150210.json) reports with the current [criteria](../../wtw_isaaclab/eval/final_policy.py#L115-L149). The first policy passed **25/27 flat** and **1/4 randomized**. Its original flat JSON says 23/27. After seeing the released controller's response, the project revised the [original thresholds](../codex_briefs/S5a_final_policy_eval.md) for body-height change from 7 to 2 cm and footswing change from 5 to 3 cm. Both height checks changed verdict. Keep the two score versions distinct.

| Physical gait | Flat linear tracking / minimum | Flat survival, minimum 98% | Randomized survival, minimum 95% | Released policy, same randomized benchmark |
|---|---:|---:|---:|---:|
| Pronk | 0.810 / 0.78 | 98.8% | **94.1%** | 98.6% |
| Trot | 0.892 / 0.85 | 99.8% | 97.7% | 98.9% |
| Bound | 0.808 / 0.80 | **97.9%** | **92.7%** | 99.3% |
| Pace | **0.76654 / 0.77** | 98.9% | **84.3%** | 97.3% |

The first policy's 2.5 m/s top qualifying trot **meets** the stated gate. WTW qualified through the sweep ceiling of 3.5 m/s. One additional survivor would change the flat bound verdict. Pace under randomization fell 107 survivors short per 1,000. Those warrant different investigation priorities.

### Three limits on the evidence

1. **The WTW curriculum exists.** The [acceptance document](../ACCEPTANCE_METRICS.md#L86) and [issue log](../ISSUES_LOG.md#L274) say it was absent. The pinned [distribution stream](../../third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/curriculum/distribution.pkl) has 100 records ending at 49,500. A [unit test](../../tests/unit/test_runner.py#L165-L178) even reads it. All four grids match the port's coordinates exactly. The [reference script](../../.sim/scratch/release_final_reference.py#L34-L46) drew commands using the first port run at 24,500. Replaying the 1,000 cell draws per physical gait with seeds 1–4 gave 98 pronk, 98 trot, 90 bound and 97 pace draws from zero-weight cells in WTW's last saved grid. That is **383/4,000 (9.6%)** before command postprocessing. Both policies faced a useful common test. WTW's own distribution still needs a separate test. Fixed posture trials and the §2 suites use independent commands.
2. **The paper and project measure different outcomes.** The quoted flat tracking values are in [Table 5 of the published supplement](https://proceedings.mlr.press/v205/margolis23a/margolis23a-supp.pdf#page=1). [Main paper Table 4](https://proceedings.mlr.press/v205/margolis23a/margolis23a.pdf#page=7) studies platforms, with flat results for context. Its survival measure is mean fraction of a 10 s episode survived. This project scores the fraction of robots surviving a full 20 s. [Appendix Table 8](https://arxiv.org/pdf/2212.03238#page=14) gives curriculum settings. Label the current tests as project criteria informed by WTW. Correct the references in the docs and the report strings.
3. **The angular cap is a credible contributor.** The [unit conversion](../../wtw_isaaclab/assets/robots.py#L84-L85), [authored-value test](../../tests/sim/test_robot_assets.py#L36-L40) and [high-speed probe](../ISSUES_LOG.md#L292) support that conclusion. The probe measured speeds above the old limit with the limit removed. The rerun also changed initial episode synchronization and timeout bootstrapping ([triage](2026-12-14_triage.md)). A difference between runs cannot identify the effect of the cap alone. The prior claim of a proven cause goes too far.

## Plan audit and independent plan

Claude's order of work makes sense for a port. Testing a released controller before training helped expose the [joint-order error](../ISSUES_LOG.md#L139). A shared environment and pure PyTorch learner make comparison with upstream practical. The main sequencing problem was starting the expensive training job before the physics audit and final evaluator were complete. The final protocol and its control thresholds changed after the first policy was trained.

| Choice | Benefit | Cost or limitation |
|---|---|---|
| Keep the direct environment, explicit torques and custom PPO | Preserves WTW's step order, estimator gradients and reset quirks. Golden tests can isolate a mismatch. | The team owns custom training, export and resume behavior. Fidelity includes known WTW defects. Keep improvements in separately measured variants. |
| Keep the existing single-run milestones | Quick feedback against a real WTW training trace. | A broad band or a higher curriculum area can hide large differences in failures and penalties. |
| Add fixed comparisons and matched disturbances | Isolates controller performance from which commands each curriculum unlocked. | Extra evaluations and test fixtures. A frozen grid may omit skills unlocked later, so keep each policy's own distribution as a separate result. |
| Add independent training seeds after the first qualifying result | Shows whether another run learns the same skills. | Two more full Go1 runs cost about 20 GPU-hours at the first run's rate, potentially more on the shared GPU. |

### Execution order and exit criteria

These are recommendations. They do not retroactively change any project threshold or launch jobs.

1. **Freeze scoring and preserve S5 now.** Let the running job finish. Keep its launch log, effective config, submodule IDs, checkpoint hashes, grid iteration and the best available source snapshot. Mark missing launch-time evidence as unknown. Move the ignored curve scorer and reference comparison into tested project tools. For this run show exact rows and the existing window side by side. For future runs predeclare the named row as primary at 100, 1k, 2k and 4k, and use 24,890–24,990 for both end windows. Require a completed 25,000-update checkpoint and exit 0. Tests must catch missing rows, short runs, changed grids and mixed checkpoint pairs. Document `--max_iterations 25000` explicitly. The [training CLI](../../scripts/train.py#L145) defaults to 100,000.
2. **Score the corrected policy before tuning.** Repeat §2 with the released policy and §3–4 for the corrected run. Retain original and revised score versions. Report each failure at full precision. For the existing run identify its last saved grid as a proxy, since a retrospective final snapshot cannot be recovered from mean weights. For future runs require synchronized snapshots. The target is 23/23 released checks, all declared §3 milestones, 27/27 flat checks and 4/4 randomized checks. Track actual speed separately from the requested range.
3. **Test the size and stability of any gap.** Evaluate the release, first port policy and corrected policy against the same saved WTW 49,500 command sample. Repeat on each policy's own last available grid and label the sources. Use at least three independently seeded scene schedules per gait, with paired command arrays and gravity traces across policies. Keep the original seed as a regression test. Save per-gait survival counts, tracking scores, command bins and fraction of the episode observed. Report variation across schedules and flag any reversal of the pass verdict. A falling robot contributes fewer samples to the [current tracking average](../../wtw_isaaclab/eval/metrics.py#L28-L65). If pace still fails, localize failures by speed, yaw and gravity first. A causal claim about the cap requires matched training with only that cap varied.
4. **Validate Mini Cheetah before spending more on Go1 replication.** Guard robot and resume settings, run the standing and training smoke tests, then train 15,000 updates using its PD configuration. Use [§5](../ACCEPTANCE_METRICS.md#L95-L103) for the 10k stability and 15k expansion milestones. Define “falling” in advance, for example a lower mean adaptation loss in the last 500 updates through 10k than the first 500. Check finite losses and parameters, trot tracking ≥0.80 and survival ≥0.95 at 1 m/s, plus force/velocity scores ≥0.90/0.88 in all four gaits at 0.5 m/s. This demonstrates transfer to a second robot without a released WTW reference.
5. **Close the release and qualify stronger claims separately.** Run the offline loader test, complete the README, update the stale ISSUE-014 status and publish compact reports, plots, commands and known differences. Verify from a clean checkout through the documented GPU runner. For a repeatability claim, add two prespecified Go1 training seeds, publish every result and require each to clear the fixed criteria. A single qualifying run supports a demonstration. Even three port seeds cannot establish equivalence to an unknown distribution of IsaacGym training outcomes.

### Rechecking this snapshot

From the repository root, the CPU suite used `PYTHONDONTWRITEBYTECODE=1 ~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q -p no:cacheprovider`. The recorded diff digest uses `git diff --cached --binary | sha256sum`. The rerun hash covers only the first N complete JSONL lines, including newlines, where N is in the [snapshot](2026-12-14_evidence.json). The local `runs/` and `.sim/` links depend on this checkout. A new clone can read the snapshot and the pinned upstream stream.

To reproduce the cell count on CPU with those two original distribution files, run the following with the project Python from the repository root. Only load trusted project pickle files.

```python
from pathlib import Path

import numpy as np

from wtw_isaaclab.envs.commands import CommandManager
from wtw_isaaclab.eval.config import RELEASE, evaluation_cfg
from wtw_isaaclab.eval.final_policy import PHYSICAL_GAITS, load_final_distribution

first = Path("runs/go1/2026-12-14/train/093259.552543")
port = load_final_distribution(first)["distribution"]
release = load_final_distribution(RELEASE)["distribution"]
manager = CommandManager(evaluation_cfg(RELEASE, "go1", 1000)[0], 1000)
for gait, index in PHYSICAL_GAITS.items():
    name = manager.category_names[index]
    grid = manager.curricula[index]
    key = f"grid_{name}"
    assert np.array_equal(grid.grid, port[key]) and np.array_equal(grid.grid, release[key])
    key = f"weights_{name}"
    grid.weights[:] = port[key]
    grid.rng.seed(index + 1)
    _, bins = grid.sample(1000)
    print(gait, np.count_nonzero(release[key][bins] == 0))
```

## Standards

The implementation uses explicit FL, FR, RL, RR ordering and XYZW quaternion math. The pure modules have simulator-free coverage. The [repo rules](../../AGENTS.md) make WTW's code authoritative, including its unusual reset semantics. I found no new discrepancy in the default PPO update or the six-substep actuator lag.

| Finding | Evidence and consequence | Recommended test or correction |
|---|---|---|
| A1 · Fidelity gap for optional gait overrides | [EnvCfg](../../wtw_isaaclab/config/wtw_cfg.py#L23) accepts `observe_gait_commands=False`. [The environment](../../wtw_isaaclab/envs/wtw_env.py#L196-L200) still advances targets unconditionally. [WTW](../../third_party/walk-these-ways/go1_gym/envs/base/legged_robot.py#L826-L833) guards this update. | Match the guard or reject the override before simulation. Compare clocks and contacts against WTW for both flag values. Defaults are unaffected. |
| A2 · Duplicated command logic, advisory | [Training](../../wtw_isaaclab/envs/commands.py#L134-L149) and [evaluation](../../wtw_isaaclab/eval/final_policy.py#L32-L47) separately round phases and zero small velocities. [Gait math](../../wtw_isaaclab/envs/gait.py#L50-L51) names the second and third offsets `fl, rr`, although they feed FR and RL. | Share the postprocessing function, improve names and compare exact seeded commands against WTW. Preserve today's default order. |
| A3 · Duplicated timing and sample masks, advisory | [Training](../../scripts/train.py#L86-L94) and [evaluation](../../scripts/evaluate.py#L46-L54) copy scene setup. [Tracking](../../wtw_isaaclab/eval/metrics.py#L28-L38) and [controls](../../wtw_isaaclab/eval/final_policy.py#L65-L81) maintain separate first-episode masks. | Centralize timing and episode bookkeeping. Test termination, timeout and the five-second boundary in both accumulators. |

## Spec

These findings address claims in the migration plan, the acceptance criteria and the training explainer. The first two affect the credibility of an acceptance verdict even if the policy itself is excellent.

| Finding | Evidence and consequence | Correction and verification |
|---|---|---|
| B1 · High · Final acceptance can pass an incomplete test | [§4](../ACCEPTANCE_METRICS.md#L68-L79) requires ≥25k updates, 1,000 environments per gait and 20 s. [CLI](../../scripts/evaluate.py#L114-L150) allows a one-step run, unrelated checkpoint directory or early checkpoint. [Scoring](../../wtw_isaaclab/eval/final_policy.py#L139-L150) accepted a synthetic one-environment, one-step, iteration-zero report with survival 1 in all gaits. Four simulation substeps cannot exhaust the six-step action delay. | Keep diagnostic results. Require an eligible protocol, matching policy/config hashes, verified update count, complete suites and both DR modes for release. Check that short or mismatched tests cannot produce a release pass. Fixed-command tests should also reject a requested duration beyond the configured timeout or extend the timeout. |
| B2 · High · Training and evaluation artifacts can disagree | Both 25k jobs record the same HEAD and byte-identical `wtw_cfg.yaml`, despite staged physics and learning changes. [Training](../../scripts/train.py#L20-L26) and [evaluation](../../wtw_isaaclab/eval/report.py#L10-L16) identify code by HEAD. [Runner](../../wtw_isaaclab/learn/runner.py#L127-L150) saves distributions every 500 iterations. [Final evaluation](../../wtw_isaaclab/eval/final_policy.py#L18-L24) takes the last. Model 24,999 used grid 24,500. Trot area had moved from 0.255329 to 0.255782 by 24,990. | Save the exact grid with the final weights, both JIT files, effective settings, source diff or tree digest, environment versions and a manifest. Test a nonmultiple of 500 and an interrupted save. The staged digest in this audit identifies the review tree only. |
| B3 · High · Resume can change the task | [Configuration](../../scripts/train.py#L45-L71) restores local YAML. Resuming the upstream release alone selected ±1 m/s² gravity on CPU versus ±2 in its `parameters.pkl`. [Restore](../../wtw_isaaclab/learn/runner.py#L194-L225) ignores saved grid coordinates. Doubling the velocity limits silently doubles the largest active trot centroid from 2.38 to 4.76 m/s. The latest-file path can also use a distribution newer than the model after interruption. | Require or restore the trusted release settings, validate categories and grid coordinates, and bound both numbered and latest loads by the recorded iteration. Test a 400 checkpoint with a 500 grid. Describe the fresh Adam states as a warm start. |
| B4 · High for nondefault runs · Incompatible robot or gait settings | [Robot selection](../../scripts/train.py#L60-L68) accepts Mini Cheetah with Go1 release parameters, replacing PD and joint signs and selecting a [missing actuator network](../../wtw_isaaclab/envs/wtw_env.py#L110-L113). With `gaitwise_curricula=False`, final sampling indexes past the single grid. With `pacing_offset=True`, hardcoded [labels](../../wtw_isaaclab/eval/final_policy.py#L14-L15) swap physical pace and bound. | Fail early on unsupported combinations. Test controller type, angle signs and physical phase pairs. No evidence these settings affected the two Go1 runs. |
| B5 · Medium · Deployment package incomplete | [Goal 4](../MIGRATION_PLAN.md#L15) promises unchanged loader use. The [upstream entry point](../../third_party/walk-these-ways/go1_gym_deploy/scripts/deploy_policy.py#L15-L23) opens `parameters.pkl["Cfg"]`. The port saves YAML. It also lacks flags [read by the agent](../../third_party/walk-these-ways/go1_gym_deploy/envs/lcm_agent.py#L156-L175) including `observe_vel` and `measure_heights`. | Test a complete offline metadata export against the upstream reader, or explicitly scope compatibility to the two TorchScript modules. On 16 synthetic histories of width 2,100, the trained Go1 JIT pair produced exactly the same 12 actions as the checkpoint model. No hardware test occurred. |
| B6 · Medium · Shared gravity limits inference | [Evaluation](../../scripts/evaluate.py#L144-L154) uses one scene in fixed gait order. [Gravity](../../wtw_isaaclab/envs/wtw_env.py#L258-L278) is global, changes every 401 steps and has a [startup discrepancy](../../wtw_isaaclab/envs/wtw_env.py#L145-L148). The 1,000 robots share a few gravity draws. Only the first gait sees startup. | Keep the WTW training quirk. Use paired, logged disturbance schedules and fresh scenes or balanced gait order for evaluation. Report variability between independent runs. |
| B7 · Lower · Unfulfilled documentation and diagnostics | The [history opt-in](../WTW_TRAINING_EXPLAINED.md#L222) is absent, though the default matches WTW. [§6](../ACCEPTANCE_METRICS.md#L105) asks for CPU curriculum time share. Logs give overall throughput only. The [explainer](../WTW_TRAINING_EXPLAINED.md#L357) conflates training and test adaptation loss, and calls actions unclipped at line 198. | Defer or implement the optional flag, profile curriculum time separately, and clarify that `adaptation_loss` covers the training split and observations use clipped actions. |
| B8 · Lower · Unclaimed GPU jobs can survive a stopped server | [Bridge](../../tools/gpu_bridge.py#L478-L499) withdraws unclaimed jobs on queue timeout. Its lost-heartbeat path returns 3 without withdrawing a pending file. A restarted server could run the old request after a retry. | Simulate a lost heartbeat and restart in a unit test. Withdraw only unclaimed requests or explicitly report that they remain pending. |

No unrelated expansion of the simulation scope was apparent. **Review totals** are three standards findings, including two advisory items, and eight specification and operational findings. A1 is the clearest fidelity violation. B1 is the greatest risk to a release decision.
