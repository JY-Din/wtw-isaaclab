# Triage of Codex's independent review (2026-12-14)

Report: [independent review](2026-12-14_independent_review.md), with its [evidence snapshot](2026-12-14_evidence.json). Claude checked each claim against the code, the run artifacts and the paper before accepting it. Nothing was rejected. Five items are adopted in reduced form. Fixes go to Codex as slices S5c, S5d, S5e and R1 (briefs in `docs/codex_briefs/`).

## What Claude verified

- **The released WTW run does ship its curriculum.** `third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/curriculum/distribution.pkl` holds 100 records, iterations 0 to 49,500, on the same grids as ours. ACCEPTANCE §4 and NOTE-S5c said it saved none. That was wrong.
- **383 of 4,000 reference draws were outside WTW's own distribution.** Replaying the §4 command draws from our first run's grid (iteration 24,500) gives 98 pronk, 98 trot, 90 bound and 97 pace draws from cells with zero weight in WTW's grid at 49,500. WTW's active cells are almost a subset of ours (two cells in each of two gaits are WTW-only), so WTW's grid is a fair common test for all three policies.
- **The paper citations were wrong.** Read from the arXiv PDF (2212.03238): the flat-ground per-gait values we quote (0.92 / 0.85 / 0.83 / 0.88 and so on) are in appendix **Table 5**. Table 4 is the platform-terrain study; its flat values, in parentheses, are different (0.95 / 0.94 / 0.91 / 0.88). Table 3 is power consumption. The curriculum parameters are Table 8; Table 7 is the PPO hyperparameters. The paper's survival is the mean fraction of a 10 s episode survived. Ours is the fraction of robots that survive a full 20 s, which is stricter.
- **The 2,000-iteration contact-force check flips with the scoring rule.** Rerun `014819.707073`: −8.99684 in the logged row at 2,000 (passes ≥ −9.0) and −9.12515 as the mean of the 11 rows from 1,950 to 2,050 (fails). ACCEPTANCE §3 names the iteration. `.sim/scratch/s5_checks.py` used the window.
- **Both 25k runs record the same commit and a byte-identical `wtw_cfg.yaml`**, although the rerun runs different (uncommitted) code. `run_info.json` identifies code by `HEAD` only.
- **The final policy is paired with an older grid.** The runner dumps the curriculum when `it % 500 == 0`. The last model is iteration 24,999, and `load_final_distribution` takes the last record, 24,500.
- **Per-gait survival under training DR rests on three gravity draws.** Gravity is global and changes every 401 steps, so each 1,000-step gait rollout sees three vectors shared by all 1,000 robots. The draws come from the global RNG, whose state depends on how many robots fell, so two policies do not see the same gravity.
- **By reading the code:** A1 (WTW guards `_step_contact_targets` with `observe_gait_commands`, `legged_robot.py:827`; ours never reads the flag), A2, A3, B1, B3, B4, B5 (`deploy_policy.py:19–23` opens `parameters.pkl["Cfg"]`; `lcm_agent.py` reads `env.observe_vel`, `observe_only_lin_vel` and `observe_yaw` without a default), B7 and B8 (`cmd_run` returns 3 on a lost heartbeat without withdrawing its request).
- The unit suite passes as the review states (174 tests, 5.5 s).

Not verified: the review's rescoring of the first run's reports (25/27 flat, 1/4 randomized). It agrees with NOTE-S5c's table (two flat failures: pace `r_vxy` 0.767, bound survival 0.979).

## Verdicts

### Limits on the evidence

| item | verdict | action |
|---|---|---|
| L1 WTW's curriculum exists | accept | S5c: `--distribution` selects the grid source; the released policy runs `--final` on its own grid. Every policy is evaluated on WTW's 49,500 grid and on its own. Docs corrected |
| L2 paper tables and survival definition | accept | docs and report strings corrected; §4 is labelled "project criteria informed by the paper" |
| L3 the angular-speed cap is a contributor, not a proven cause | accept | NOTE-S5c and the plan reworded. The rerun changed three things at once. An ablation with only the cap varied costs one more 25k run and is not planned unless the gap persists |

### Recommended plan

| step | verdict | note |
|---|---|---|
| 1 freeze scoring, keep S5 artifacts, tested tools, explicit `--max_iterations 25000` | accept | ACCEPTANCE "Scoring rules" (criteria v2, frozen before the rerun's final results exist); S5e moves the curve scorer into the package |
| 2 score the rerun before tuning; keep score versions apart | accept, reduced | reports carry a criteria version and the doc keeps a changelog. No code that scores the old thresholds: the v1 verdicts are already on record |
| 3 same commands for all policies, three seeded schedules, paired gravity | accept | S5c (B6) |
| 4 Mini Cheetah before more Go1 replication; guards first; define "falling" | accept, reduced | guards land first (S5d). The run stays at 25k iterations as planned, not 15k: §5's milestones are read at 10k and 15k on the way, and the full run gives a usable policy |
| 5 close the release; two more Go1 seeds for a repeatability claim | accept; seeds optional | the extra seeds cost ≈ 20 GPU-hours or more and are your decision. Without them the claim is "one qualifying run" |

### Findings

| finding | verdict | slice | note |
|---|---|---|---|
| A1 gait update ignores `observe_gait_commands` | accept: match WTW's guard, golden test for both values | S5c | defaults unaffected |
| A2 duplicated command postprocessing, misnamed offsets | accept | S5c | |
| A3 duplicated scene setup and first-episode masks | accept; split | S5c masks and boundary tests; S5e scene helper | the helper touches training and evaluation scripts, so it waits until both slices are in |
| B1 final acceptance can pass an incomplete test | accept | S5c | reports state whether the protocol was acceptance-eligible, with reasons |
| B2 training and evaluation artifacts can disagree | accept, reduced | S5d, S5e | final grid saved with the final model; atomic checkpoint writes; commit + diff digest + `source.diff` + package versions. No manifest: evaluation checks that the TorchScript pair reproduces `ac_weights_last.pt` and finds the iteration from the checkpoint files, which also works for the two existing runs |
| B3 resume can change the task | accept | S5d | |
| B4 incompatible robot or gait settings | accept: fail before Kit starts | S5d (robot, controller), S5c (gait settings in evaluation) | |
| B5 deployment package incomplete | accept: export `parameters.pkl`, test against the upstream reader | S5d | plan goal 4 promises unchanged loader use; the fix is small |
| B6 shared gravity limits inference | accept | S5c | evaluation-only gravity trace, identical across policies and logged; three seeds for the DR verdict |
| B7 documentation | accept | Claude (docs) | the history-reset flag is dropped from the explainer, not implemented. The curriculum's CPU share is measured once in S7 |
| B8 unclaimed runner jobs survive a stopped server | accept | R1 | same file as the planned parallel-slot work |

## Claude's additions

- **Resume-continuity diagnostic.** The review asks why late-training penalty sums differ so much (joint limits −0.5 here against −52 in WTW at 20k). A direct test needs no new code: resume WTW's released checkpoint in our environment for a few hundred iterations and compare the first logged reward terms with WTW's last rows. If our simulator reports about −50 for WTW's own policy, the difference is learned behaviour. If it reports about −0.5, our joint-limit or collision accounting differs from IsaacGym's and that is a parity bug.
- **Lesson for S6.** The review's sequencing criticism is fair: S5's evaluator and thresholds changed after the first policy existed. The Mini Cheetah run starts only after its guards, scoring rule and evaluator are frozen.
