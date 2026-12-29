# Replication audit, merged result and plan (2026-12-23)

Inputs: `2026-12-23_claude_replication.md` (findings C-01 to C-08, plan P-1 to P-10) and `2026-12-23_gpt-6.3-astra_replication.md` (findings R-01 to R-10, plan D1–D3, F1–F2, X1–X2, E1–E2). The two were written separately. Codex was not given Claude's text and was told not to read the Go2 fork. Claude spot-checked three of Codex's claims against the stored reports and logs before adopting them (pace survival counts, the earlier excursions, the output of the feedback probe).

## Answer to the owner's question

**Capability: replicated. Training: replicated until a training instability, whose timing and aftermath differ from WTW's run.** Update of the same day, after the plan's first GPU steps (section "Results of the first steps" below): the mechanism of the instability is established on frozen checkpoints. It is a loop of falls through the observation history that WTW keeps across episode resets, it acts in WTW's released policy too, and the logged collapse is mostly the log's reduction. Why it starts at 7,140 in WTW's run and at 21,310 and 23,850 in ours is still not established. The same evening a switch that clears the history at an episode reset was added (off by default) and tried: from the shifted checkpoint, training with it on returns to healthy levels within about 110 iterations (section "Done on the owner's yes" below).

| Level | Merged verdict |
|---|---|
| Simulator and interface | Replicated. WTW's released policy passes 23 of 23 fixed-command checks in our simulator. That cannot validate single contact impulses or behaviour under training noise |
| Learning to about iteration 7,000 | Replicated term by term from 3,000 on, mostly within 5%. A transient lag near 2,000 in the contact-schedule term gives the one `marginal` row |
| Learning after 7,300 | Not comparable row by row: WTW's run has left the healthy regime, ours has not until 23,850 |
| The instability | The same order of symptoms on both sides. Onset 7,140–7,710 in WTW's run, 21,310–21,840 and 23,850–23,920 in ours. Both of our runs had earlier excursions that recovered. After ours the actor and critic nearly stop changing; WTW's log does not show that |
| Final policy | Passes all §4 checks. Against WTW's released policy on WTW's grid: better planar and yaw tracking in every gait; lower randomized pace survival in all three paired scenes (0.967 against 0.989); lower settled speed at a commanded 3.5 m/s trot (2.98 against 3.25 m/s). WTW's policy trained twice as long, and ours is the post-shift one |
| Mini Cheetah | Trains and passes §5 under criteria v3, which was revised after the run was known. No WTW reference exists |

Limits that apply to every row: one seed per configuration, no IsaacGym on this machine, no intermediate WTW checkpoints, no real robot.

## Results of the first steps (2026-12-23, afternoon)

Details and every number: `docs/ISSUES_LOG.md`, NOTE-A4 (mechanism) and ISSUE-017 (Go2 standing tests).

| Step | Result |
|---|---|
| Simulator suite on the changed code | First run 77 passed, 4 failed: the four Go2 standing tests. Cause: the tests started from WTW's randomized reset pose and used Go1's numbers (ISSUE-017). Codex slice G2b changed the three tests; the suite then passed, 81 of 81 |
| Go2 smoke test and released-policy parity (§7.2) | Both pass on the first run; parity 23 of 23 checks |
| Frozen checkpoints 23,600 against 24,000 (M-03, M-05, M-06) | Reward per step unchanged across the shift. Falls rise from 729 to 5,689, only in episodes that follow another episode, evenly over gaits and speeds |
| The same with the observation history cleared at each episode reset (Codex slice A3c) | Falls at 24,000 return to 758 and the log-style `rew_total` from 0.42 to 4.70. After a fall, 939 of 1,000 next episodes fall when the history is kept, 102 when it is cleared. This confirms M-05's hypothesis in the simulator, in the form "the history that spans the reset" |
| Controls on WTW's final grid | Checkpoint 20,000: no loop. Final checkpoint 24,999: the loop (2,703 falls kept, 265 cleared, mean actions). WTW's released policy: the same trait, weaker (after a fall 366 of 1,000 next episodes fall, 36 with the history cleared) |
| Fixed-command suites at 23,600 and 24,000 (M-09) | Both pass 23 of 23 with survival 1.000 |
| Replays of training from 23,600, 600 iterations, seeds 1 and 2 (M-12's limits apply) | No shift up to 24,200 in either; the original run shifted at 23,850. The control replay from 20,000 looks the same |
| Cost of A3a's keys | Not measurable: 1.00 to 1.05 s per iteration against 1.08 s without them |

What this changes in the table above: the row "The instability" now has a mechanism for our run, and M-06 explains its size in the log. What it does not change: the onset timing (M-03) is unexplained, and the final-policy differences (M-09) are not explained by the loop, because the evaluations start every robot with an empty history and end at the first fall.

## Findings, merged

| Id | Finding | Sources | Status | Follow-up |
|---|---|---|---|---|
| M-01 | Released policy transfers; joint order, observation layout, action path and lag are right | R-09, C verdict table | Accepted | Keep the regression suite |
| M-02 | In WTW's healthy phase (to about 7,000) our reward terms match WTW's log; ours then holds those levels for 16,000 more iterations, as the Go2 fork's IsaacGym run does for 20,000 | C-01, C-04, R-01 | Accepted | None |
| M-03 | The late shift has the same order of symptoms in WTW's run and ours; onset differs by 14,000–16,500 iterations; earlier excursions recovered (ours first: joint term −8.93 at 15,400–15,490; ours fresh: −2.65 at 15,900–15,990) | C-02, R-01 | Accepted as measured. Cause of the onset difference open: run-to-run variation, physics and optimizer dynamics are all still possible | A3b run, replay, seeds |
| M-04 | After our shift, actor and critic move 4–8 times less per 400 iterations while the estimator keeps moving; the surrogate loss goes to about zero. WTW's surrogate stays near −0.012 | C-03, R-05 | Accepted as measured. That the learning rate fell is an inference: it is not logged | A3a keys |
| M-05 | A CPU probe on synthetic histories: checkpoints from 22,800 on (and WTW's last) can hold clipped actions through the action history, with the estimator's latent far outside its training range (up to 37 against a target range of about −1 to 5). Checkpoints at 16,000 and 20,000 cannot | R-05 | Accepted as a hypothesis for the mechanism. It is a stress test with no simulator, and says nothing about how often such inputs occur | A3a keys (raw mean, latent, clipped share), A3b run |
| M-06 | A logged row is an unweighted mean over steps of the mean over environments that reset then; on steps without a reset the previous value is stored again. Falls are overweighted and their share cannot be recovered. The log has no learning rate, KL, episode length or fall count | C-05, R-02 | Accepted | A3a adds all-step and fresh-reset statistics beside the old keys |
| M-07 | Shared quirk: after a timeout the timeout mask stays set on reset-free steps, so PPO adds the bootstrap value again until the next reset. It is WTW's behaviour and is reproduced | R-02 | Accepted. No change | A3a counts how often it happens |
| M-08 | The `marginal` row: contact-schedule term at 2,000 is −9.0 (band ≥ −9.0); 15–25% behind both IsaacGym logs near 2,000, equal by 3,000 | C-06, R-04 | Accepted. No code change without a cause | Seeds; early-checkpoint comparison later |
| M-09 | Final-policy differences from the released policy: pace survival under randomization, top trot speed, larger height and pitch responses. Contact scores are equal within 0.01, not uniformly better as NOTE-S5f reads | R-03 | Accepted | A3b evaluates the pre-shift checkpoint on the same suites |
| M-10 | Our curriculum ends broader than WTW's (trot area 0.239 against 0.198; 6–13% of our sampling mass lies outside WTW's support). Area is not competence | R-07, C-04 | Accepted as description | None |
| M-11 | Physics: no demonstrated mismatch in reward scale, order, clock, lag or PPO. Open candidates: ground representation (plane against triangle mesh), which force component the contact reward sees, joint-limit enforcement, inertia after payload. 37.5% of resets start with a calf beyond its limit, in WTW and in the port; how each engine corrects that is unknown. Collision penalty is 15–50% above WTW's in the healthy phase | R-08, C-07 | Accepted as candidates. A fidelity change needs an observed mismatch first | Probes after A3b |
| M-12 | The two 200-iteration resumes (NOTE-S5g) restart optimizers, learning rate, episodes and histories, and they train. They cannot attribute anything to the simulator | R-06, C-03 | Accepted. Replaces NOTE-S5g's reading | Frozen rollouts instead (A3b) |
| M-13 | The Go2 fork's IsaacGym run shows no shift in 20,000 iterations with the same training code | C-02 | Accepted with its limit: another robot, 6,800 environments | None |
| M-14 | §3 bands from 10,000 on were derived from the post-shift part of WTW's log; they are easy for a healthy run. Our end-window rows are post-shift | C-04, R-01 | Accepted. No threshold changes now (scoring rules) | A3a adds report-only regime flags; a criteria proposal later |
| M-15 | Mini Cheetah's learning check was revised after the run; no prospective confirmation | R-10 | Accepted | Another seed, owner's decision |

Where the audits differ:

- **Wording of the verdict.** Claude wrote "mostly yes", Codex "yes for capability, only partly for training". The table above is the merged form.
- **Is WTW's shift the same event as ours?** Claude: same sequence of symptoms. Codex: the optimizer response differs, so do not assume the same mechanism. Merged: same symptoms in the same order; the mechanism is open on both sides.
- **First experiment.** Both chose the same one: frozen checkpoints 23,600 and 24,000 of our fresh run, no PPO updates.

## Plan

### Now, by Codex, CPU only, no change to training behaviour

Status 2026-12-23: both slices are applied and reviewed (477 unit tests pass, stored verdicts unchanged; the simulator suite passes 81 of 81 after slice G2b); details in `docs/ISSUES_LOG.md`, NOTE-A3. Two more slices were added the same day: G2b (the three stance tests, ISSUE-017) and A3c (`--history clear` and per-environment fall statistics in the frozen-checkpoint tool, NOTE-A4; 488 unit tests pass).

| Slice | Content | Done when |
|---|---|---|
| A3a | Training-health keys in the log (learning rate; KL mean and maximum; raw action mean and estimator latent extremes; share of clipped actions; action standard deviation; per-step reward over all environments; episode length; falls and timeouts; reset-group and stale-bootstrap counts). Report-only regime flags in the curve report. Fix the `_finite_check` crash on JSON `null` | Unit tests pass; a test shows weights and legacy log rows are bit-identical with the keys on and off; Go1 and Mini Cheetah curve verdicts unchanged |
| A3b | Frozen-checkpoint rollout: load any numbered checkpoint; roll two or more checkpoints out under training conditions without updates, with sampled and mean actions; report all-step rates, equal-episode means and the legacy reduction on the same transitions, by gait and command; `scripts/evaluate.py --checkpoint` for the fixed suites | Unit tests for the reductions and checkpoint selection; simulator test written for the GPU |

### When the GPU is free (minutes each; through the runner; never while the other project's work runs)

Status 2026-12-23: run from 12:34 on, after the other project had been idle for an hour (lists `.sim/queue/jobs_20261223.txt` and `jobs_20261223b.txt`, progress in `.sim/queue/status.txt`). Results are in the section "Results of the first steps" above.

1. Full simulator test suite on the changed code, including the Go2 tests still owed.
2. A3b's comparison of checkpoints 23,600 and 24,000 (and 24,999, 20,000, WTW's last as controls); the fixed suites on 23,600 against 24,999.
3. Replay: resume from 23,600 for 600 iterations with A3a's keys, two seeds, and from 20,000 as a control (about 20 minutes each).

### Needs the owner's go-ahead (GPU hours)

- A second seed of the 25,000-iteration Go1 run with A3a's keys (about 7.5 h alone). It answers M-03 and M-08 better than anything else available here. Codex proposes two more seeds and one extension to 50,000 (about 22 h).
- The Go2 run of MIGRATION_PLAN §13 (20,000 iterations).

### Done on the owner's yes, 2026-12-23 evening: the history switch (Codex slice X1a, ISSUES_LOG NOTE-X1)

- `env.reset_history_on_episode_reset`, off by default, clears an environment's observation history when its episode ends. Off is identical to the code before (a 30-iteration replay matches in all 115 logged keys); 503 unit tests and 83 simulator tests pass.
- Two 600-iteration replays from 23,600 with the switch on are as healthy as the two with it off (4.2 and 4.7 falls per iteration against 5.7 and 6.5).
- Added: one replay each from the shifted checkpoint 24,000. Switch off: the loop persists and grows (42 falls per iteration, 9.6% of actions clipped, learning rate at its floor of 1.0e-5). Switch on: healthy within about 110 iterations (4.3 falls per iteration, learning rate 7.4e-5).
- Frozen rollouts of the last checkpoints: the switch prevents the loop; it does not remove the policy's response to a history that contains a fall (after a fall 22% to 30% of next episodes fall when the history is kept, in every replay policy, against 12% at 23,600). From 24,000 it reduced that response from 94% to 29% while the control stayed at 72%.

### Queued on the owner's instruction of 2026-12-25 ("start the training if the GPU is idle, queue them and run them until our plan finished")

One job at a time through `.sim/queue/run_plan.py`; a job starts once the GPU has had no compute process for five minutes. Progress: `.sim/queue/status.txt`.

1. The full 25,000-iteration Go1 run with the history switch on (2026-12-25, 01:38 to 09:42, exit 0; the late shift did not occur: logged `rew_total` 4.40 over iterations 24,000 to 24,990 against 2.16 in the run of 2026-12-17, falls 2.7 per iteration; clipping episodes occurred and ended by themselves, ISSUES_LOG NOTE-X1 "Result of the full run"; its fixed-command suites pass 23 of 23, its final policy 27 of 27, survival under training randomization 0.994 to 0.997 in all four gaits, as diagnostics), then its fixed-command suites, final-policy evaluation (flat and with training randomization) and frozen rollouts of the checkpoints 23,600, 24,000 and last. Before the run is scored for acceptance, the criteria must say how a run that deviates from WTW is labelled (the scorer does not know the switch); until then its reports are diagnostics.
2. The Go2 short run (MIGRATION_PLAN §13, G4): 6,800 envs, 1,060 iterations, for memory, speed and the curve rows at 100 and 1000.
3. A second seed of the 25,000-iteration Go1 run with WTW's behaviour and the health keys (seed 2), for the run-to-run spread of the onset (M-03, M-08).
4. The Go2 full run (G5, 20,000 iterations with the release's parameters). The Go2 final-policy scorer (slice G3b) was frozen on 2026-12-25 (ISSUES_LOG NOTE-G2). A gate script appends this run after the short run, if the short run ended cleanly, its early curve rows did not fail and the run fits the runner's time limit.

A watcher (`.sim/queue/followups.py`) appends the evaluations of runs 3 and 4 when each ends: the fixed-command suites and the final-policy evaluation, for the Go2 run against the released policy's reference reports (ACCEPTANCE §7.4) and on its own grid. The curve checks run on the CPU afterwards.

### Still the owner's decision

- Criteria v5 for the standing gates (ISSUE-017).
- How a run with the history switch on is labelled when it is scored.

### Deferred until evidence asks for them

- Fidelity changes (Codex F1, F2): matched ground mesh, force component, inertia, joint-limit handling. Each needs an observed mismatch and a regression test first.
- Extensions beyond WTW, off by default (Codex X1, X2; Claude P-6, P-7): live-only timeout bootstraps, bounded estimator latent, a learning-rate guard, export of the pre-shift checkpoint. (Episode-local history is done, see above.)
- Evaluation breadth (Codex E2) and a criteria proposal (Claude P-8): paired common-grid matrices, switch and recovery suites, per-phase curve comparisons.
