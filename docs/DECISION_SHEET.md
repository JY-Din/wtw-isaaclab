# Decision sheet (2026-12-29)

Asked for by the owner on 2026-12-29. Corrected the same day at 10:40: D1 first said the test had shown the cause; the review chat's reading found that one of the test's validity checks had failed. Six decisions wait. Each has the facts, the choices and the main chat's
recommendation; nothing here is decided until the owner answers. One line is enough, for example
"all as recommended" or "D1 b then d, D2 a, D3 b, D4 yes, D5 a, D6 yes".
The record behind each item: `README.md` (status), `docs/SESSIONS.md` §4, `docs/ISSUES_LOG.md`
(RISK-15, ISSUE-017, NOTE-S5e, NOTE-S5h, NOTE-X1, NOTE-G8, NOTE-G9), `docs/MIGRATION_PLAN.md` §13.

## D1. Training that does not end settled (RISK-15): what next?

- Facts. Go2 seed 2 ended with a share of the robots held at the action limit. No fault was found in the port.
  The test of 2026-12-28 on a frozen checkpoint measured this: with the last action of the old episode zeroed at a
  reset, the held share after a reset is zero, against 28% (after a fall) and 3.5% (after a timeout). WTW's reset
  rule (and the port's) leaves that action in the first observation of the new episode.
- The catch. One validity check that was fixed before the test failed: one patched rollout differs from the
  unchanged one in six of 1.4 million action values, in robots that were never reset. By the rule fixed beforehand
  the result is then not read. The review chat infers, without having shown it, that robots influence each other
  at the rounding level through the shared GPU physics, so the check asked for more than the simulator gives.
- Not tested: what clearing the action does to a training run. Not known: what first puts a walking robot into
  the state.
- Choices. (a) Leave it and document it. (b) One control rollout to show whether the small difference comes from
  the simulator, with the corrected check written first; then the test is read. (c) Accept the reading as it
  stands, with the failed check stated. (d) After (b) or (c): add a switch that clears the last action at a reset,
  off by default like the history switch, and train on from seed 2's checkpoint 15,600 for 800 iterations with and
  without it. A full run with it would need a new word.
- Recommendation: **(b)**, then **(d)** if the reading holds.
- Cost: (b) a small change to the scratch diagnostic through Codex and about 3 minutes of GPU. (d) one small code
  change through Codex with tests, then about one hour of GPU.

## D2. How the Go2 result is worded from two training runs

- Facts. Seed 1: learning curves 16 of 16, fixed commands 23 of 23, randomized survival 4 of 4, comparison with the
  released policy 25 of 27 (body-height response 68% and 66% of the released policy's; 70% is required). Seed 2: every
  row passes (91% and 83%), and its training ended unsettled (D1). Criteria v4 say nothing about two seeds, and a
  rule written now is written after the results.
- Choices. (a) Report both runs side by side with no combined verdict: "Go2 trains in the port; one of two seeds
  passes every row, the other misses the two body-height rows by 2 and 4 points." (b) Write a two-seed rule now and
  apply it to these runs, saying it is post hoc. (c) Run a third seed under a rule written first (9.5 h of GPU).
- Recommendation: **(a)** now. Decide on (c) after D1, because a third run can end unsettled as well and then
  answers less.
- Cost: none.

## D3. The Go1 seed that did not learn

- Facts. Every full Go1 run that passes is seed 1. The full run with seed 2 (2026-12-25) did not learn: its mean
  actions left the clip range near iteration 400 and stayed out. Of five seeds run to 1,060 iterations, four are
  inside the tracking bands at 1,000. Seed 2 learns when the history is cleared at a reset. Ruled out: the code
  changes since 2026-12-17, the seed handling, the update rule. IsaacGym's own failure rate is unknown.
- Choices. (a) Document it as a known property with a working rule: run the curve check at iteration 1,000 and
  start again with another seed if it fails. (b) As (a), plus one Go1 run of 1,060 iterations with seed 2 and D1's
  switch, to see whether the same carried-over action is involved (25 minutes of GPU). (c) Five more short seeds
  to put a number on the rate (about 2 h of GPU).
- Recommendation: **(b)** if D1 reaches its switch (d), otherwise (a).

## D4. Criteria v5 for the standing test (ISSUE-017)

- Facts. Criteria v4 require the Go2's base to stay above 0.25 m in the standing test. That is Go1's number, copied
  without a measurement. The Go2 is heavier and uses the same actuator network: it dips to 0.245 m and settles at
  0.260 to 0.268 m. Everything else in that section is met, and the tests already check the measured numbers.
- Proposed v5. Standing tests start from the default joint pose. Go2: lowest height above 0.23 m, settled height
  0.250 to 0.278 m. Go1 and Mini Cheetah keep 0.25 m and 0.22 m and gain bands for the settled height. The change
  is stated as made after the result, with this reason. The same version carries D2's wording and D6's label.
- Timing. Both Go2 runs are scored under v4 and their reports keep that label, so moving the version no longer
  puts an acceptance report at risk. A later Go2 scoring under v5 needs the two reference reports measured again
  (two short GPU jobs).
- Choices: yes, or no (the record then stays "height clause not met under v4's wording").
- Recommendation: **yes**.
- Cost: an edit of `docs/ACCEPTANCE_METRICS.md` and a one-constant code change through Codex.

## D5. Go1's `marginal` learning-curve verdict

- Facts. 15 of 16 curve checks pass. One is marginal: the contact-force term at iteration 2,000 is -8.997 on the
  logged row (the band is -9.0 or above, so it passes by 0.003) and -9.125 on the mean of the rows around it, and
  the rule calls a disagreement of the two marginal. Training is deterministic for a seed, so this is fixed for
  seed 1. The final policy passes 27 of 27 checks and survival in all four gaits.
- Choices. (a) Accept it as measured: Go1 is recorded as "final policy passes; learning curves marginal, 1 of 16",
  with no threshold change. (b) Change the band, post hoc. (c) Score a full run of another seed (7.6 h of GPU).
- Recommendation: **(a)**.

## D6. How a run with a deviation switch is labelled when it is scored

- Facts. The Go1 run with the history switch (2026-12-25) passes 27 of 27 and survives randomization at 0.994 to
  0.997; it was recorded as a diagnostic. D1 would add a second such switch.
- Proposal. A run with any deviation switch on is scored by the same frozen rules. Its report carries the role
  `diagnostic` and the label "WTW + <switch>", and it is shown beside the verdict of the run with WTW's behaviour,
  never in its place. Making a switch the default would be a separate decision.
- Recommendation: **yes**.

## Smaller points for the online repository

- License. The repository has no top-level license file. WTW is under the MIT license, and the copied assets keep
  their own licenses in `wtw_isaaclab/assets/data/LICENSES/`. Recommendation: MIT for this code, with a notice that
  names the upstream projects. The choice is the owner's.
- Evidence files. The reports under `runs/` are not in git. Recommendation: at release, copy the small JSON
  reports that the docs cite into `docs/evidence/`, so the online repository carries what its claims rest on.
