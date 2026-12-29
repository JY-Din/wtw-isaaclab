# Replication audit (Claude), 2026-12-23

Question from the owner: "Have we successfully replicate what the WTW repo can achieve in their training? If not, what are the causes?"

This is one of two audits written separately. The other is Codex's (`2026-12-23_gpt-6.3-astra_replication.md`, brief `docs/codex_briefs/A2_replication_audit.md`); it was not given this text. The merged plan is in `2026-12-23_replication_triage.md`.

Method: only data already on disk was used (training logs, saved checkpoints, scored reports, code on both sides). No simulation ran. Every number below comes from the scripts in the appendix. "Mean ±100" is the mean of the logged rows within 100 iterations of the stated one.

Logs compared:

| Short name | What | Path |
|---|---|---|
| WTW Go1 | WTW's released Go1 run, IsaacGym, 4,000 envs, 49,810 iterations logged | `third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545` |
| Go2 fork | The Go2 fork's released run, IsaacGym, the same training code, 6,800 envs, 20,000 iterations | decoded as data, `.sim/scratch/go2_release_metrics.jsonl` (NOTE-G1) |
| ours fresh | Our Go1 acceptance run, fixed code, 4,000 envs, seed 1, 25,000 iterations | `runs/go1/2026-12-17/train/161725.469534` |
| ours first | Our first Go1 run, code before the first audit's fixes | `runs/go1/2026-12-14/train/093259.552543` |
| ours MC | Our Mini Cheetah run, 25,000 iterations | `runs/mini_cheetah/2026-12-18/train/040843.006444` |

## Answer in short

**Mostly yes.** The simulator, the learning process in its healthy phase and the final policy all match WTW within the evidence we can gather here. **One thing is not replicated: the timing and the aftermath of a training instability** that WTW's own Go1 run also has. One early row is marginal.

- WTW's released policy walks in our simulator and passes all 23 parity checks.
- From iteration 3,000 until WTW's run destabilizes at about 7,300, our Go1 training matches WTW's log term by term, mostly within 5% (table in C-01).
- Our trained policy scores at or above WTW's released policy on WTW's own command grid.
- Both WTW's run and ours leave the healthy regime in the same sequence of events (C-02). WTW's does so at iteration 7,300, ours at 21,500 and 23,800. The Go2 fork's IsaacGym run and our Mini Cheetah run never do. The onset time looks run-dependent, not a property of either simulator, but two IsaacGym logs and three runs of ours cannot prove that.
- After our shift the PPO learning rate collapses and the policy stops changing (C-03). WTW's log does not show that. This is the clearest measured difference between the two, and its cause is not known.
- Limits of the evidence: one seed per configuration, no IsaacGym on this machine, no real robot.

## Verdict by level

| Level | Verdict | Evidence | What it cannot show |
|---|---|---|---|
| Environment: WTW's released Go1 policy in our simulator (ACCEPTANCE §2) | Replicated | 23 of 23 checks pass, `runs/eval/pretrained_wtw_20261217-111547.json` | Fixed commands on flat ground only; no pushes, no training randomization in the tracking rows |
| Learning, iterations 0–3,000 | Close; one transient lag | Total reward at 2,000: 2.45 against 2.83; equal or ahead at 1,000 and 3,000 (C-06) | Whether the lag is seed variation |
| Learning, iterations 3,000–7,300 (WTW's healthy phase) | Replicated | Term-by-term table in C-01 | One seed on each side |
| Learning after 7,300 | Not comparable row by row | WTW's run is past its shift, ours is not until 23,800 (C-02, C-04) | Which of the two is "typical" of the method |
| Instability (the "late shift") | Same event, different onset and aftermath | C-02, C-03 | The cause of the onset difference |
| Scored curves (ACCEPTANCE §3) | `marginal`: 15 pass, 1 marginal | `runs/eval/curves_go1_20261217-185349.json` | Several late rows compare different regimes (C-04) |
| Final policy (ACCEPTANCE §4) | Replicated | 27 of 27 flat checks, 4 of 4 survival checks under randomization; on WTW's grid trot `r_vxy` 0.916 against 0.902 (NOTE-S5f) | Our final policy is from after our shift (C-03); the policy from before it was never evaluated |
| Mini Cheetah (§5) | Trains and passes under criteria v3 | `runs/eval/mini_cheetah_s6_20261221.json` | No WTW reference run exists for it |

## Findings

### C-01 [high] In the healthy phase our Go1 training matches WTW's log term by term

**Evidence.** Mean ±100 of the logged episode sums:

| Term | WTW Go1, 5,000 | ours fresh, 5,000 | WTW Go1, 7,000 | ours fresh, 7,000 | Go2 fork, 7,000 |
|---|---|---|---|---|---|
| `rew_total` | 3.97 | 4.08 | 4.25 | 4.32 | 4.07 |
| `rew_tracking_lin_vel` | 13.11 | 13.27 | 13.43 | 13.53 | 13.45 |
| `rew_tracking_ang_vel` | 5.12 | 5.26 | 5.31 | 5.32 | 5.40 |
| `rew_tracking_contacts_shaped_force` | −5.84 | −5.88 | −5.05 | −5.26 | −6.29 |
| `rew_tracking_contacts_shaped_vel` | −2.69 | −2.76 | −2.95 | −2.93 | −3.46 |
| `rew_raibert_heuristic` | −3.74 | −3.69 | −3.63 | −3.77 | −3.98 |
| `rew_feet_clearance_cmd_linear` | −6.51 | −7.02 | −5.82 | −6.05 | −4.86 |
| `rew_collision` | −1.03 | −1.31 | −0.77 | −1.17 | −1.11 |
| `rew_dof_pos_limits` | −0.46 | −0.41 | −0.43 | −0.43 | −0.48 |
| `rew_torques` | −0.97 | −0.92 | −0.92 | −0.95 | −2.62 |
| `rew_action_rate` | −3.12 | −3.07 | −3.11 | −3.18 | −4.02 |
| `command_area_trot` | 0.077 | 0.086 | 0.116 | 0.121 | 0.194 |
| `adaptation_loss` | 0.861 | 0.886 | 0.946 | 0.995 | 0.928 |

Our run then stays at these levels for another 16,000 iterations (at 20,000: total 4.09, linear tracking 13.40, joint limits −0.45, collision −1.39). The Go2 fork's IsaacGym run does the same (19,000–19,990: total 4.13, linear tracking 13.46, joint limits −0.55, collision −1.11).

**Reading.** The port reproduces the reward levels WTW's training reaches, including the penalty terms that an accounting error would move first. The only term outside about 8% is collision (C-07).

### C-02 [high] The "late shift" is the same event in WTW's run and in ours; only its onset differs

**Evidence.** Means over 200 iterations around each shift. "sat" is the share of logged rows in which some action sits on the ±10 clip (`max_action` or `min_action` at the limit).

| Run | Window from | sat | lin. tracking | joint limits | collision | surrogate loss |
|---|---|---|---|---|---|---|
| WTW Go1 | 6,400 | 0% | 13.30 | −0.43 | −0.84 | −0.0183 |
| | 6,800 | 70% | 13.44 | −0.46 | −0.81 | −0.0167 |
| | 7,200 | 100% | 13.62 | −0.90 | −0.96 | −0.0132 |
| | 7,600 | 100% | 11.03 | −4.36 | −1.62 | −0.0132 |
| | 8,000 | 100% | 10.30 | −8.05 | −3.07 | −0.0131 |
| ours first | 20,400 | 0% | 13.37 | −0.62 | −1.69 | −0.0150 |
| | 20,800 | 65% | 13.55 | −0.65 | −1.54 | −0.0134 |
| | 21,200 | 100% | 12.84 | −0.86 | −1.47 | −0.0103 |
| | 21,600 | 100% | 12.32 | −1.17 | −1.39 | −0.0071 |
| | 21,800 | 100% | 8.73 | −2.92 | −1.54 | −0.0024 |
| ours fresh | 23,400 | 45% | 13.00 | −0.55 | −1.46 | −0.0154 |
| | 23,600 | 20% | 13.42 | −0.53 | −1.62 | −0.0143 |
| | 23,800 | 85% | 11.11 | −2.09 | −2.07 | −0.0042 |
| | 24,000 | 100% | 6.98 | −5.11 | −2.43 | −0.0017 |

The order is the same in all three: clipped actions become constant, the surrogate loss shrinks, the joint-limit penalty creeps up, then tracking falls and joint-limit and collision penalties grow.

Two runs never shift: the Go2 fork's IsaacGym run (20,000 iterations, linear tracking 13.4–13.5 and joint limits −0.4 to −0.6 throughout, although clipped actions are constant from 14,000) and our Mini Cheetah run (25,000 iterations, clipped actions in at most 2% of rows).

Clipped actions alone are not the trigger. Our Go1 runs show them in 5–50% of rows for thousands of iterations before the shift, and the Go2 fork's run in 96% of rows for 6,000 iterations without one.

No command-curriculum limit changes at any of the three onsets (NOTE-S5e; `max_command_x_vel` and `max_command_yaw_vel` are flat across each).

**Cause of the event.** Not established. It is a property of the training method, because it appears in WTW's own log. What the logs support: a part of the robot population starts driving joints into their limits, and PPO's update gets smaller at the same time. Whether the behaviour change or the update change comes first cannot be read from rows that are 10 iterations apart and built from episode sums up to 42 iterations long.

**Cause of the onset difference (7,300 against 21,500 and 23,800).** Candidates:

| Candidate | For | Against | Confidence |
|---|---|---|---|
| Run-to-run variation of an unstable process | One IsaacGym run shifts at 7,300 and another never in 20,000. Our two runs differ by 2,300 iterations. Mini Cheetah never shifts | The two IsaacGym runs are different robots with different env counts. Our two runs are not independent seeds of the same code | Moderate |
| Physics: PhysX 5 through IsaacLab handles joint limits or contacts differently from IsaacGym, which delays the onset | NOTE-S5g left a factor of 2–3 in joint-limit and collision penalties unresolved | In the healthy phase the joint-limit term matches within 10% (C-01) | Low to moderate |
| A code deviation in the port | None found. The learning-rate rule is the same on both sides (`wtw_isaaclab/learn/ppo.py:75-88`, `go1_gym_learn/ppo_cse/ppo.py:118-132`) | The earlier audit covered the learner and the env; a third pass by Codex is running | Low |

What would change this: a second and third seed of our Go1 run. If they shift at widely different iterations (or not at all in 25,000), run-to-run variation is enough. If all shift at 21,000–24,000, the port has a systematic onset and the physics candidate moves up.

**Proposed action.** P-1, P-3 and P-9 in the plan.

### C-03 [high] After our shift the PPO learning rate collapses and the policy stops learning; WTW's log does not show this

**Evidence.** L2 distance moved by the weights between saved checkpoints 400 iterations apart:

| Run | Span | Actor body | Critic body | Adaptation module |
|---|---|---|---|---|
| ours fresh | 19,600 → 20,000 | 14.28 | 8.63 | 198.8 |
| | 23,200 → 23,600 | 12.53 | 8.25 | 188.5 |
| | 23,600 → 24,000 (shift inside) | 8.64 | 6.03 | 196.5 |
| | 24,000 → 24,400 | 1.72 | 1.47 | 178.4 |
| | 24,400 → 24,800 | 1.90 | 1.53 | 173.2 |
| ours first | 19,600 → 20,000 | 13.11 | 8.06 | 192.0 |
| | 20,800 → 21,200 | 9.44 | 6.09 | 192.3 |
| | 21,200 → 21,600 | 6.57 | 4.84 | 194.2 |
| | 21,600 → 22,000 | 3.88 | 3.30 | 183.1 |
| | 23,600 → 24,000 | 2.22 | 2.26 | 184.1 |

The actor and the critic share one optimizer whose learning rate follows the KL rule. The adaptation module has its own optimizer with a fixed rate. Actor and critic slow down together by a factor of 4 to 8; the adaptation module does not. The surrogate loss falls from −0.015 to between −0.002 and 0.000 at the same time (C-02). So the adaptive rule has cut the learning rate, which it does when the measured KL divergence per minibatch exceeds 0.02.

In WTW's log the surrogate loss goes from −0.018 to −0.013 at its shift and stays near −0.012 to 20,000, while its penalties keep growing (joint limits −8 at 8,000, −24 at 10,000, −52 at 20,000). WTW saved no intermediate checkpoints, so weight movement cannot be compared.

**Consequences.**
- After its shift our run is close to frozen. It neither recovers nor degrades further the way WTW's does. The 1,100 iterations after our shift are not comparable with WTW's 42,000.
- Our exported final policy (iteration 24,999) is the frozen post-shift policy. It passes §4, but the checkpoint from before the shift (23,600) was never evaluated and may be better.
- The log has no learning rate, no KL value and no count of clipped actions, so the mechanism cannot be read from it.

**A hint from an earlier test.** A resume starts with fresh optimizers and the initial learning rate of 0.001, in WTW and in the port (`go1_gym_learn/ppo_cse/__init__.py:76-82`, `wtw_isaaclab/learn/runner.py:199-206`). NOTE-S5g resumed our post-shift policy for 200 iterations: linear tracking fell from 6.89 to 0.97 and the joint-limit penalty grew from −4.9 to −7.5. NOTE-S5g put that down to all episodes starting together. The reset learning rate is a second explanation that the test cannot separate from the first: in the post-shift state an update of normal size may itself be harmful, which is what the low learning rate was guarding against.

**Cause.** Not established. The rule is identical on both sides, so the input to it differs: our post-shift rollouts produce a larger KL for the same step size. Candidates are a few environments in extreme states (large observations or very large action means past the clip), which would dominate a mean KL. That needs the diagnostics in P-1.

**Proposed action.** P-1, P-2, P-3.

### C-04 [medium] Several §3 rows compare a pre-shift run of ours with the post-shift part of WTW's

**Evidence.** At 19,990 our terms are far from WTW's in the direction of "better" (ours / WTW): `rew_tracking_lin_vel` 13.18 / 10.65, `rew_dof_pos_limits` −0.40 / −45.9, `rew_collision` −1.44 / −31.3, trot area 0.217 / 0.185, max `v_x` 2.61 / 2.14. WTW's run shifted at 7,300; ours had not shifted yet. The Go2 fork's unshifted IsaacGym run sits where ours does.

**Reading.** These differences are not a simulator or accounting gap (NOTE-S5b suspected one). They say that WTW's reference run spent 85% of its length in the degraded regime. The command curriculum grows faster in ours for the same reason: it advances on tracking reward, which WTW's run lost.

The §3 bands were derived from WTW's log, so bands at 10,000 and later are easy to pass for a healthy run and say little. The rows of ours inside 24,000–24,990 are post-shift and would score differently from rows 1,000 iterations earlier.

**Proposed action.** P-4 and P-8. No threshold changes now: the scoring rules allow that only with a new criteria version.

### C-05 [medium] How a logged row is built makes it sensitive to falls, and the log lacks the quantities needed to diagnose the shift

**Evidence.** In WTW each `train/episode/rew_*` value is the mean episode sum over the environments that reset on that step (`go1_gym/envs/base/legged_robot.py:181-187`). The runner stores one such value per step and writes the mean of the stored values every 10 iterations (`go1_gym_learn/ppo_cse/__init__.py:156-158, 226-228`). The port does the same (`wtw_isaaclab/envs/wtw_env.py:358-362`, `wtw_isaaclab/learn/runner.py:117, 145-146`).

So a row is an unweighted mean over steps of a mean over whichever environments ended then. A step on which one robot fell after 2 s counts as much as a step on which ten robots completed 20 s. A modest rise in falls can halve `rew_tracking_lin_vel` without any change in how well the surviving robots track. `max_action` is a maximum over 48,000 numbers on one step: a tail statistic.

Neither side logs learning rate, KL, action standard deviation, share of clipped actions, episode length or the number of terminations.

**Reading.** The shift in the log may be a change in a minority of environments. That would fit with both post-shift policies (WTW's released one and our final one) doing well on fixed commands.

**Proposed action.** P-1.

### C-06 [medium] A transient lag near iteration 2,000, which is the one marginal row

**Evidence.** Mean ±100 (WTW Go1 / Go2 fork / ours fresh / ours first):

| Term | 1,000 | 2,000 | 3,000 |
|---|---|---|---|
| `rew_total` | 1.14 / 2.28 / 1.39 / 0.87 | 2.83 / 3.47 / 2.45 / 2.30 | 3.06 / 3.77 / 3.49 / 3.51 |
| `rew_tracking_contacts_shaped_force` | −7.08 / −8.43 / −8.96 / −8.31 | −7.22 / −7.53 / −9.22 / −8.66 | −6.81 / −7.04 / −7.30 / −7.02 |
| `rew_raibert_heuristic` | −6.24 / −5.93 / −7.27 / −10.11 | −4.76 / −4.53 / −5.31 / −5.67 | −4.13 / −4.31 / −4.15 / −4.11 |

At 2,000 both of our runs are behind both IsaacGym runs on the contact-schedule term, by 15–25%. At 3,000 the difference is gone, and at 1,000 the Go2 fork's run is where ours are. The scored row (−8.997 against a band of ≥ −9.0, and −9.125 on the ±50 mean) is `marginal` for this reason.

**Cause.** Not established. Our two runs differ from each other at 1,000 by as much as either differs from WTW (total 1.39 against 0.87), so run-to-run variation is large here. A real difference in how foot contact forces are reported during swing cannot be excluded: this term is the only one built from foot force magnitudes.

**Proposed action.** P-9 (a second seed answers it). No code change without a cause.

### C-07 [low] Collision penalty is 15–50% larger than in WTW's Go1 log during the healthy phase

**Evidence.** `rew_collision` at 5,000 and 7,000: WTW Go1 −1.03 and −0.77; ours fresh −1.31 and −1.17; ours first −1.15 and −1.35; Go2 fork −1.09 and −1.11. Later ours stays at −1.25 to −1.55.

**Cause.** Candidates: the capsule and box collision shapes the port builds from the URDF (ISSUE-010), the contact-force threshold on thigh and calf bodies, run variation. The value is inside what the Go2 fork's IsaacGym run shows for another robot.

**Proposed action.** P-2 records collisions per body, which would show where they come from. Not worth more before that.

### C-08 [low] What limits every statement above

- One seed per configuration. Our "first" and "fresh" runs differ in code, so they are not two seeds.
- IsaacGym does not run on this machine. WTW's side is a log, a config, one final checkpoint and a curriculum file.
- The Go2 fork's run is a different robot with 6,800 environments. It shows that the method can run 20,000 iterations in IsaacGym without a shift; it is not a second seed of WTW's Go1 run.
- No real robot.

## Improvement plan

Groups: (i) diagnostics that change no behaviour, (ii) fidelity fixes, (iii) improvements beyond WTW, off by default, (iv) evaluation and criteria.

| Id | Group | Change | Establishes | Test | Cost |
|---|---|---|---|---|---|
| P-1 | i | Extra training-health keys in the log under a new prefix: learning rate, mean and maximum KL per update, action standard deviation, share of clipped actions, mean reward per step over all environments, mean episode length, terminations and time-outs per iteration, largest absolute observation. WTW's keys untouched | What happens inside the shift | Unit tests; checkpoints bit-identical with and without the keys | CPU |
| P-2 | i | `scripts/evaluate.py --checkpoint <iteration>`: evaluate any saved checkpoint. Then compare 23,600 with 24,999 of our fresh run | Whether the shift harms the policy we export | Unit test for checkpoint selection; two evaluator runs | GPU, about 30 min |
| P-3 | i | Replay the shift: resume our fresh run from the checkpoint at 23,600 for 600 iterations with P-1's keys, two seeds; the same from 20,000 as a control | Whether the state at 23,600 determines the shift or a chance event triggers it; and the mechanism of C-03 | Runs finish with finite values | GPU, about 1.5 h in three jobs |
| P-4 | iv | `scripts/check_curves.py` reports a "shift iteration" for a run and for the reference (report only, not scored) | Makes regime visible in every curve report | Unit tests on the three logs: 7,300, 21,500, 23,800 within a tolerance; none for the Go2 reference | CPU |
| P-5 | ii | None proposed now. Candidates after P-1 to P-3: foot-force reporting (C-06), collision bodies (C-07), joint-limit handling (C-02) | | | |
| P-6 | iii | Export rule that prefers the last checkpoint before a detected shift, off by default | A better shipped policy, if P-2 shows a difference | Unit test; evaluator | CPU + GPU minutes |
| P-7 | iii | A guard on the adaptive learning rate, off by default; only if P-3 shows KL outliers drive C-03 | A run that keeps learning after a shift | Unit test; a replay as in P-3 | CPU + GPU, about 1 h |
| P-8 | iv | Proposal for a later criteria version: score late rows only against a reference in the same regime; use the Go2 fork's log as a second healthy reference | Bands that test something | Owner's decision | Docs |
| P-9 | iv | A second seed of the 25,000-iteration Go1 run | Whether C-02's onset and C-06's lag are seed variation | Scored with the frozen §3 and §4 | GPU, about 7.6 h; owner's go-ahead |
| P-10 | i | Fix the `_finite_check` crash on a JSON `null` (known, open) | | Unit test | CPU |

First experiment: P-2. It is the cheapest and decides whether the shift matters for what we ship. P-3 follows, because it separates the candidates in C-02 and C-03.

## Could not be determined

- Why WTW's run shifts at 7,300 and ours at 21,500 and 23,800. Needs more seeds here (P-9) and the replay (P-3). The IsaacGym side cannot be extended.
- Whether behaviour or the smaller PPO update comes first at the shift. Needs P-1's keys in a replay.
- Whether the lag at 2,000 is real. Needs P-9.
- Whether PhysX 5 and IsaacGym differ in joint-limit or contact handling by a factor of 2–3 (NOTE-S5g). Needs per-step counts from a rollout of both policies (P-2 with per-body counts) and has no IsaacGym counterpart beyond the log.

## Appendix: scripts

All run with `~/miniconda3/envs/wtw-isaaclab/bin/python` from the repo root. The Go2 log is read with `-I` when it is the only input.

```python
# Loading the logs (rows are dicts keyed like "train/episode/rew_total/mean").
import json, sys
sys.path.insert(0, ".")
from wtw_isaaclab.eval.curves import load_jsonl, load_wtw_metrics
from wtw_isaaclab.eval.config import RELEASE
E = "train/episode/"
logs = {
    "WTW Go1": load_wtw_metrics(RELEASE / "metrics.pkl"),
    "Go2 fork": [json.loads(line) for line in open(".sim/scratch/go2_release_metrics.jsonl")],
    "ours fresh": load_jsonl("runs/go1/2026-12-17/train/161725.469534/metrics.jsonl"),
    "ours first": load_jsonl("runs/go1/2026-12-14/train/093259.552543/metrics.jsonl"),
    "ours MC": load_jsonl("runs/mini_cheetah/2026-12-18/train/040843.006444/metrics.jsonl"),
}

def mean_pm100(rows, key, it):          # C-01, C-06, C-07
    w = [r[key] for r in rows if abs(r["iterations"] - it) <= 100 and key in r]
    return sum(w) / len(w)

def saturated(r):                       # C-02, "sat"
    return max(r[E + "max_action/mean"], -r[E + "min_action/mean"]) >= 9.999

def window(rows, start, key, span=200):  # C-02
    w = [r[key] for r in rows if start <= r["iterations"] < start + span and key in r]
    return sum(w) / len(w)
```

```python
# C-03: distance moved between checkpoints 400 iterations apart.
import torch
from pathlib import Path
def flat(sd, prefix):
    return torch.cat([v.flatten().double() for k, v in sorted(sd.items()) if k.startswith(prefix)])
def moved(run, a, b, prefix):           # prefix: "actor_body", "critic_body", "adaptation_module"
    sa, sb = (torch.load(Path(run, f"checkpoints/ac_weights_{i:06d}.pt"), map_location="cpu", weights_only=True) for i in (a, b))
    return float((flat(sb, prefix) - flat(sa, prefix)).norm())
```
