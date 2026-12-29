# A2: independent audit of the replication results (read-only), with an improvement plan

TASK: Answer, from the evidence in this repo, whether the port replicates what Walk-These-Ways (WTW) achieves in training; where it does not, find the causes; and propose an ordered improvement plan. Write one report. Do not change any code.

## CONTEXT
- Repo: a port of WTW (IsaacGym, `third_party/walk-these-ways` @ `0e7236b`, read-only, "WTW's code is the spec") to IsaacLab v3.0.0 / Isaac Sim 6.2.0. Read `AGENTS.md` first.
- The owner's question, verbatim: "Have we successfully replicate what the WTW repo can achieve in their training? If not, what are the causes?" A second, separate audit of the same question is being written by Claude. The two will be merged afterwards, so yours must stand on its own evidence. You are not given Claude's conclusions on purpose.
- Definitions of "replicate" used so far: `docs/ACCEPTANCE_METRICS.md` (criteria v1–v4, with a changelog). Treat those criteria as one input, not as the answer: say also what they do not test.
- What exists (all local, readable on the CPU):
  - WTW's released Go1 run: `third_party/walk-these-ways/runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/` (`metrics.pkl` with 4,982 rows to iteration 49,810, `parameters.pkl`, `curriculum/distribution.pkl`, `checkpoints/ac_weights_last.pt`). It is a trusted file; read the log with `wtw_isaaclab.eval.curves.load_wtw_metrics`.
  - Our Go1 acceptance run (fixed code, 25,000 iterations, 4,000 envs, the release's parameters, seed 1): `runs/go1/2026-12-17/train/161725.469534/` (`metrics.jsonl`, `wtw_cfg.yaml`, `parameters.yaml`, `run_info.json`, `source.diff`, `curriculum/distribution.pkl`, and `checkpoints/ac_weights_<iteration>.pt` every 400 iterations, plain state dicts: `torch.load(..., weights_only=True)`).
  - Our first Go1 run (code before the first audit's fixes): `runs/go1/2026-12-14/train/093259.552543/`, same layout.
  - Our Mini Cheetah run: `runs/mini_cheetah/2026-12-18/train/040843.006444/`.
  - Two 200-iteration diagnostic resumes: `runs/diag/go1/2026-12-18/train/054933.889132` (WTW's policy resumed in our simulator) and `.../055703.609155` (our policy resumed).
  - Scored reports: `runs/eval/curves_go1_20261217-185349.json` (learning curves, with a term table against WTW), `runs/eval/final_20261217/*.json` (final-policy matrix), `runs/eval/pretrained_wtw_20261217-111547.json` (WTW's released policy in our simulator), `runs/eval/curves_mini_cheetah_20261221-220303.json`, `runs/eval/mini_cheetah_s6_20261221.json`.
  - The record so far: `docs/ISSUES_LOG.md` (NOTE-S3, NOTE-S4, NOTE-S5a to NOTE-S5g, NOTE-S6a to NOTE-S6c, ISSUE-012, ISSUE-014, ISSUE-015), `docs/audits/2026-12-14_*.md` (an earlier code audit and an independent review, with their triage), `docs/WTW_TRAINING_EXPLAINED.md`, `docs/MIGRATION_PLAN.md`.
- Open points the record itself names and does not resolve: both logs shift into a different regime late in training (NOTE-S5b, NOTE-S5e, NOTE-S5g), at about iteration 7,500 in WTW's run and at about 21,500 and 23,800 in ours; one §3 row scores `marginal`; every result is one seed; IsaacGym cannot run on this machine, so WTW's side exists only as its log, its config and its released policy.
- You have no GPU. Do not submit GPU jobs. CPU work is fine: reading logs, checkpoints and code, and small experiments with the pure modules (`wtw_isaaclab/envs/{rewards,commands,curriculum,gait}.py`, `wtw_isaaclab/learn/*`).
- Another Codex job may be editing Go2 files while you read (`wtw_isaaclab/eval/static_pickle.py`, `scripts/import_go2_reference.py`, `wtw_isaaclab/eval/{config,acceptance,curves,report}.py`, `scripts/{train,evaluate,play,check_curves}.py`, Go2 tests). Go2 is out of scope for this audit. Do not read `third_party/walk-these-ways-go2`.

## QUESTIONS TO ANSWER
1. **Verdict by level**, each with what the evidence shows and what it cannot show: (a) the environment and the released policy in our simulator; (b) the learning process over the whole run, not only at the iterations ACCEPTANCE §3 names; (c) the final policy; (d) Mini Cheetah.
2. **Every measurable difference** between our Go1 training and WTW's log: which logged terms, from which iteration, how large, and whether it is inside what one seed can explain. Read the logs yourself; do not rely on the summaries in the notes.
3. **Causes.** For each difference, the candidate causes with the evidence for and against each: a deviation in our code from WTW's (check the code, with file and line on both sides), a simulator difference (PhysX 5 through IsaacLab against IsaacGym's PhysX 4: ground representation, contact reporting, joint limits, solver settings, actuator path), a property of how the numbers are measured or logged, optimizer dynamics, or seed variation. Say how confident you are and what observation would change your mind.
4. **The measurement.** How exactly is each `train/episode/*` value produced in WTW and in the port (which environments, which steps, which averaging), and what does that imply for reading the curves and for the ACCEPTANCE §3 bands?
5. **What the checkpoints add.** The run directories hold a state dict every 400 iterations. Use them if they help to tell policy change from environment change.
6. **Improvement plan.** Ordered items. For each: what to change (files), what it would establish or fix, how it is tested, its cost (CPU only, GPU minutes, GPU hours), and whether it changes training behavior relative to WTW. Keep four groups apart: (i) diagnostics that change no behavior, (ii) fidelity fixes that bring the port closer to WTW, (iii) deliberate improvements beyond WTW, which must be off by default, (iv) changes to evaluation or to the criteria. Say which single experiment you would run first and why.

## REPORT FORMAT
Write `docs/audits/2026-12-23_gpt-6.3-astra_replication.md`:
- A summary of at most 10 lines that answers the owner's question directly.
- The verdict table for question 1.
- Findings, one section each: `### R-<nn> [high|medium|low] <title>`, with **Evidence** (file and line, or log rows with the numbers and how you computed them), **Cause** (candidates, confidence), **Proposed action**.
- The improvement plan as a table.
- "Could not be determined", with what would be needed.
- Reproduce every number you quote with a command or a short script, and put the scripts in the report (or under `.sim/scratch/a2/`, which is not tracked).

## CONSTRAINTS
- The only tracked file you may create or change is the report above. Scratch files go under `.sim/scratch/a2/`. No code, test, config or doc edits. No commits, staging, branches or git config changes.
- Never modify anything under `third_party/`.
- No new dependencies. No network.
- If you find a defect, report it; do not fix it.

## DONE WHEN
- The report exists, answers the six questions, and every claim in it carries its evidence.

REPORT BACK: the path of the report, your one-paragraph answer to the owner's question, the three findings you rank highest, and anything you could not check.
