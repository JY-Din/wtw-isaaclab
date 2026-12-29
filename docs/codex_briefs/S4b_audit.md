# S4b: code audit (read-only) against WTW and the project's targets

TASK: Audit one half of this repo (scope A or B, named in the prompt that sent you here) against Walk-These-Ways (WTW), the spec, and the project's own rules and targets. Write a findings report. Do not change any code.

## CONTEXT
- Repo: a port of Walk-These-Ways (IsaacGym, `third_party/walk-these-ways` @ `0e7236b`, read-only) to IsaacLab v3.0.0 / Isaac Sim 6.2.0, Python 3.12, torch 2.11. Package `wtw_isaaclab/`, scripts in `scripts/`, tests in `tests/unit` (CPU) and `tests/sim` (GPU).
- Read these first; they define what "correct" means here:
  - `AGENTS.md`: the rules (WTW's code is the spec; quirks reproduced and marked `# WTW-QUIRK:`; joint/foot order `[FL, FR, RL, RR]`; XYZW quaternions; `.torch` reads and `*_index` writers in IsaacLab 3.0; pure modules never import `isaaclab`/`isaacsim`; Google docstrings with SI units; PEP 604).
  - `docs/WTW_TRAINING_EXPLAINED.md`: WTW's behavior in detail, including the quirk list (§16).
  - `docs/MIGRATION_PLAN.md`: architecture and stage plan (S1–S7).
  - `docs/ACCEPTANCE_METRICS.md`: the targets. §1 structural gates, §2 released-policy parity (passing: 23/23), §3 learning curves (1000-iteration checks passing), §4 final policy, §5 Mini Cheetah.
  - `docs/ISSUES_LOG.md`: every known risk, issue and decided deviation. A deviation already decided there, or marked `# DEVIATION:` in code with a reason, is not a finding unless you can show the reasoning is wrong.
- Status: WTW's released Go1 policy passes all parity checks in our env, and a 1000-iteration Go1 run matches WTW's learning curves within single-seed noise (NOTE-S4). A 25,000-iteration run is in progress on the GPU with the current code. So look for the subtle: things that change training or evaluation behavior in ways those checks would not catch, wrong edge cases, rule violations, and tests that do not test what they claim.

## SCOPE A: environment, physics, config, assets
- Files: `wtw_isaaclab/envs/*`, `wtw_isaaclab/config/wtw_cfg.py`, `wtw_isaaclab/assets/*`, and their tests.
- Compare against: `go1_gym/envs/base/legged_robot.py`, `go1_gym/envs/base/legged_robot_config.py`, `go1_gym/envs/go1/go1_config.py`, `go1_gym/envs/rewards/corl_rewards.py`, `go1_gym/utils/curriculum.py` (if present; else wherever WTW's curriculum lives), `go1_gym/envs/go1/velocity_tracking/__init__.py`, `scripts/train.py`, `go1_gym_deploy/`.
- Check, at least: observation terms, order, scales and clipping; privileged observations; the history buffer; action scaling, clipping, the lag/actuator-net path per substep; every reward term and its scale (scales multiplied by dt; WTW's "only positive rewards" handling, if used); termination; resets (root and joint state, episode buffers, curriculum updates and which envs they cover); command sampling, resampling timing, gait parameters and the curriculum bins; domain randomization (what, when, ranges, which envs; gravity schedule; friction/restitution combine; payload/COM; motor strength/offset; Kp/Kd factors); the gait clock and desired contact states; foot indices and body matching.
- Specific open question: in NOTE-S4's run B (released run's config), at iterations 900–1000 `rew_raibert_heuristic` was −11.3 vs WTW's −6.2 (−7.6 vs −6.7 at iterations 450–550) and `rew_dof_pos_limits` −1.26 vs −0.82. These may be seed noise. Check `_reward_raibert_heuristic` and `_reward_dof_pos_limits` and everything they read (foot positions and their frame, yaw handling, desired footstep from the gait clock and commands, soft limits) line by line against WTW, and say whether you find a real difference.

## SCOPE B: learner, evaluation, scripts, tests
- Files: `wtw_isaaclab/learn/*`, `wtw_isaaclab/eval/*`, `wtw_isaaclab/app_utils.py`, `scripts/*.py`, `tools/gpu_bridge.py` (only for correctness bugs), and all of `tests/`.
- Compare against: `go1_gym_learn/ppo_cse/*` (actor_critic, ppo, rollout_storage, `__init__.py` runner), `go1_gym_learn/eval_metrics/` if present, `scripts/train.py`, `scripts/play.py`, and the evaluation protocol in `docs/ACCEPTANCE_METRICS.md` §2 and §4.
- Check, at least: network architectures, activations, init and noise std; PPO loss terms, clipping, value loss, entropy, adaptive learning-rate schedule (KL), grad norm, mini-batching and epochs; the adaptation module and its loss; the decoder losses; rollout storage and GAE (dones vs time-outs, bootstrapping); the runner's iteration numbering, logging, checkpointing and resume; the eval metrics' definitions vs ACCEPTANCE (masking after done, settle windows, what counts as terminated); whether each test actually fails when the thing it guards breaks (name tests that would pass on broken code); unit-test isolation from `isaaclab`.

## REPORT FORMAT
Write `docs/audits/2026-12-14_gpt-6.3-astra_<A|B>.md` (create `docs/audits/` if needed). Start with a one-paragraph summary and a table of counts by severity. Then one section per finding:

```
### <A|B>-<nn> [<severity>] <short title>
- Where: <path>:<line>
- WTW reference: <path>:<line>, with a quote of at most 3 lines
- What is wrong:
- Impact: training behavior | evaluation | test reliability | rules/style
- Evidence: read in code | shown by a CPU check (give the command and output) | suspected
- Proposed fix:
- Confidence: high | medium | low
```

Severities:
- S1: fidelity bug that changes training or evaluation behavior vs WTW.
- S2: correctness bug in our own code (crash, wrong result in an edge case, leak, race).
- S3: AGENTS.md rule violation, or a deviation from WTW that is neither marked `# DEVIATION:` nor logged.
- S4: test gap: a test that would pass on broken code, or important behavior with no test.
- S5: cleanup or simplification. At most the 10 most valuable.

End with "Checked and matching": a list of the areas you compared and found equivalent, with the WTW file:line for each, so the coverage of the audit is visible.

## CONSTRAINTS
- Read-only: the only files you may create or change are your report and scratch files under `.sim/scratch/audit_<A|B>/`.
- Don't commit, push, create branches or edit git config. Never modify `third_party/`.
- No GPU: a long training run occupies the GPU runner; do not submit jobs to `tools/gpu_bridge.py`. CPU checks are fine: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`, and small CPU probe scripts in your scratch folder (for example, feeding the same tensors to our reward function and to a copy of WTW's).
- Cite file and line for every claim. Prefer "checked and matching" over a speculative finding; mark anything you could not confirm as "suspected".
- Do not stop to ask questions; make reasonable assumptions and note them in the report.

## REPORT BACK
The report path, the counts by severity, and the three findings you consider most important.
