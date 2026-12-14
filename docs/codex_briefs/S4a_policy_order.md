# Codex brief S4a: switch to IsaacGym's joint/foot order (ISSUE-012)

TASK:
- Change the canonical joint and foot order of both robots from the hardware order `[FR, FL, RR, RL]` to IsaacGym's order `[FL, FR, RL, RR]`, the order every WTW policy uses.
- Correct every comment, docstring and test that states the old order.
- Add regression tests that would have caught the mistake.
- Re-measure parity with WTW's released policy.

Make ISSUE-013's flaky test observable while you are at it.

CONTEXT:
- Read `AGENTS.md` (its order rule is now corrected), then `docs/ISSUES_LOG.md` ISSUE-012 and ISSUE-013. The diagnosis is done; do not re-diagnose.
- Evidence that WTW's policy order is `[FL, FR, RL, RR]`:
  - `third_party/walk-these-ways/go1_gym_deploy/envs/lcm_agent.py:64` (joint_names);
  - `go1_gym_deploy/utils/cheetah_state_estimator.py:55` (hardware → policy remap);
  - the raibert reward's nominal `y = [+w/2, −w/2, +w/2, −w/2]` in `go1_gym/envs/rewards/corl_rewards.py:168`. Its comment is wrong; the values put foot 0 on the left.
- Decisive probe: `.sim/scratch/order_probe.py` patches `specs.GO1`'s order in-process. With `[FL, FR, RL, RR]` the released policy passes every ACCEPTANCE §2 threshold at 64 envs × 10 s. Read it: the new sim test is a smaller version of it.
- The order comes from one place: `wtw_isaaclab/assets/specs.py` (`_LEGS`, `RobotSpec.joint_names`, `RobotSpec.foot_names`). The env, assets and eval code resolve joints and bodies by these names with `preserve_order=True`. Default joint angles, effort and velocity limits are looked up by name. Hip scaling uses indices `[0, 3, 6, 9]`, which are hips in both orders.
- Known places that state the old order (grep for more, including tests):
  - `wtw_isaaclab/envs/wtw_env.py:76`;
  - `wtw_isaaclab/envs/actuators.py:1`;
  - `wtw_isaaclab/envs/state.py:12`;
  - `wtw_isaaclab/envs/gait.py:1,13`.
- Gait types are unaffected: mirroring left and right maps pronk, trot, bound and pace onto themselves. Keep the existing pace/bound label WTW-QUIRK in `envs/commands.py` and `eval/commands.py` unchanged.
- The USD build doesn't depend on the order, so there is no cache invalidation.

CHANGES:
1. `wtw_isaaclab/assets/specs.py`: `_LEGS = ("FL", "FR", "RL", "RR")`. Add a comment that it is IsaacGym's sorted DFS order used by WTW's policies, citing ISSUE-012 and the deploy file. This is a correction, not a quirk, so use no WTW-QUIRK tag.
2. Correct the order-stating comments and docstrings above, plus any others you find in `wtw_isaaclab/`, `scripts/` and `tests/`.
   - Do not add a comment that merely restates the order where none existed.
   - Do not change the raibert term's logic (`envs/rewards.py`); it already matches WTW's values. Its sign vector is named `right`, but `+1` means +y, the robot's left. Rename it to `left`, a rename only, and keep the values. Also make sure no comment repeats WTW's wrong "[FR, FL, RR, RL]".
3. Update tests that hard-code the old order: expected joint/foot name lists, foot-index assumptions, fixtures.
   - Derive expectations from the spec where a test only checks consistency.
   - Keep explicit literal lists where a test checks the order itself.
   - Never weaken a check to make it pass.
4. New regression tests:
   - `tests/unit/test_policy_order.py`:
     - (a) Both specs' joint names equal the `joint_names` list in WTW's `go1_gym_deploy/envs/lcm_agent.py`. Read it from the file with `ast`, not by importing it. Foot names follow the same leg order.
     - (b) A raibert check with the real reward function (`envs/rewards.py::_reward_raibert_heuristic`) on a synthetic state with zero velocity commands, using the standard eval command's stance width/length and frequency:
       - feet placed at the WTW nominal stance in the spec's foot order, left feet at +y, score at or near the term's maximum (0);
       - the mirrored placement scores clearly worse.
       Build the state with the existing test helpers in `tests/unit/` where they help.
   - `tests/sim/test_released_policy.py` (`@pytest.mark.sim`):
     - Go1 play env from `wtw_isaaclab/eval/config.py::evaluation_cfg(RELEASE, "go1", 16, 3.0)`, the released policy, and `run_fixed_command` with `standard_command("trot", 1.0)` for 3 s (settle 1 s).
     - Assert survival == 1.0 and `r_vxy` ≥ 0.8, with a comment citing ISSUE-012 and the 10 s probe numbers.
     - Also assert the env's `joint_names` and `foot_names` equal the WTW deploy order.
5. `tests/sim/test_exit_status.py` (ISSUE-013): catch `subprocess.TimeoutExpired` and fail with the child's partial stdout/stderr tails (`exc.stdout`/`exc.stderr`, which may be bytes or None), so a hang shows where it stopped. Expectations and timeouts stay the same.

CONSTRAINTS:
- Change only:
  - `wtw_isaaclab/assets/specs.py`;
  - comments and docstrings in `wtw_isaaclab/**` and `scripts/**`;
  - `tests/**` (existing tests updated, new tests added).
- No behavior change other than the order. If you find code that needs a logic change beyond the spec order, stop and describe it in the report instead.
- Don't edit `docs/`, `AGENTS.md`, `tools/` or anything in `third_party/`. No new dependencies. Don't commit, push, create branches or touch git config.
- The GPU is shared: `num_envs <= 512`, one GPU job at a time.

TESTS (report pytest summary lines and printed tables, not just exit codes):
- `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`
- `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q`
- `python3 tools/gpu_bridge.py run -- scripts/eval_pretrained_wtw.py` (256 envs, 20 s, all §2 suites). Report the full check table and the per-suite survival and mean v_x.
- `python3 tools/gpu_bridge.py run -- scripts/play.py` (report the plot path)
- `python3 tools/gpu_bridge.py run -- scripts/train.py --robot go1 --num_envs 512 --max_iterations 10 --log_freq 5 --run_root runs/s4a`
- the same for `--robot mini_cheetah`. Report `rew_raibert_heuristic` from the last metrics row of each and compare it with an S3a run under `runs/s3a/`.

DONE WHEN:
- Unit and sim tests pass, including the three new regression tests.
- `eval_pretrained_wtw.py` passes every §2 check at 256 envs × 20 s. If any check fails, report its value and stop; don't tune anything.
- Both training runs finish with finite metrics.
- `git status` shows changes only in the allowed files.

REPORT BACK:
- files changed, with one line each on what changed;
- each command with its result lines;
- the §2 check table;
- anything that needed more than the order change;
- anything skipped or uncertain.
