# G2b: make the zero-action stance tests valid for every robot (tests only)

TASK: Three simulator tests fail for the Go2 and pass for Go1 only by the luck of their 4 or 8 sampled environments. Change those tests so that they assert what is physically true for Go1, Mini Cheetah and Go2. Do not change the package, the configs or the assets: the measurements below show the Go2 physics is as configured, and the fork's released Go2 policy passes the parity suite in this simulator (`runs/eval/go2_20261223-124509.json`, 23 of 23 checks).

## CONTEXT

- Repo: WTW ported to IsaacLab 3.0. Read `AGENTS.md` first.
- Failing tests (simulator suite of 2026-12-23, same result twice, 77 passed and 4 failed):
  - `tests/sim/test_env.py::test_standing[Go2EnvCfg]`: "go2 minimum height 0.222319 m at row 2, step 67, required > 0.25 m".
  - `tests/sim/test_domain_rand.py::test_standing_weight[Go2EnvCfg-payload]` and `[Go2EnvCfg-gravity]`: foot support differs from the weight by 8.0% and 4.5% in one environment (3% allowed).
  - `tests/sim/test_domain_rand.py::test_average_combine[Go2EnvCfg]`: drift 0.0526 m in one environment (0.05 m allowed).
- Root cause, measured with 256 environments per case (`runs/diag/stand_diag.json`, `runs/diag/stand_diag2.json`; scripts in `.sim/scratch/`, not part of the package):
  1. WTW's reset draws every joint angle between 0.5 and 1.5 times its default (`wtw_isaaclab/envs/wtw_env.py`, the `uniform_(0.5, 1.5)` in the joint reset; WTW `legged_robot.py::_reset_dofs`). With zero actions a share of robots then settles badly: Go1 ends with a non-foot body on the ground in 11 of 256 environments (front hips, the robot stands on its nose) and 3.9% end below 0.25 m; Go2 in 65 of 256 (by body: rear-left calf 28, rear-right calf 29, lower head 18, front hips 4 and 7). The three tests start from that randomized pose, so their result depends on the draw.
  2. The Go2 uses Go1's pose and Go1's actuator network (GO2-REF, as the fork does) but weighs 15.02 kg against 11.31 kg. The network's static stiffness is about 19 N·m/rad (measured: 7.7 N·m at 0.40 rad), so the Go2 stands lower and sits back on its rear legs (they carry about 59% of the weight). The thresholds in the tests were copied from Go1.
- Measurements the new assertions rest on. All with zero actions, motor strength and offset randomization off, noise off, seed 42, 256 environments, **started from the default joint pose** (joint positions = `env.default_dof_pos`, joint and root velocities zero, written to the simulator right after `env.reset`):

  | Case | Go1 | Mini Cheetah | Go2 |
  |---|---|---|---|
  | Physics randomization off: settled height after 250 steps, min to max (m) | 0.2860 to 0.2871 | 0.2585 to 0.2594 | 0.2599 to 0.2681 |
  | Same: lowest height at any step (m) | 0.2686 | 0.2373 | 0.2452 |
  | Same: largest non-foot contact force, last 50 steps (N) | 0.0 | 0.0 | 0.0 |
  | Same: foot support / weight, last 50 of 250 steps | 0.9999 to 1.0001 | 0.9998 to 0.9999 | 0.9991 to 1.0004 |
  | Payload on (friction and restitution draws on): environments with a non-foot body on the ground | 0 | 0 | 53 (rear calves, 52 of them with 2 to 3 kg payload) |
  | Payload on: foot support / weight, last 50 of 250 steps | 0.9998 to 1.0004 | 0.9990 to 1.0005 | 0.9732 to 1.0016 |
  | Payload on: support summed over all bodies / weight, last 50 of 100 steps | 0.9971 to 1.0004 | 0.9912 to 1.0003 | 0.9923 to 1.0293 |
  | Payload on: support summed over all bodies / weight, last 50 of 250 steps | 0.9998 to 1.0004 | 0.9990 to 1.0005 | 0.9988 to 1.0042 |
  | Gravity 8.8 m/s²: support summed over all bodies / weight, last 50 of 250 steps | 0.9999 to 1.0001 | 0.9999 to 1.0000 | 1.0000 to 1.0005 |
  | Combine test set-up: base drift 50 steps after the 3 m/s² push, max (m) | 0.035 | 0.022 | 0.061 |
  | Combine test set-up: base drift 150 steps after the push, max (m) | 0.037 | 0.020 | 0.060 |

  In the combine set-up the feet themselves move by up to 0.038 m (Go1) and 0.057 m (Go2) in the first 50 steps and then stop: a short slip while the load shifts, not sliding. With a wrong combine mode (friction 0) the robot would slide freely: 0.5 × 3 m/s² × (1 s)² = 1.5 m after 50 steps and 13.5 m after 150.

## CHANGES

1. **A shared helper that puts the robot in its default pose.** One function used by both test files (no copy in each): sets `env.dof_pos` to `env.default_dof_pos`, writes joint positions and zero joint velocities with `write_joint_position_to_sim_index` / `write_joint_velocity_to_sim_index` (`joint_ids=env.joint_ids`), and writes a zero root velocity with `write_root_velocity_to_sim_index`. Put it where both files can import it under the existing `tests/sim` layout (for example a fixture or plain function in `tests/sim/conftest.py`); do not add a package `__init__.py` unless one is already there. `test_average_combine` already contains these lines (without the joint-velocity write); make it call the helper.

2. **`tests/sim/test_env.py::test_standing`.**
   - Call the helper right after `env.reset(seed=42)`, with a one-line comment saying why (the reset pose draw, reason 1 above).
   - Replace `minimum = 0.25 if env.spec.name in ("go1", "go2") else 0.22` by a per-robot table with three numbers each, in metres: lowest height allowed at any step, and the band the settled height (mean of the last 50 steps) must lie in.
     - go1: 0.25, band 0.276 to 0.297
     - mini_cheetah: 0.22, band 0.249 to 0.269
     - go2: 0.23, band 0.250 to 0.278
     Each band is the measured range widened by 0.01 m on both sides; each lowest height is the measured lowest point minus at least 0.015 m. Say so in a comment that points to ISSUES_LOG ISSUE-017.
   - Keep every other assertion as it is (height below 0.5 m, no resets, non-foot forces at most 1 N, foot support within 10% of the weight).

3. **`tests/sim/test_domain_rand.py::test_standing_weight`.**
   - Call the helper after `env.reset()` and, in the gravity case, after `env._set_gravity(...)`, before standing.
   - Compare the weight with the vertical contact force summed over **all** bodies of the robot (`env.contact_forces[:, :, 2].sum(1)`), not over the feet only. Reason for the comment: forces between two bodies of the robot cancel in that sum, so at rest it equals the weight whatever rests on the ground; the Go2 rests on its rear calves under 2 to 3 kg of payload.
   - Stand for 250 steps instead of 100 and average the last 50 (after 100 steps the Go2 is still settling: 1.029 measured).
   - Keep `rtol=0.03`.
   - `_stand` may return both sums or take a flag; keep its "no reset during standing" assertion.

4. **`tests/sim/test_domain_rand.py::test_average_combine`.** Keep the set-up. Replace `assert (drift < 0.05).all(), drift` by two assertions, with the free-sliding figures above in a comment:
   - 50 steps after the push: `drift < 0.10` in every environment;
   - after 100 more steps: the drift of every environment has changed by less than 0.01 m (the robot has stopped).
   Keep the printed maximum drift.

## CONSTRAINTS

- Change only `tests/sim/test_env.py`, `tests/sim/test_domain_rand.py` and, for the helper, `tests/sim/conftest.py`. Nothing under `wtw_isaaclab/`, `scripts/`, `tools/`, `docs/` or `third_party/`.
- Do not skip, xfail or parametrize away any robot. Do not loosen any assertion other than as listed above. Do not change the number of environments of the fixtures.
- No new dependencies. Do not commit, push, create branches or edit git config.
- **Do not run GPU jobs in this slice** (no `tools/gpu_bridge.py run`): the GPU is being shared under a schedule the reviewer controls. The reviewer runs the simulator tests after your change.
- Match the existing style of the two test files.

## TESTS

- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` (must still pass; expected 477 passed).
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m py_compile tests/sim/test_env.py tests/sim/test_domain_rand.py tests/sim/conftest.py`.
- The reviewer then runs `pytest tests/sim/test_env.py tests/sim/test_domain_rand.py -m sim -q -rfE` and the whole suite on the GPU.

## DONE WHEN

- The three tests start from the default pose through one shared helper.
- `test_standing` uses the per-robot table above; `test_standing_weight` sums over all bodies after 250 steps; `test_average_combine` has the two drift assertions.
- No other test, and nothing outside the three files, has changed.

## REPORT BACK

The files you changed, the commands you ran with their results, and anything you skipped or were not sure about (for example whether the helper's place in `conftest.py` works with how Kit is started there).
