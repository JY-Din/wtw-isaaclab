# S4d: audit fixes in the env, assets, GPU runner and tests

TASK: Implement the accepted S4b audit findings A-02, A-03, A-04, A-05, A-06, A-07, A-08, A-09, A-10 = B-15, A-11, A-12, A-13 = B-17, A-14, A-15, B-06, B-09, B-10 and B-18. Each finding's full write-up (evidence, WTW file:line, proposed fix) is in `docs/audits/2026-12-14_gpt-6.3-astra_A.md` and `..._B.md`. The verdicts, including where a fix is reduced, are in `docs/audits/2026-12-14_triage.md`. Read those three files first, plus `AGENTS.md`.

## CONTEXT
- Port of Walk-These-Ways (`third_party/walk-these-ways` @ `0e7236b`, read-only, the spec) to IsaacLab 3.0 (`third_party/IsaacLab`, tag v3.0.0, the API reference). Python 3.12, torch 2.11.
- `wtw_isaaclab/envs/wtw_env.py`: the IsaacLab env. `wtw_isaaclab/assets/robots.py`, `usd_tools.py`: URDF → cached USD and the articulation config. `tools/gpu_bridge.py`: the GPU job runner (server + `run` client) that sandboxed agents use.
- Another Codex run (S4c) is changing `wtw_isaaclab/learn/*`, `wtw_isaaclab/eval/*`, `scripts/{train,evaluate,play}.py` and their tests at the same time. Stay inside the files listed under CONSTRAINTS.
- The GPU runner's server process is running right now, started from the current `tools/gpu_bridge.py`, and it stays up for hours with a training job. Anything the changed client sends must be accepted by that running server: same request JSON fields and an ID made only of letters, digits, `-` and `_`.

## CHANGES
1. **A-02.** WTW's `max_angular_velocity = 1000.` is rad/s in IsaacGym. IsaacLab's `RigidBodyPropertiesCfg.max_angular_velocity` is deg/s. In `assets/robots.py`, pass `math.degrees(1000.0)` with a comment citing both units. Find out whether the value is baked into the cached robot USD. If so, make sure a stale cache is rebuilt (for example via the cache key or stamp).
2. **A-03 (reduced).** Don't wire every physics field. At env construction (before Kit work where possible), compare the `cfg.wtw` sim/PhysX/terrain-material fields with the values the scene actually uses. Raise a `ValueError` naming each field whose override would be silently ignored. Put the comparison in a pure function with a CPU test.
3. **A-04.** Validate the final observation layout (actor, privileged, history widths) against the declared sizes before Kit starts, in a pure function with a CPU test (for example clock observations disabled → clear error).
4. **A-05.** Reject `compute_final_obs=True` with a clear error.
5. **A-06.** Make the robot USD cache safe under concurrent cold starts:
   - an exclusive lock per cache key (`fcntl.flock` on a lock file), with a re-check after acquiring it;
   - build into a temporary location, then publish atomically;
   - write the stamp atomically (temp + `os.replace`);
   - treat an unreadable or invalid stamp as a cache miss.
   
   CPU test for the stamp handling.
6. **A-07.** Mark the `[FL, FR, RL, RR]` order in `assets/specs.py` `# WTW-QUIRK:`, keeping its citation.
7. **A-08.** Mark the termination-reward extension `# DEVIATION:` with the reason (WTW's `CoRLRewards` has no `_reward_termination`; the default scale is 0).
8. **A-09 (reduced).** Document the reduced step-info contract with a `# DEVIATION:` comment where the env publishes extras. Do not copy WTW's per-step CPU diagnostics.
9. **B-06.** `scripts/inspect_assets.py`: on problems, raise `SystemExit(1)` inside the launch context, as `scripts/evaluate.py` does.
10. **B-09.** `tools/gpu_bridge.py` client:
    - the `--timeout` deadline applies to execution, counted from when the server claims the request;
    - queue waiting has its own bound, a new `--queue-timeout` option, default 3600 s;
    - on a queue timeout, the client withdraws its request only if it is still unclaimed, and exits with a distinct code and message.
11. **B-10.** Job IDs get a random suffix (for example `uuid4().hex[:8]`), and the request file is created exclusively.

## TESTS
- A-02: sim test reading back the authored max angular velocity on the base and a calf link (≈ 57295.8 deg/s).
- A-10 = B-15: in `tests/sim/test_env.py::test_standing`, assert the robot-specific minimum on every sampled step (Go1 > 0.25 m, Mini Cheetah > 0.22 m; `docs/ACCEPTANCE_METRICS.md` §1, §5) and report the worst height, row and step on failure.
- A-11: move soft-limit construction into a pure function the env uses. CPU test against WTW's formula (`legged_robot.py:593–607`) on raw URDF limits for both robots, including each bound's boundary and small excursions.
- A-12: motor-randomization test with staggered counters. Untouched rows must stay exactly unchanged, and offsets must vary across joint columns. Then reset a disjoint subset.
- A-13 = B-17: new sim test cross-checking `envs/math_utils.py` against `isaaclab.utils.math` (both XYZW): random normalized rotations, non-commuting products, forward and inverse vector rotation. Keep WTW's yaw-only helper separate. Unit tests stay free of `isaaclab` imports.
- A-14: actions beyond ±10 on hip and non-hip joints. Check the clipped actions, the previous actions and the lagged scaled target after six substeps.
- A-15: compare collider centers and capsule axes or endpoints, in body frames, with the URDF, allowing axis reversal.
- B-09, B-10: unit tests in `tests/unit/test_gpu_bridge.py` (queue timeout withdraws only an unclaimed request; claimed jobs get the execution deadline; IDs unique and valid for `validate_request`).
- B-18: `tests/unit/test_no_sim_imports.py` also flags `importlib.import_module` / `__import__` calls with a literal forbidden root. Add a subprocess check that imports each pure module with a `sys.meta_path` blocker for `isaaclab`, `isaacsim`, `omni`, `pxr` and `carb`.
- Run `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`; it must pass. Do NOT submit GPU jobs: a long training run occupies the GPU runner. Write the sim tests carefully against the IsaacLab v3.0 source in `third_party/IsaacLab`, without running them; Claude runs them later.

## CONSTRAINTS
- Files you may change: `wtw_isaaclab/envs/*`, `wtw_isaaclab/assets/*`, `wtw_isaaclab/config/wtw_cfg.py`, `scripts/{inspect_assets,smoke_test,copy_wtw_assets}.py`, `tools/gpu_bridge.py`, `tests/unit/{test_rewards,test_no_sim_imports,test_gpu_bridge,test_config,test_observations,test_history,test_urdf_tools,test_asset_data,test_actuators,test_domain_rand,test_math_utils,wtw_ref}.py`, `tests/sim/{test_env,test_domain_rand,test_urdf_capsules,test_robot_assets,test_exit_status}.py`, plus new test files under `tests/unit/` or `tests/sim/`. Do not touch `wtw_isaaclab/learn/*`, `wtw_isaaclab/eval/*`, `scripts/{train,evaluate,play,eval_pretrained_wtw}.py` or docs.
- Follow AGENTS.md:
  - mark reproduced quirks `# WTW-QUIRK:` and deviations `# DEVIATION:` with a reason;
  - pure modules and unit tests never import `isaaclab`/`isaacsim`;
  - IsaacLab 3.0 data via `.torch`, writers via `*_index`;
  - no new dependencies; Google docstrings with SI units; PEP 604.
- Keep training behavior unchanged except A-02. Don't delete, skip or weaken tests.
- Don't commit, push, create branches or edit git config. Never modify `third_party/`.
- Do not stop to ask questions; make reasonable assumptions and note them in the report.

## DONE WHEN
- Every CHANGES item is implemented with the tests above, and the unit suite passes.

## REPORT BACK
Files changed; for each finding, what you did and which test covers it; whether the angular-velocity value is baked into the cached USD; the unit-test command and result; sim tests you wrote or changed but could not run; anything you were unsure about.
