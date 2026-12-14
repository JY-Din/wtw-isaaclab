# Issues log

Every problem found during the migration gets an entry: what was seen, why it happened, what changed, and how the fix was verified.
Entries are added *before* a fix brief goes to Codex and closed after Claude re-runs the verification command.

Template:

```
## ISSUE-NNN: <short title>        [open | fixed | wontfix]
- Found in: <slice / test / command>
- Symptom: <what was observed, with numbers or log lines>
- Root cause: <confirmed cause, or "hypothesis: …">
- Fix: <files and what changed>
- Verified by: <exact command + result>
```

## Known risks, logged up front (from planning)

These aren't bugs yet. They are the places where IsaacGym and IsaacLab are known to differ, each with a test assigned.

| id | risk | test that settles it |
|---|---|---|
| RISK-01 | IsaacLab joint order is breadth-first; WTW needs IsaacGym's order | **Handled, but the target order was wrong until ISSUE-012:** PhysX orders joints breadth-first and differently per robot; `find_joints`/`find_bodies(..., preserve_order=True)` give canonical indices. The canonical order itself was `[FR, FL, RR, RL]` (the hardware order); WTW's policies use `[FL, FR, RL, RR]` (ISSUE-012) |
| RISK-02 | IsaacLab 3.0 URDF importer merges all fixed joints and ignores `dont_collapse` (feet would vanish). **Confirmed** in Isaac Sim 6.2's `isaacsim.asset.importer.urdf/.../urdf_utils.py::merge_fixed_joints` (no `dont_collapse` handling) | `tests/unit/test_urdf_tools.py`, `scripts/inspect_assets.py` |
| RISK-03 | Root velocity frame: IsaacGym root velocity = COM velocity; IsaacLab offers link and COM variants | parity test (ACCEPTANCE §2) |
| RISK-04 | Actuator-net input sign and history semantics (WTW: `q − q* + offset`, history never reset) | golden unit test + standing test |
| RISK-05 | Contact force semantics (sensor vs net contact tensor; current step vs history) | standing test Σ F_z ≈ m·g |
| RISK-06 | Friction/restitution combine mode must be `average` on robot and ground | material read-back test |
| RISK-07 | PhysX joint max velocity from URDF (28–50 rad/s) may clamp fast gaits differently than IsaacGym | S2a sets the PhysX limit to the URDF value (Go1 50/28/28, Mini Cheetah 40/40/26 rad/s, verified by `inspect_assets.py`), assuming IsaacGym did the same; compare training curves if they differ |
| RISK-08 | Global gravity randomization API is PhysX-specific | gravity read-back test |
| RISK-09 | Quaternion order: IsaacLab 3.0 = XYZW (same as IsaacGym); older docs and code assume WXYZ | `tests/unit/test_math_utils.py`, orientation_control and raibert golden tests |
| RISK-10 | Codex sandbox can't launch Isaac Sim | confirmed, see ISSUE-003 |
| RISK-11 | IsaacLab 3.0's URDF importer no longer replaces cylinder colliders with capsules (IsaacGym did, and WTW enables it). Go1: 4 hip cylinders; Mini Cheetah: 16 (hips, thighs, calves) | our URDF preprocessor writes each capsule as a cylinder body + 2 sphere caps tagged with `isaac:source_geometry` breadcrumb comments (format: `isaacsim.asset.exporter.urdf/.../urdf_writer.py`); the 6.2 importer turns them into a real `UsdGeom.Capsule` (`geometry_reconstruction.py::_reconstruct_capsule`). `inspect_assets.py` lists collider types. IsaacGym's exact capsule dimensions still to confirm. **Implemented in S1c** (`wtw_isaaclab/assets/urdf_tools.py`, default: capsule segment = cylinder length, switchable with `capsule_segment`); CPU tests green. The 6.2 importer does not actually rebuild them (ISSUE-008); **fixed in S2a** by `wtw_isaaclab/assets/usd_tools.py::rebuild_capsules`, verified on the GPU. **Dimension evidence (2026-12-12):** NVIDIA's legacy C++ Isaac Sim URDF importer (`isaac-sim/urdf-importer-extension`, `UrdfImporter.cpp::addCapsule`) sets the USD capsule `height` (straight segment) to the URDF cylinder `length` and `radius` to its radius, i.e. our default; IsaacGym's own importer is closed source, so this stays an inferred match. Consequence for Mini Cheetah: see ISSUE-010 |
| RISK-12 | IsaacLab 3.0 can fold the decimation loop into one physics call (`handles_decimation()`); WTW needs torque + lag every substep | sim test asserts `env._physics_handles_decimation is False` (PhysX: False; only Newton folds) |
| RISK-13 | WTW sets the payload with `set_actor_rigid_body_properties(..., recomputeInertia=True)`. IsaacGym is closed source and its docs only say "flag for recomputing inertia tensor on a mass change": it may scale the URDF inertia, or recompute it from the collision shapes (PhysX's `setMassAndUpdateInertia`). For Go1's merged base (4.801 kg) these differ a lot: URDF Iyy 0.0366 kg·m² vs. ≈0.062 kg·m² for a uniform box the size of the trunk collider (0.376 × 0.094 × 0.114 m) | S2c scales the URDF inertia by the mass ratio (IsaacLab's `recompute_inertia`), marked `# DEVIATION:`. Payload is -1..+3 kg on a 4.8 kg base, so the effect is bounded; revisit if trained gaits differ from WTW's in yaw/pitch response (S5 metrics) |

## Issues

## ISSUE-001: Codex plugin for Claude Code not installed; Node.js missing        [fixed]
- Found in: planning (build-loop prerequisites)
- Symptom: no `/codex:*` commands or `codex:codex-rescue` agent; `node`, `npm`, `codex` not on `PATH`. The only Codex binary was the ChatGPT app's bundled alpha build (`/usr/lib/chatgpt/resources/codex`, 0.177.0-alpha.2.1).
- Root cause: the plugin needs Node ≥ 18.18 and a `codex` binary on `PATH`; neither was installed.
- Fix: Node 24.24.0 official build (SHA-256 checked) unpacked to `~/.local/opt/node-v24.24.0-linux-x64` (link `~/.local/opt/node`); `npm install -g @openai/codex@0.177.3` into that folder; `claude plugin marketplace add openai/codex-plugin-cc --scope local` and `claude plugin install codex@openai-codex --scope local` (writes `.claude/settings.local.json`). No `sudo`, no shell-config edits.
- Verified by: `claude plugin list` → `codex@openai-codex 1.0.6, scope local, enabled`; `codex login status` → logged in. In-app check (`/codex:setup`) pending an app restart (ISSUE-002).

## ISSUE-002: Claude Code ignores `PATH` from project settings        [fixed; needs app restart]
- Found in: making `node`/`codex` visible to the plugin for this project only
- Symptom: with `"env": {"PATH": ...}` in `.claude/settings.local.json`, a test hook saw the other `env` values but the original `PATH`; the plugin's SessionEnd hook failed with `node: not found`.
- Root cause: Claude Code doesn't let settings override `PATH`.
- Fix: removed the `env` entry; linked `node` and `codex` into `~/.local/bin`, which Ubuntu's `~/.profile` adds to `PATH` for login shells (the Claude app takes its `PATH` from a login shell).
- Verified by: `env -i HOME=$HOME bash -lic 'command -v node codex'` → both found. The running app still has the old `PATH` until it is restarted.

## ISSUE-003: Codex's sandbox hides the GPU, so Codex can't run Isaac Sim        [fixed]
- Found in: probing `codex sandbox` (0.177.3) in workspace-write mode
- Symptom: inside the sandbox `/dev` has only `core fd full null ptmx pts random shm stderr stdin stdout tty urandom zero`; `torch.cuda.is_available()` → False; `nvidia-smi` fails. Writes outside the project folder (for example `~/.cache`) fail with "Read-only file system"; network is off.
- Root cause: Codex's Linux sandbox is bubblewrap with a synthetic `/dev`. Tried and refused: device files as extra writable roots ("Not a directory"), `/dev` as a writable root (`Can't mkdir /dev/.git`), the deprecated Landlock mode ("filesystem-restricted execution requires bubblewrap"). The plugin always starts Codex with `workspace-write`, with no option to change it.
- Fix: `tools/gpu_bridge.py`, a file-queue job runner. Codex submits `pytest`/project-script jobs; a server started outside Codex's sandbox runs them one at a time in its own bubblewrap jail that exposes the GPU (`--dev-bind /dev /dev`) while keeping the host read-only (project writable except `.git/` and `third_party/`, `HOME` → `.sim/home`, no network).
- Verified by: `pytest tests/unit/test_gpu_bridge.py` → 16 passed; the jail profile ran CUDA on the RTX 5080 with `~/.cache` blocked and no network; from inside Codex's sandbox the client can write the queue and reports a missing server with exit 3. The auto-mode safety check first blocked starting the server (it lets Codex-written code run outside Codex's sandbox); you approved it on 2026-12-12. End to end: `codex sandbox -c sandbox_mode=workspace-write -- python3 tools/gpu_bridge.py run -- .sim/scratch/isaac_probe.py` → Isaac Sim 6.2 booted on the RTX 5080 inside the jail, cube settled at z = 0.100 m, exit 0 in 4.5 s; `run -- pytest tests/unit -q` → 18 passed.

## ISSUE-004: Setup guide pinned the wrong Isaac Sim and torch versions        [fixed]
- Found in: setup, while reading the `v3.0.0` submodule's install docs
- Symptom: SETUP.md said Isaac Sim 6.0.1 + torch 2.10.0 (CUDA 12.8). IsaacLab `v3.0.0`'s `pyproject.toml` pins Isaac Sim 6.2.0.0, torch 2.11.0, torchvision 0.26.0 from the CUDA 13.0 index, warp 1.17.0.
- Root cause: the versions were taken from `~/Documents/symm-rl-isaaclab`, an earlier 3.0.0 pre-release fork, before the real tag was available locally.
- Fix: stopped the install after `conda create` (nothing beyond pip/setuptools had been installed), restarted with the pinned versions; SETUP.md, MIGRATION_PLAN.md, AGENTS.md, README updated. Also checked the APIs the plan relies on against the tag: `.torch` accessors, `*_index` writers, XYZW quaternions, `root_view.set_material_properties`, ArticulationData/ContactSensorData field names all match; gravity is set with `env.sim.physics_sim_view.set_gravity([...])`; new RISK-11 and RISK-12.
- Verified by: install logs in `.sim/setup_logs/`; `pip list` in the env after install.

## ISSUE-005: Isaac Sim couldn't write its cache and settings inside the runner's jail        [fixed]
- Found in: first end-to-end runner job (`.sim/setup_logs/08_bridge_probe.log`)
- Symptom: the job passed, but Kit logged `Failed to create local file data store at '.../site-packages/isaacsim/kit/cache/DerivedDataCache'` and `failed to open file '.../isaacsim/kit/data/Kit/IsaacLab/3.0/user.config.json'`.
- Root cause: Isaac Sim 6.2's pip build keeps its Kit cache, settings, and logs in `isaacsim/kit/{cache,data,logs}` inside the env (not under `HOME`), and the jail mounts the env read-only.
- Fix: `tools/gpu_bridge.py` finds those three folders in the env (`kit_writable_dirs`, resolving conda's `lib/python3.1 → python3.12` alias so they aren't bound twice) and binds them writable; two new unit tests.
- Verified by: `pytest tests/unit/test_gpu_bridge.py` → 18 passed; re-ran the runner job → no `[Error]` lines, `PROBE_OK`.

## ISSUE-006: WTW's step counts come from a float32 timestep, not exactly 0.02 s        [fixed]
- Found in: review of S1a (`wtw_isaaclab/config/wtw_cfg.py`, `tests/unit/wtw_ref.py`)
- Symptom: our config gave `max_episode_length = 1000`; the docs said 1000 too, with motor DR every 200 steps and gravity every 400.
- Root cause: WTW computes `self.dt = decimation * self.sim_params.dt`, and IsaacGym's `gymapi.SimParams.dt` is a C `float`, so it reads back as 0.004999999888241291 and `dt = 0.019999999552965164` s. Every `ceil(seconds / dt)` then rounds up one step: `max_episode_length` 1001 (episodes last 1002 steps), `rand_interval` 201, `gravity_rand_interval` 401 with the reset at 397. `int(10 / dt)` truncates, so command resampling stays at 500. The golden tests didn't catch it because the reference harness also used 0.02 s. This is inferred from IsaacGym's C struct type; IsaacGym can't run on this machine to confirm.
- Fix: `WtwCfg.dt` returns `decimation * float(np.float32(sim.dt))` (tagged `# WTW-QUIRK:`), and the reference harness computes dt the same way. Docs corrected (WTW_TRAINING_EXPLAINED §2, §8, §9, §10, §16.15; MIGRATION_PLAN env step). The env slice must take every WTW step count from `WtwCfg.dt`, never from IsaacLab's `step_dt`.
- Verified by: `tests/unit/test_config.py` asserts `cfg.dt == 4 * float(np.float32(0.005))`, `max_episode_length == 1001`, and the timeout boundary `[1000, 1001, 1002] → [False, False, True]` against WTW's own `check_termination`; all golden tests pass with the corrected dt on both sides (68 passed); command resampling still every 500 steps (`test_due_ids`).

## ISSUE-007: Isaac Sim segfaults at startup when sim tests run with `pytest -m sim`        [fixed]
- Found in: first GPU run of `tests/sim/test_urdf_capsules.py` (2026-12-12), command `python3 tools/gpu_bridge.py run -- pytest tests/sim/test_urdf_capsules.py -m sim -q`
- Symptom: exit 139 after 2-3 s, no test output; faulthandler shows the crash in `isaacsim/simulation_app/simulation_app.py:599 _start_app`, called from `launch_test_simulation()` at the test module's import.
- Root cause: Kit parses `sys.argv` when it starts. Under pytest, `sys.argv` still holds pytest's flags; Kit logs `Ill formed parameter: -m` / `Failed to parse command line arguments.` and then crashes. Reproduced without pytest by setting `sys.argv = ["pytest", "...", "-m", "sim", "-q"]` before `launch_test_simulation()` (`.sim/scratch/argv_diag.py`). The same test run without `-m sim` starts Kit fine. IsaacLab's own runner never passes `-m` unless a CI marker is set, which is why upstream doesn't hit it.
- Fix (S2a): `tests/sim/conftest.py` resets `sys.argv` to `[sys.argv[0]]` and starts the sim runtime once per pytest process, before any test module imports Kit-dependent code; test modules stop calling `launch_test_simulation()` themselves. Scripts must strip their own flags the same way (IsaacLab's `AppLauncher` pattern) before Kit starts.
- Verified by: `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q` → 5 passed in one process (S2a review, 2026-12-12). `pyproject.toml` `testpaths` is now `tests/unit`, so a bare `pytest` never starts Kit; `scripts/inspect_assets.py` resets `sys.argv` the same way.

## ISSUE-008: Isaac Sim 6.2's URDF importer silently skips capsule reconstruction        [fixed]
- Found in: the same GPU run, once Kit started (`.sim/scratch/capsule_diag.py`).
- Symptom: after conversion, `/go1_description/Geometry/base/FR_hip/capsule_FR_hip_0_body` is still a `UsdGeom.Cylinder` (plus two spheres); no `UsdGeom.Capsule` on any hip.
- Root cause: `geometry_reconstruction.py::_reconstruct_capsule` finds the prim named after each `<collision name=...>` and expects it to be a wrapper whose child is the geometry (`_find_geometry_child`). But `urdf_usd_converter/_impl/geometry.py::convert_geometry` defines the cylinder prim itself under that name, with no wrapper, so the lookup returns no child and the function returns False (logged only as a warning). Our breadcrumbs are in the right format; the round trip is broken in Isaac Sim 6.2 itself.
- Fix (S2a): our own post-conversion step, `wtw_isaaclab/assets/usd_tools.py::rebuild_capsules`, replaces each `capsule_*_{body,top_cap,bottom_cap}` triple with one `UsdGeom.Capsule` (radius, height, axis Z from the breadcrumb values, the body's transform, collision API and purpose kept). The URDF is converted with `run_asset_transformer=False`, so the output is one flat USD we can edit in place. The breadcrumbs stay in the URDF: if a later Isaac Sim fixes the importer, `rebuild_capsules` finds nothing to replace and the test still passes. Note: cylinder + 2 end spheres is the same solid as the capsule, so even the unfixed asset has the right shape; the fix only restores PhysX's analytic capsule contacts, as IsaacGym used.
- Verified by: `tests/sim/test_urdf_capsules.py` (Go1: 4 hip capsules r 0.046 m × h 0.04 m; Mini Cheetah: 16 capsules on hips, thighs and calves; no cylinder colliders; a second `rebuild_capsules` returns 0) and `scripts/inspect_assets.py --robot all` (every URDF primitive matched to one USD collider, no problems).

## ISSUE-009: Sim test runs exit 0 even when tests fail        [fixed 2026-12-12]
- Found in: review of S2b. Jobs `20261212-051740-3` (`1 failed, 16 passed`) and `20261212-051911-3` (`2 failed`) are recorded with `exit_code: 0`, so any check that trusts the exit code of `pytest tests/sim` reads a pass.
- Root cause (each step reproduced on the GPU with throwaway probes in `.sim/scratch/exitprobe/` and `exit_*_diag.py`):
  1. Kit owns the process exit. `tests/sim/conftest.py` starts it with `launch_test_simulation()`, which enters `launch_simulation` and never leaves it, so the process is ended by IsaacLab's atexit hook (`isaaclab_physx/app/kit_launcher.py:242`): `self._app.close(exit_code=1 if sys.last_exc is not None else 0)`. Kit's fast shutdown then terminates the process with that code; Python's own status is discarded.
  2. pytest hands back its status by `raise SystemExit(code)` in `pytest/__main__.py`. Kit only learns a status through its patched `sys.exit` (`omni/kit/app/_impl/__init__.py:283`, which calls `app.post_quit(status)`); a raised `SystemExit` bypasses it. Probes: `sys.exit(3)` exits 3, `raise SystemExit(5)` exits 0.
  3. So the code comes from `sys.last_exc` alone. pytest sets it only when a test's call phase raises an `Exception`, and deletes it at the start of every test call (`_pytest/runner.py:176-190`).
  Result: a run exits 1 only if the last test executed failed with an ordinary exception. Exit 0 for: a failure followed by any passing test (probe: fail then pass, exit 0), fixture errors and `pytest.fail()` (`Failed` is not an `Exception`), collection errors (should be 2) and "no tests ran" (should be 5). Scripts are unaffected: `launch_simulation` maps exceptions and `sys.exit(n)` to the right code (probe: `AssertionError` inside it exits 1).
- Fix (S2b-fixes): `tests/sim/conftest.py` holds the `launch_simulation` context itself, records the status in `pytest_sessionfinish`, and at exit closes the context with `SystemExit(status)`, the same path scripts use. Verified on a probe conftest: pass 0, fail-then-pass 1, fixture error + `pytest.fail` 1, collection error 2, nothing selected 5 (two rounds each).
- Interim: every S2a/S2b result in this log was confirmed from pytest's summary line, not from the exit code.
- Verified by: `tests/sim/test_exit_status.py` (pass 0, fail-then-pass 1, error-then-pass 1, collection error 2, nothing selected 5, forced hang 1), and through the runner: `case_fail.py case_pass.py` now reports exit=1 (job `20261212-064355-78406`).

## ISSUE-010: Mini Cheetah's opposing hip capsules overlap at every pose        [fixed 2026-12-12: filter is robot data in the asset]
- Found in: S2b standing test (Mini Cheetah legs folded before touching the ground).
- Root cause: Mini Cheetah's simple URDF gives each hip two short, wide cylinders (r 47.5 mm x L 10 mm, and r 42.5 mm x L 60 mm), with the left and right pivots only 98 mm apart. Turned into capsules whose straight segment equals the cylinder length (our rule, matching NVIDIA's legacy importer, see RISK-11), each capsule reaches 42.5-47.5 mm past the cylinder's end, into the opposite hip.
- Audit (`.sim/scratch/selfcollision_audit.py`, `hip_grid.py`; exact capsule distances, checked by hand for the rear pair):
  - At the standing pose, 8 collider pairs overlap, all of them left hip with right hip. Worst: rear 60 mm capsules, 46.7 mm (segments 38.3 mm apart, radii sum 85 mm); front, 26.8 mm. No other non-adjacent pair on either robot comes within 5 mm.
  - Over a 17x17 grid of both hips' abduction angles in +-0.8 rad: with our capsules, the hips overlap at 289/289 angle pairs (front 27.0 mm, rear 47.0 mm worst). With the URDF's true cylinders they never touch at the front and touch by at most 3.3 mm at the rear in 4/289 extreme combinations. With capsules whose total length equals the cylinder length they never touch (3.0 mm gap). So the contact is an artifact of the capsule sizing, not a real contact.
  - Go1: the hip collider centres are 184 mm apart; no hip-to-hip overlap under any sizing rule.
- PhysX confirmation (`.sim/scratch/hip_force_diag.py`, 4 envs, zero actions, 2 s): without the filter, hip-to-hip contact force peaks at 6,654 N (1,709 N after 2 s), the hip joints are pushed 1.5 rad (limit 1.6) and the base sinks to 0.07 m. With the filter, or with total-length capsules: 0 N, base at 0.26 m. Go1 without any filter: 0 N.
- Decision: keep one capsule rule for both robots and exclude just the two artificial pairs (FL_hip-FR_hip, RL_hip-RR_hip); every other self-collision stays on. WTW never trained Mini Cheetah, so there is no reference behaviour to match; IsaacGym with the same capsule rule would have had the same overlap.
- Fix (S2b-fixes): the pair list becomes robot data (`RobotSpec.filtered_collision_pairs`) baked into the cached USD by `build_robot_usd`, so every consumer (env, asset tests, inspection, later play/eval scripts) gets it; the hard-coded branch in `wtw_env.py` goes away.
- Verified by: `test_robot_assets` (the built USD carries exactly the spec's pairs; Go1 none), `test_filter_collision_pairs` (idempotent, rejects unknown bodies), `test_filtered_collision_pairs` (unit: names are URDF links, pairs not parent/child), and `test_standing` for both robots, which now also asserts no body except the feet carries more than 1 N while standing. `inspect_assets.py` lists the pairs.

## ISSUE-011: Kit can deadlock at shutdown after a startup race in its telemetry        [mitigated 2026-12-12: bounded by a watchdog; upstream race remains]
- Found in: ISSUE-009 probes. 2 of ~17 very short probe runs printed pytest's summary and then never exited (killed after 10 min). Not seen in the ~35 S2a/S2b sim and smoke jobs.
- Root cause (gdb on the hung process, job `20261212-062454-68180`):
  - Main thread: Kit's `SimulationApp.close` -> `_flush_stdio()` -> libc `fflush(NULL)`, blocked on the lock of one `FILE`.
  - That `FILE` is the pipe from `lscpu`, read by `omni.platforminfo` on a `carb.tasking` thread started by `omni.kit.telemetry` at startup. The reader holds the lock while blocked in `fgets`, waiting for output.
  - `lscpu` never runs: the helper process telemetry forked through `carb.launcher` is stuck in `fork()` -> OpenBLAS's pre-fork handler `blas_thread_shutdown_` -> `pthread_mutex_lock(server_lock)`. The helper has a single thread, so the lock was copied in the locked state from the parent (numpy's OpenBLAS was holding it when the helper was created) and can never be released.
  It is a race between Kit's startup telemetry and numpy's OpenBLAS, and only shows at shutdown, when `fflush(NULL)` touches the pipe. Kit has a shutdown watchdog, but it is armed only after `_flush_stdio()`. Telemetry is a hard dependency of IsaacLab's headless app file, so it cannot simply be removed.
- Mitigation (S2b-fixes): `tests/sim/conftest.py` arms `faulthandler.dump_traceback_later(timeout, exit=True)` just before closing Kit. Its timer runs on its own C thread, so it works while the main thread is blocked: on a hang it dumps every thread's stack and exits 1 instead of hanging. Verified by forcing the same deadlock (a thread holding a `FILE` lock): exit 1 after the timeout, with `_flush_stdio` on top of the main-thread stack. S3's training and eval scripts get the same guard.
- Verified by: `tests/sim/test_exit_status.py::test_exit_status[hang]` (forced deadlock exits 1 after the 10 s test timeout, with `Timeout (0:00:10)!` on stderr). Open: S3 scripts need the same guard.

## NOTE-S2c: Physics randomization landed; what each test proves        [2026-12-12]
- S2b's `core_cfg()` switch-off (a DEVIATION) is gone: the training tasks now run WTW's full physics DR; `WTW-*-Play-v0` run it off as WTW's `play.py` does.
- Read back from PhysX: per-env (f, f, r) on every shape; base mass = default + payload, with inertia × mass ratio (RISK-13); scene gravity via `PhysxManager.get_physics_sim_view().get_gravity()` through counters 396-402 (clear at 397, sample at 401).
- Physical effect: foot support = randomized total mass × 9.8 and × 8.8 under a +1 m/s² z offset, both within 3%.
- Friction combine mode: robot friction 0 against ground 1.0 under a 3 m/s² sideways load holds within 2.9 cm (Go1) and 1.9 cm (Mini Cheetah). This rules out "min" and "multiply" (they would give 0 and a ~1.5 m slide) but cannot separate "average" from "max"; "max" applies only if one material requests it, and neither does. The test uses a test-only stiff PD stance to isolate sliding from leg deflection.
- Scale check (2026-12-13, jobs `20261213-121115-5473`, `20261213-121139-8388`): 4096 envs with full DR, 50 steps, both robots run with no PhysX error or material warning (Go1 17 shapes, Mini Cheetah 21; one material per shape would have meant 70-86 k > 64 k, so materials are evidently shared per value). Throughput with another job on the GPU: Go1 102 k, Mini Cheetah 91 k env-steps/s.

## NOTE-S3: The released WTW policy was trained with a wider gravity range than WTW's public train.py        [2026-12-13]
- `runs/gait-conditioned-agility/pretrain-v0/train/025417.456545/parameters.pkl` (the run behind the released policy and behind the R2 learning curves in ACCEPTANCE_METRICS §3) differs from WTW's `scripts/train.py` @ 0e7236b, and from our `go1_cfg()`, in exactly one field our config has: `domain_rand.gravity_range` [-2, 2] instead of [-1, 1]. Its other extra keys (terrain, camera, unused `priv_observe_*` flags, legacy `num_lin_vel_bins`) are never read by WTW's env code; observation sizes match (70 / 2 / 30-step history).
- Decision: training defaults stay on WTW's code (`train.py`, ±1 m/s²), per AGENTS.md. `scripts/train.py --wtw_params <parameters.pkl>` reproduces the released run's config exactly, for learning-curve parity against R2; the parity evaluation of the released policy uses its own `parameters.pkl` like WTW's `play.py`.

## ISSUE-012: Port used the hardware joint order; WTW's policies use IsaacGym's sorted order        [fixed 2026-12-13]
- Found in: S3b, `scripts/eval_pretrained_wtw.py` (job of 2026-12-13, 256 envs, 20 s): WTW's released Go1 policy fails all 23 ACCEPTANCE §2 checks. Survival is 0 in every suite, and no env survives the 5 s settle window.
- Symptom (`.sim/scratch/parity_probe.py`, 32 envs, trot 1 m/s):
  - The robot rolls over sideways: mean |roll| is 1.0 rad before the fall, pitch 0.1 rad. Median time to fall is 1.4 s.
  - The fall is the same with WTW's deploy PD gains (20 / 0.5) instead of the actuator net (1.5 s), without lag (1.2 s), and with a zero velocity command (1.3 s).
  - With zero actions the robot stands for 3 s (roll 0.03 rad).
- Ruled out before the root cause (each probe kept in `.sim/scratch/`):
  - observation wiring: every obs slice equals an independent recomputation from raw sim state, within noise; the history is newest-last;
  - kinematics (`fk_probe.py`): every body matches numpy URDF forward kinematics to 0.001 mm at 16 random poses, with correct per-joint signs;
  - mass properties (`inertia_probe.py`): body masses, principal inertias and COMs equal the URDF. The base COM at 0 is WTW's own override, `props[0].com = com_displacements`;
  - torque saturation: none at the 33.5 N·m limit.
- Root cause: IsaacGym orders DOFs and bodies depth-first with sibling links sorted by name. For both robots that is `[FL, FR, RL, RR]`, the order every WTW policy reads and writes. The port used `[FR, FL, RR, RL]` (D7 in MIGRATION_PLAN, AGENTS.md), so the released policy got left and right swapped in its observations, its actions and its clock inputs. Evidence:
  1. WTW's deploy code lists the policy joints as `FL, FR, RL, RR` (`go1_gym_deploy/envs/lcm_agent.py:64`) and remaps the hardware order with `joint_idxs = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]` (`go1_gym_deploy/utils/cheetah_state_estimator.py:55`).
  2. WTW's raibert reward sets the nominal foot offsets `y = [+w/2, −w/2, +w/2, −w/2]`, so foot 0 is on the left. Its comment, "nominal positions: [FR, FL, RR, RL]" (`corl_rewards.py:168`), contradicts its own values, and it is the likely source of our mistake.
  3. Decisive test (`.sim/scratch/order_probe.py`, 64 envs, 10 s): with only the Go1 spec order patched to `[FL, FR, RL, RR]` in-process, the released policy passes every §2 threshold:
     - survival 1.0 in all suites;
     - `vx_err` 0.067 (trot 1 m/s) and 0.070 (trot 2 m/s);
     - `r_vxy` 0.935 (trot), 0.896 (pronk), 0.864 (bound), 0.794 (pace);
     - `r_wz` 0.87;
     - `r_cf` 0.95–0.97, `r_cv` 0.97–0.98;
     - contact agreement 0.90–0.95.
- Impact beyond the released policy:
  - In our own training, the raibert heuristic rewarded crossed feet: it placed foot 0 (FR) at +y. All S3a runs used this wrong target.
  - The gait *types* are unaffected: mirroring the order maps pronk, trot, bound and pace onto themselves, so WTW's swapped `pace`/`bound` category labels (WTW_TRAINING_EXPLAINED §5.2) stay as they were.
- Fix (S4a): set the RobotSpec order to `[FL, FR, RL, RR]` for both robots, correct the order-stating comments and tests, and add regression tests: the order itself, raibert foot 0 on the left, and the released policy surviving a short trot in the sim suite. Docs corrected on 2026-12-13: AGENTS.md, MIGRATION_PLAN D7 and §6, ACCEPTANCE §1, WTW_TRAINING_EXPLAINED §3.1, §5.2 and §16.
- Verified (Claude, 2026-12-13):
  - `scripts/eval_pretrained_wtw.py --strict` (job `20261213-130547-29977`, 256 envs, 20 s) passes all 23 §2 checks:
    - survival 1.0 in every suite;
    - `vx_err` 0.068 (trot 1 m/s) and 0.068 (trot 2 m/s);
    - `r_vxy` trot 0.952, pronk 0.907, bound 0.876, pace 0.806 (paper Table 4: 0.92 / 0.85 / 0.88 / 0.83; §2 uses fixed commands, not Table 4's in-distribution sampling);
    - `r_wz` 0.886;
    - `r_cf` 0.952–0.975, `r_cv` 0.967–0.980;
    - contact agreement 0.901–0.946.
  - Codex's run gave identical numbers.
  - `play.py` shows a periodic 3 Hz trot tracking 1.5 m/s within about 0.1 m/s.
  - 125 unit tests and 47 sim tests pass, including:
    - `test_policy_order.py`: the order is read from WTW's deploy file; raibert scores 0 at the nominal stance and −4w²·|scale| when mirrored;
    - `test_released_policy.py`: 16 envs, 3 s trot, survival 1.0, `r_vxy` ≥ 0.8.
  - Short S4a training runs: the raibert penalty at iteration 5 fell from −6.68 to −2.33 (Go1) and from −4.65 to −1.23 (Mini Cheetah).

## ISSUE-013: The forced-hang exit-status test timed out once in a full sim run        [open: monitoring]
- Found in: S3b review, full `pytest tests/sim -m sim` (job `20261213-124423-24314`). `test_exit_status[hang]` hit its 180 s subprocess timeout, where the 10 s watchdog should have ended the child with exit 1. The other 45 tests passed.
- Not reproduced: the same case passed 3 of 3 times alone (12 s each), and the full suite passed in the S3a review an hour earlier.
- Root cause: unknown. `subprocess.run(..., timeout=180)` raises before the child's output is printed, so the failure left no evidence. Hypothesis to check: the child hung *before* the watchdog was armed (during Kit startup or the test body), for example the ISSUE-011 fork race in a different place.
- Next step (S4a): make the test print the child's partial stdout/stderr on timeout, so the next occurrence shows where it hung.
