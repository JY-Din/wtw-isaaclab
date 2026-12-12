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
| RISK-01 | IsaacLab joint order is breadth-first; WTW needs `[FR, FL, RR, RL]` depth-first | `tests/sim/test_joint_order.py` |
| RISK-02 | IsaacLab 3.0 URDF importer merges all fixed joints and ignores `dont_collapse` (feet would vanish). **Confirmed** in Isaac Sim 6.2's `isaacsim.asset.importer.urdf/.../urdf_utils.py::merge_fixed_joints` (no `dont_collapse` handling) | `tests/unit/test_urdf_tools.py`, `scripts/inspect_assets.py` |
| RISK-03 | Root velocity frame: IsaacGym root velocity = COM velocity; IsaacLab offers link and COM variants | parity test (ACCEPTANCE §2) |
| RISK-04 | Actuator-net input sign and history semantics (WTW: `q − q* + offset`, history never reset) | golden unit test + standing test |
| RISK-05 | Contact force semantics (sensor vs net contact tensor; current step vs history) | standing test Σ F_z ≈ m·g |
| RISK-06 | Friction/restitution combine mode must be `average` on robot and ground | material read-back test |
| RISK-07 | PhysX joint max velocity from URDF (28–50 rad/s) may clamp fast gaits differently than IsaacGym | `inspect_assets.py` prints the PhysX limit; compare training curves if they differ |
| RISK-08 | Global gravity randomization API is PhysX-specific | gravity read-back test |
| RISK-09 | Quaternion order: IsaacLab 3.0 = XYZW (same as IsaacGym); older docs and code assume WXYZ | `tests/unit/test_math_utils.py`, orientation_control and raibert golden tests |
| RISK-10 | Codex sandbox can't launch Isaac Sim | confirmed, see ISSUE-003 |
| RISK-11 | IsaacLab 3.0's URDF importer no longer replaces cylinder colliders with capsules (IsaacGym did, and WTW enables it). Go1: 4 hip cylinders; Mini Cheetah: 16 (hips, thighs, calves) | our URDF preprocessor writes each capsule as a cylinder body + 2 sphere caps tagged with `isaac:source_geometry` breadcrumb comments (format: `isaacsim.asset.exporter.urdf/.../urdf_writer.py`); the 6.2 importer turns them into a real `UsdGeom.Capsule` (`geometry_reconstruction.py::_reconstruct_capsule`). `inspect_assets.py` lists collider types. IsaacGym's exact capsule dimensions still to confirm. **Implemented in S1c** (`wtw_isaaclab/assets/urdf_tools.py`, default: capsule segment = cylinder length, switchable with `capsule_segment`); CPU tests green; GPU import check `tests/sim/test_urdf_capsules.py` written, not yet run (GPU busy, 2026-12-12) |
| RISK-12 | IsaacLab 3.0 can fold the decimation loop into one physics call (`handles_decimation()`); WTW needs torque + lag every substep | sim test asserts `env._physics_handles_decimation is False` (PhysX: False; only Newton folds) |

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
