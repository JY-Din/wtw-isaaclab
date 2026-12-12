# Codex brief S2c: WTW physics domain randomization and Play variants

TASK: Implement WTW's physics randomization in the IsaacLab env, exactly as WTW's
`go1_gym/envs/base/legged_robot.py` does it with `scripts/train.py` settings:
- per-environment friction and restitution on every robot collision shape;
- a random base payload;
- the global gravity schedule, including its startup quirk.

Then turn it on in the training configs (removing S2b's `core_cfg` switch-off), and add Play
variants matching WTW's `scripts/play.py`. Add tests that read every randomized quantity back from
PhysX, plus physical checks that the values actually change the dynamics.

CONTEXT:
- Repo: WTW (IsaacGym) port to IsaacLab v3.0.0 / Isaac Sim 6.2.0. Read `AGENTS.md` first; its rules apply.
- Spec: `third_party/walk-these-ways` (read-only). Read these parts of `go1_gym/envs/base/legged_robot.py`:
  - `_init_custom_buffers__` (~1260): buffers.
  - `_create_envs` (~1481-1570): order is `_init_custom_buffers__`, then
    `_randomize_rigid_body_props(all)`, then `_randomize_gravity()`, then per env
    `_process_rigid_shape_props`, `_process_rigid_body_props`, `set_actor_rigid_body_properties(..., recomputeInertia=True)`.
  - `_randomize_rigid_body_props` (~611), `_process_rigid_shape_props` (~563), `_process_rigid_body_props` (~667).
  - `_randomize_gravity` (~546).
  - `_post_physics_step_callback` (~679-710): the gravity schedule.
  - `_init_buffers` (~1123, line ~1168 resets `gravity_vec` after env creation).
  - `scripts/play.py` lines 48-73.
- Our env: `wtw_isaaclab/envs/wtw_env.py`:
  - `_init_buffers` creates `payloads`, `friction_coeffs` (N,4), `restitutions` (N,4), `gravity_vec`, then calls
    the stub hooks `_randomize_rigid_shape_props`, `_randomize_base_mass`, `_update_gravity`. These
    raise `NotImplementedError` when their flags are on.
  - `_get_dones` calls `_update_gravity()` after `_randomize_dof_props`, which matches WTW's callback order.
  - `projected_gravity` already uses `gravity_vec`.
  - The privileged (critic) observation already reads `friction_coeffs[:, :1]` and
    `restitutions[:, :1]` through `wtw_isaaclab/envs/observations.py`.
- Configs:
  - `wtw_isaaclab/config/wtw_cfg.py` (pure): `go1_cfg()`, `mini_cheetah_cfg()`; properties
    `gravity_rand_interval` (401) and `gravity_rand_duration` (397).
  - `wtw_isaaclab/envs/wtw_env_cfg.py`: `core_cfg()` turns physics DR off (S2b DEVIATION); `go1_env_cfg.py`
    and `mini_cheetah_env_cfg.py` use it.
  - `wtw_isaaclab/__init__.py`: gym registration.
- IsaacLab API reference (read-only, the installed version): `third_party/IsaacLab/source/`:
  - Materials: `isaaclab_physx/isaaclab_physx/envs/mdp/events.py::randomize_rigid_body_material`. It uses
    `asset.root_view.get_material_properties()` / `set_material_properties(materials, env_ids)`, CPU
    warp arrays of shape (N, num_shapes, 3) = (static friction, dynamic friction, restitution).
  - Mass: `isaaclab/isaaclab/envs/mdp/events.py::randomize_rigid_body_mass`. It uses
    `asset.data.body_mass` / `body_inertia`, `set_masses_index`, `set_inertias_index`, and
    `recompute_inertia` scales inertia by the mass ratio.
  - Gravity: `isaaclab_physx/isaaclab_physx/physics/physx_manager.py::PhysxManager.set_gravity`, and
    `randomize_physics_scene_gravity` in the PhysX events file.
  Check exact signatures in the source; don't rely on memory.

CHANGES:

1. New pure module `wtw_isaaclab/envs/domain_rand.py` (no isaaclab/isaacsim/omni/pxr/carb imports).
   Do not add it to the sim-module allowlist in `test_no_sim_imports.py`: it must pass as a pure module.
   - `gravity_events(counter: int, interval: int, duration: int) -> list[str]`: WTW's two checks, in
     WTW's order. Return `["sample"]` if `counter % interval == 0`, and append `"clear"` if
     `int(counter - duration) % interval == 0`. This is Python modulo, so negatives wrap as in WTW.
   - `total_gravity(offset: Tensor) -> Tensor`: `offset + [0, 0, -9.8]` (m/s²). `# WTW-QUIRK:` -9.8,
     not the config's -9.81.
   - `material_table(friction: Tensor, restitution: Tensor, num_shapes: int) -> Tensor`: (N, S, 3)
     with static = dynamic = friction[i] and restitution[i] for every shape of env i.
   - Anything else that is pure arithmetic (e.g. inertia scaling by mass ratio). Google docstrings with units.

2. `wtw_env.py`: replace the three stubs with WTW's behaviour.
   a. Sampling, mirroring `_randomize_rigid_body_props`, in WTW's order (payload, COM, friction,
      restitution), each as `torch.rand(n[, 1]) * (max - min) + min` on the env device:
      - `randomize_base_mass`: `payloads[env_ids]` ~ U(`added_mass_range`) kg.
      - `randomize_friction`: `friction_coeffs[env_ids, :]` = one U(`friction_range`) value per env,
        broadcast over the 4 columns.
      - `randomize_restitution`: the same for `restitutions` with `restitution_range`.
      With a flag off, the buffer keeps its nominal value: payload 0, friction 1, restitution 0.
   b. Applying, once at startup (WTW keeps `randomize_rigids_after_start = False`):
      - Materials: every collision shape of env i gets (friction_coeffs[i, 0], friction_coeffs[i, 0],
        restitutions[i, 0]), via `root_view.set_material_properties` with CPU tensors. The robot and
        ground materials use combine mode "average" (IsaacGym's PhysX default; already set on spawn
        and ground in `wtw_env_cfg.py`). The physical test in 6d checks that materials created by the
        tensor API also combine by average.
      - Base mass: base mass = default base mass + payload. Base inertia is scaled by
        (new mass / default mass). Other bodies are unchanged. Mark it
        `# DEVIATION: IsaacGym's recomputeInertia semantics are closed source; we scale the URDF inertia by the mass ratio (IsaacLab's recompute_inertia).`
        Keep the existing base-COM-at-zero quirk.
      - Only call PhysX when a flag is on. Nominal values come from the spawn config.
   c. Gravity, mirroring `_randomize_gravity` with a new `_set_gravity(offset: Tensor | None = None)`:
      - offset given: `gravities[:] = offset`;
      - else if `randomize_gravity`: sample one U(`gravity_range`) 3-vector shared by all envs into `gravities[:]`;
      - then in both cases, total = `total_gravity(gravities[0])`, `gravity_vec[:] = total / |total|`,
        and push `total` to PhysX with `PhysxManager.set_gravity`.
      Add `gravities` (N,3) zeros to the buffers.
   d. Startup order, as in WTW's `_create_envs` + `_init_buffers`: sample (2a), apply (2b), call
      `_set_gravity()`, then reset `gravity_vec` to (0,0,-1). Mark that last step
      `# WTW-QUIRK: _init_buffers resets gravity_vec after _create_envs randomized gravity, so the physics gravity is perturbed while observations report nominal gravity until the first gravity event.`
   e. Schedule: in `_update_gravity()` (already called from `_get_dones`), walk
      `gravity_events(self.common_step_counter, cfg.gravity_rand_interval, cfg.gravity_rand_duration)`.
      "sample" calls `_set_gravity()`; "clear" calls `_set_gravity(zeros(3))`. Both fire even when
      `randomize_gravity` is off, as in WTW (the result is then nominal gravity). `# WTW-QUIRK:` the
      counter is global and the offset is shared by every env.
   f. Unsupported flags raise `NotImplementedError` at construction, with a one-line reason. WTW's
      `train.py` keeps all of these off:
      - `randomize_rigids_after_start` (re-sampling materials every reset would exceed PhysX's 64,000-material limit);
      - `randomize_com_displacement`;
      - `randomize_friction_indep`;
      - `push_robots`.
      `randomize_ground_friction` is a documented no-op: `# WTW-QUIRK: WTW sets this flag but no code
      reads it`. Don't raise for it.
   g. Where WTW's callback calls `_teleport_robots`, add
      `# DEVIATION: not ported; robots on an infinite plane never reach a terrain edge.`

3. Configs:
   - Delete `core_cfg()`. `Go1EnvCfg` uses `go1_cfg()`, `MiniCheetahEnvCfg` uses `mini_cheetah_cfg()`,
     with full DR as in WTW.
   - Add pure `play_cfg(cfg: WtwCfg) -> WtwCfg` in `wtw_cfg.py`. It applies `scripts/play.py` lines 48-73
     to a copy:
     - all the `randomize_*` flags it turns off, plus `push_robots`;
     - `env.num_envs = 1`;
     - `lag_timesteps = 6` and `randomize_lag_timesteps = True`;
     - Go1 `control_type = "actuator_net"`.
     Ignore WTW's terrain and recording keys and flags our config doesn't have (list them in a comment).
     Mini Cheetah keeps `"P"`: `# DEVIATION: WTW's play script forces actuator_net because it only ships Go1's network.`
   - `Go1PlayEnvCfg` and `MiniCheetahPlayEnvCfg`, registered as `WTW-Go1-Play-v0` and `WTW-MiniCheetah-Play-v0`.
   - `scripts/smoke_test.py`: add `--play` to run the Play task.

4. Existing tests keep their assertions. `tests/sim/test_env.py`'s `scene` fixture now builds envs with
   physics DR explicitly off (friction, restitution, base mass, gravity), through a small helper in the
   test file, so the existing nominal-physics checks stay valid. Don't loosen any tolerance.

5. Unit tests (CPU, seconds):
   - `gravity_events` against WTW's literal expressions for every counter 0..2500 with 401/397. Also
     the resulting timeline: "clear" at 397, 798, 1199, ...; "sample" at 401, 802, ...; never both at
     once for these values.
   - `total_gravity` and the unit `gravity_vec`; `material_table` values and shape; the inertia helper.
   - `play_cfg`: every override above, and that the input config is not modified. Training
     `go1_cfg()` / `mini_cheetah_cfg()` DR flags still match WTW's `train.py` (extend `test_config.py`
     if it doesn't cover them).

6. Sim tests in a new `tests/sim/test_domain_rand.py`. Use 8 envs with DR on and a fixed seed, both
   robots where it applies:
   a. Materials: `root_view.get_material_properties()` gives, for each env, the same (f, f, r) on every
      shape, equal to `friction_coeffs[i, 0]` and `restitutions[i, 0]`, within range, and not all
      equal across envs. The critic observation equals the WTW-normalized friction and restitution.
   b. Mass: base mass = default + payload, payload within range, other bodies unchanged, base
      inertia = default × ratio. Physically: with gravity DR off, the summed foot support while
      standing (as in `test_standing`) equals (randomized total mass) × 9.8 within 3%.
   c. Gravity:
      - Startup quirk: `gravities` are nonzero and identical across envs, while `gravity_vec` is (0,0,-1).
      - Schedule: set `common_step_counter` just before 397 and 401 and step through. `gravities` and
        `gravity_vec` change exactly at the counters `gravity_events` gives.
      - Physical: `_set_gravity(tensor([0, 0, 1.0]))`, stand 2 s with mass DR off. Foot support ≈
        total mass × 8.8 within 3%, and the policy observation's projected gravity equals
        `quat_rotate_inverse(base_quat, gravity_vec)`.
   d. Combine mode: set friction 0 on every robot shape (through the same material path),
      `_set_gravity(tensor([3.0, 0, 0]))` (3 m/s² sideways), zero actions, 1 s. Base xy drift < 0.05 m.
      Under "average" with the ground's 1.0 the effective coefficient is 0.5 > 0.31 needed, so the
      robot holds. Under "min" or "multiply" it would be 0 and the robot would slide about 1.5 m.
   e. Play tasks: `gym.make` of both Play IDs gives 1 env, nominal materials (1, 1, 0), payload 0, and
      gravity (0, 0, -9.8) after 450 steps (past a full schedule period).
   f. Unsupported flags raise `NotImplementedError` at construction.

CONSTRAINTS:
- The GPU is shared with someone else's training. Keep every GPU job at `num_envs <= 256`. The
  reviewer runs the 4096-env scale check (PhysX's 64,000-material limit) separately.
- Change only:
  - `wtw_isaaclab/envs/{wtw_env,wtw_env_cfg,go1_env_cfg,mini_cheetah_env_cfg}.py`
  - new `wtw_isaaclab/envs/domain_rand.py`
  - `wtw_isaaclab/config/wtw_cfg.py`, `wtw_isaaclab/__init__.py`
  - `scripts/smoke_test.py`
  - `tests/unit/{test_config.py,test_no_sim_imports.py}` and new `tests/unit/test_domain_rand.py`
  - `tests/sim/test_env.py` and new `tests/sim/test_domain_rand.py`
- Don't edit `docs/`, `tools/`, or anything in `third_party/`. No new dependencies. Don't commit, push,
  create branches or touch git config.
- Keep every existing test; don't weaken or skip any. Mark each reproduced quirk `# WTW-QUIRK:` and each
  intentional difference `# DEVIATION:`.
- Python 3.12, PEP 604 types, Google-style docstrings with SI units.

TESTS (report pytest summary lines, not just exit codes; sim runs now exit non-zero on failure):
- `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`
- `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q`
- `python3 tools/gpu_bridge.py run -- scripts/smoke_test.py --robot go1 --num_envs 64`
- `python3 tools/gpu_bridge.py run -- scripts/smoke_test.py --robot mini_cheetah --num_envs 64`
- `python3 tools/gpu_bridge.py run -- scripts/smoke_test.py --robot go1 --num_envs 16 --play`
If the GPU runner reports no server, say so and do the CPU work.

DONE WHEN:
- All unit and sim tests pass, including every check in 5 and 6.
- No `NotImplementedError` stub remains for friction, restitution, base mass or gravity.
- Training configs run with WTW's full DR. Play configs run with it off.
- `git status` shows changes only in the files listed under CONSTRAINTS.

REPORT BACK: files changed; each command with its pytest summary line; anything skipped, uncertain or
different from this brief. In particular, report the tensor-API material behaviour (6d result) and
whether `PhysxManager` exposes a gravity getter.
