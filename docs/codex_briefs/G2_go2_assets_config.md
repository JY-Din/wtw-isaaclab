# G2: Unitree Go2 as a third robot (assets, config, task, tests)

TASK: Add the Unitree Go2 to the framework beside Go1 and Mini Cheetah: vendored assets, a robot spec, a config, registered tasks, `--robot go2` in the training-side scripts, and tests. No evaluation code in this slice (that is G3).

CONTEXT:
- Repo: port of Walk-These-Ways (WTW) to IsaacLab 3.0, Python 3.12. Read `AGENTS.md` first and follow it, in particular the new rules about `third_party/walk-these-ways-go2`. Plan: `docs/MIGRATION_PLAN.md` §13.
- Reference: `third_party/walk-these-ways-go2` @ `d003207` (a public fork of WTW; partial checkout). Its training code equals WTW's (`third_party/walk-these-ways` @ `0e7236b`) except for the Go2 config, so the env, rewards, curriculum and learner need no change. Read the fork's files as text only. Do not import or run them, do not load its `.pkl`, `.pt` or `.jit` files in this slice, and run any Python that reads its files with `python -I`.
- What the fork does for Go2 (verified by reading it):
  - `go2_gym/envs/go2/go2_config.py`: URDF `resources/robots/go2/urdf/go2.urdf`; start position z 0.34 m (line 11); default joint angles identical to Go1's (hip ±0.1, thigh 0.8 front / 1.0 rear, calf −1.5 rad); `stiffness = {'joint': 25.}`, `damping = {'joint': 0.6}` (lines 31–32); `num_envs = 4096` (line 74); `foot_name = "foot"`, `penalize_contacts_on = ["thigh", "calf"]`, `terminate_after_contacts_on = ["base"]`, `self_collisions = 0`: all as Go1.
  - `scripts/train.py`: WTW's `train_go1` with `config_go2(Cfg)` (line 19). Line 32 sets `Cfg.control.control_type = "actuator_net"`, and `go2_gym/envs/base/legged_robot.py:1239` loads `resources/actuator_nets/unitree_go1.pt`. So **the Go2 is trained with Go1's actuator network**, and stiffness/damping are unused in training. The fork's `unitree_go1.pt` is byte-identical to the one we already vendor.
  - `go2.urdf`: 15.019 kg in total. Revolute joints have Go1's names (`FL_hip_joint` …). Fixed joints with `dont_collapse="true"`: `Head_upper_joint`, `Head_lower_joint` and the four `*_foot_joint`. Other fixed joints (`*_calflower_joint`, `*_calflower1_joint`, `imu_joint`, `radar_joint`) collapse. Collisions: base box; `Head_upper` cylinder (r 0.05, l 0.09); `Head_lower` sphere; hips cylinder (r 0.046, l 0.04); thighs box; calves one cylinder each plus the two `calflower` cylinders that merge into the calf; feet sphere r 0.022. Meshes are `../dae/*.dae` (7 files, 26 MB), visual only.
  - Joint limits (lower, upper, effort, velocity): hip ±1.0472, 23.7, 30.1; thigh front −1.5708…3.4907, rear −0.5236…4.5379, 23.7, 30.1; calf −2.7227…−0.83776, 35.55, 20.07.
- Relevant files here:
  - `scripts/copy_wtw_assets.py` - vendors WTW assets into `wtw_isaaclab/assets/data/`, merges fixed joints with `merge_fixed_joints`, writes `MANIFEST.json`.
  - `wtw_isaaclab/assets/specs.py` - `RobotSpec`, `GO1`, `MINI_CHEETAH`, `get_spec`.
  - `wtw_isaaclab/assets/urdf_tools.py`, `usd_tools.py`, `robots.py` - URDF merge and capsule encoding, USD repair, articulation config. Generic per spec.
  - `wtw_isaaclab/config/wtw_cfg.py` - `go1_cfg()`, `mini_cheetah_cfg()`, `play_cfg()`, `validate_robot()`.
  - `wtw_isaaclab/envs/go1_env_cfg.py`, `mini_cheetah_env_cfg.py`, `wtw_isaaclab/__init__.py` - env configs and task registration.
  - `scripts/train.py`, `play.py`, `smoke_test.py`, `inspect_assets.py` - robot selection.
  - Tests: `tests/unit/test_asset_data.py`, `test_urdf_tools.py`, `test_config.py`, `test_train_config.py`, `test_no_sim_imports.py`; `tests/sim/test_robot_assets.py`, `test_urdf_capsules.py`, `test_env.py`, `test_domain_rand.py`.

CHANGES:
1. `scripts/copy_wtw_assets.py`: also vendor Go2 from `third_party/walk-these-ways-go2`.
   - Copy `resources/robots/go2/urdf/go2.urdf` to `go2/urdf/go2.urdf`, every mesh it references to `go2/dae/…` (keeping the relative layout so the URDF's paths stay valid), and the fork's `LICENSE` to `LICENSES/walk-these-ways-go2/LICENSE`.
   - Generate `go2/urdf/go2_wtw.urdf` with `merge_fixed_joints`, keeping exactly the fixed joints that carry `dont_collapse="true"` in the Go2 URDF (`Head_upper_joint`, `Head_lower_joint`, `*_foot_joint`). Same `# WTW-QUIRK:` as Go1: IsaacGym collapses every other fixed joint.
   - Every collision cylinder becomes a capsule group exactly as for Go1 (IsaacGym's `replace_cylinder_with_capsule = True`, same `capsule_segment` default). Expect 17: four hips, three per calf after the merge, one `Head_upper`. Boxes and spheres are unchanged. If the tool cannot convert a cylinder, fix the tool generically; do not special-case Go2.
   - `MANIFEST.json`: keep `wtw_commit`; add `go2_commit` (the submodule's HEAD); give every Go2 entry `"repo": "walk-these-ways-go2"` so its `source` resolves against that submodule. Existing entries stay byte-identical.
   - The script must run as `~/miniconda3/envs/wtw-isaaclab/bin/python -I scripts/copy_wtw_assets.py` and leave the Go1 and Mini Cheetah outputs byte-identical (the existing checksum test proves it).
2. `wtw_isaaclab/assets/specs.py`: `GO2 = RobotSpec("go2", DATA / "go2/urdf/go2_wtw.urdf", actuator_net=DATA / "actuator_nets/unitree_go1.pt")`, with a `# GO2-REF:` comment citing `scripts/train.py:32` and `go2_gym/envs/base/legged_robot.py:1239`. `get_spec` knows it. If a spec needs to name bodies beyond base, legs and feet (the two head bodies), add a field with a default that keeps Go1 and Mini Cheetah unchanged.
3. `wtw_isaaclab/config/wtw_cfg.py`:
   - `go2_cfg()`: the fork's public training config. It equals `go1_cfg()` except `env.num_envs = 4096`, `control.stiffness = {'joint': 25.0}` and `control.damping = {'joint': 0.6}` (`# GO2-REF:` with the fork's lines; the gains are unused while `control_type == "actuator_net"`). Start height stays 0.34 m and the default angles stay Go1's.
   - `robot_cfg(name: str) -> WtwCfg`: one lookup for `"go1"`, `"mini_cheetah"`, `"go2"` (ValueError on an unknown name). Use it in `scripts/train.py` in place of the inline dict. Leave `wtw_isaaclab/eval/config.py` alone (G3).
   - `play_cfg` and `validate_robot` must behave for Go2 as for Go1 (actuator network).
4. `wtw_isaaclab/envs/go2_env_cfg.py` with `Go2EnvCfg` and `Go2PlayEnvCfg`, and tasks `WTW-Go2-v0` and `WTW-Go2-Play-v0` in `wtw_isaaclab/__init__.py`.
5. Scripts: accept `--robot go2` in `scripts/train.py`, `play.py`, `smoke_test.py` and `inspect_assets.py`, with the task name and run directory (`runs/go2/...`) following the robot. In `train.py`, `--wtw_params` stays allowed for Go2 and keeps its current loader, and the existing guard that refuses Mini Cheetah for a legacy WTW export stays as it is; do not add Go2 resume-from-export logic (G3).
6. Tests (extend the existing parametrizations; keep Go1 and Mini Cheetah cases as they are):
   - `tests/unit/test_asset_data.py`: manifest covers the Go2 files, `go2_commit` starts with `d003207`, Go2 sources compare against the Go2 submodule when it is present; the merge is reproducible for `GO2` with its keep patterns; policy order and limits for `GO2` (effort `[23.7, 23.7, 35.55]`, velocity `[30.1, 30.1, 20.07]` per leg); `GO2.actuator_net` is Go1's file.
   - `tests/unit/test_urdf_tools.py`: the merged Go2 URDF has exactly 19 links (base, `Head_upper`, `Head_lower`, and hip, thigh, calf, foot per leg), total mass 15.019 kg within 1e-6 relative to the source URDF's sum, 17 capsule groups, and each calf carries three of them.
   - `tests/unit/test_config.py`: `go2_cfg()` differs from `go1_cfg()` in exactly the three fields above; `robot_cfg` returns each robot's config and rejects unknown names.
   - `tests/unit/test_train_config.py`: `--robot go2` resolves `WTW-Go2-v0`, a `runs/go2/...` run directory and `run_info.json` robot `go2`.
   - `tests/unit/test_no_sim_imports.py`: still passes with the new module (the env cfg module may import isaaclab like its siblings; follow how the test treats them).
   - `tests/sim/test_robot_assets.py`: add `GO2` (19 bodies including the two head bodies, 12 joints in policy order, total mass and limits equal to the URDF). `tests/sim/test_urdf_capsules.py`: add `GO2` with 17 capsules; the test currently takes one radius per robot, so generalize it to check each capsule against its source cylinder. `tests/sim/test_env.py` and `tests/sim/test_domain_rand.py`: wherever tests are parametrized over env configs, add `Go2EnvCfg`. Standing test minimum base height for Go2: 0.25 m, as Go1 (same leg lengths and default angles). If Go2 does not hold 0.25 m, report the measured height; do not lower the bound.
   - Mark sim tests `@pytest.mark.sim` as the others are.

CONSTRAINTS:
- Files you may change: the ones named in CHANGES, generated files under `wtw_isaaclab/assets/data/` (written by the copy script only), and the tests listed. If the generic URDF/USD tools need a fix for Go2's geometry, `wtw_isaaclab/assets/urdf_tools.py`, `usd_tools.py` and `robots.py` are in scope.
- Out of scope: everything under `wtw_isaaclab/eval/`, `wtw_isaaclab/learn/`, `wtw_isaaclab/envs/wtw_env.py`, `rewards.py`, `commands.py`, `curriculum.py`; `scripts/evaluate.py`, `check_curves.py`, `eval_pretrained_wtw.py`; all docs; `tools/gpu_bridge.py`.
- Never modify anything under `third_party/`. Do not read the fork's `runs/` files in this slice.
- No new dependencies. Don't commit, push, stage, branch or edit git config.
- Go1 and Mini Cheetah behavior must not change: their vendored files, configs, tasks and tests stay as they are.
- Pure modules and unit tests must not import `isaaclab`, `isaacsim`, `omni`, `pxr` or `carb`.
- Match the existing style: compact code, Google-style docstrings with SI units, `# WTW-QUIRK:` / `# DEVIATION:` / `# GO2-REF:` markers.

TESTS:
- Run `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` and make it pass (baseline: 313 passed).
- Sim tests: try `python3 tools/gpu_bridge.py run -- pytest tests/sim/test_robot_assets.py tests/sim/test_urdf_capsules.py -m sim -q`. The GPU runner is probably not running; if it reports no server, say so in your report and stop there. Claude runs the sim tests.

DONE WHEN:
- `python -I scripts/copy_wtw_assets.py` regenerates `wtw_isaaclab/assets/data/` with Go2 added and every earlier file unchanged.
- `get_spec("go2")`, `go2_cfg()`, `robot_cfg("go2")`, `Go2EnvCfg` and the two tasks exist, and `scripts/train.py --robot go2` resolves its configuration without starting the simulator in the unit test.
- The unit suite passes, with the new Go2 cases in it.

REPORT BACK: the files you changed, the commands you ran with their results, the number of capsules created for Go2 and any cylinder not converted, and anything you skipped or weren't sure about.
