# AGENTS.md: rules for coding agents in this repo

This repo ports Walk-These-Ways (WTW, IsaacGym) to IsaacLab v3.0.0 / Isaac Sim 6.2.0 (torch 2.11, CUDA 13.0).
Ignore `third_party/IsaacLab/AGENTS.md`: it is for contributors to IsaacLab itself, and nothing under `third_party/` is edited here.
Read `docs/WTW_TRAINING_EXPLAINED.md` (the behavior to replicate) and `docs/MIGRATION_PLAN.md` (the architecture) before changing code.

## Fidelity rules
- **WTW's code is the spec.** Reference checkout (read-only submodule): `third_party/walk-these-ways` @ `0e7236b`. When in doubt, match `go1_gym/envs/base/legged_robot.py`, `corl_rewards.py`, `curriculum.py`, and `go1_gym_learn/ppo_cse/*` exactly, including the quirks listed in WTW_TRAINING_EXPLAINED §16. Mark each reproduced quirk with a `# WTW-QUIRK:` comment.
- **Joint and foot order is `[FL, FR, RL, RR]`** (hip, thigh, calf per leg): IsaacGym's order, which WTW's policies use (ISSUE-012; evidence: `go1_gym_deploy/envs/lcm_agent.py:64` and `utils/cheetah_state_estimator.py:55`). The Unitree hardware order `[FR, FL, RR, RL]` is *not* the policy order. Never rely on IsaacLab's default ordering; resolve joints and bodies by explicit name lists with `preserve_order=True`.
- **Quaternions are XYZW in IsaacLab 3.0** (the same as IsaacGym). Do not add WXYZ conversions. Quaternion helpers live in pure-torch `wtw_isaaclab/envs/math_utils.py` (IsaacGym `torch_utils` semantics plus WTW's `quat_apply_yaw`); a sim test cross-checks them against `isaaclab.utils.math`.
- IsaacLab 3.0 asset/sensor data are warp-backed: read tensors via `.torch` (for example `robot.data.joint_pos.torch`). Writers are `*_index` methods (`write_joint_position_to_sim_index`, `set_joint_effort_target_index`, …). Use `third_party/IsaacLab` (tag v3.0.0, the exact source installed in the env) as the API reference, not memory.
- Config names mirror WTW's `Cfg` (`commands`, `reward_scales`, `domain_rand`, …) so values can be diffed against `scripts/train.py` in WTW.

## Engineering rules
- Pure logic (curriculum, gait clock, commands, rewards, history, actuators, URDF tools, PPO) must not import `isaaclab`/`isaacsim`, so it can be unit-tested on the CPU.
- Isaac Sim–dependent tests go in `tests/sim/` and carry `@pytest.mark.sim`. Unit tests go in `tests/unit/` and must run in seconds.
- **Never modify anything under `third_party/`** (pinned upstream submodules). Copy what you need into the package instead (assets are copied by a script, with a checksum test).
- Your sandbox has no GPU, so Isaac Sim can't start in it. Run GPU work through the GPU runner: `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q` or `python3 tools/gpu_bridge.py run -- scripts/smoke_test.py ...`. Only `pytest` and `.py` files inside this repo are accepted. If it reports that no server is running, say so in your report and continue with CPU work; don't try to launch Isaac Sim directly.
- No new dependencies beyond what the `wtw-isaaclab` env already has (torch, numpy, gymnasium, isaaclab, tensorboard, pyyaml, pytest, matplotlib) unless the task brief allows it.
- Don't commit, push, create branches, or edit git config. Don't modify anything outside this repo.
- Python 3.12, PEP 604 types, Google-style docstrings with SI units for physical quantities.

## Commands
- Unit tests: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`
- Sim tests (GPU, through the runner): `python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q`
- Smoke test (GPU, through the runner): `python3 tools/gpu_bridge.py run -- scripts/smoke_test.py --robot go1 --num_envs 64`
