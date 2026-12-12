# wtw-isaaclab

A port of [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways) (Margolis & Agrawal, CoRL 2022) from IsaacGym to **IsaacLab v3.0.0 / Isaac Sim 6.2.0**. It trains gait-conditioned (Multiplicity-of-Behavior) locomotion policies for the **Unitree Go1** and **MIT Mini Cheetah**, with WTW's observation/action spaces, rewards, gait-wise grid curriculum, and PPO with a concurrently trained adaptation module.

Status: planning complete, implementation in progress. See [docs/MIGRATION_PLAN.md](docs/MIGRATION_PLAN.md).

| Doc | Contents |
|---|---|
| [docs/WTW_TRAINING_EXPLAINED.md](docs/WTW_TRAINING_EXPLAINED.md) | How WTW training works: obs/action spaces, history buffer, commands and gait clock, rewards, curriculum, PPO + adaptation module, reference curves |
| [docs/MIGRATION_PLAN.md](docs/MIGRATION_PLAN.md) | Design decisions, IsaacGym→IsaacLab mapping, repo layout, milestones |
| [docs/SETUP.md](docs/SETUP.md) | Isolated install of the `wtw-isaaclab` conda env |
| [docs/ACCEPTANCE_METRICS.md](docs/ACCEPTANCE_METRICS.md) | What "replicates WTW" means, with numbers |
| [docs/ISSUES_LOG.md](docs/ISSUES_LOG.md) | Problems found during the migration and their fixes |
| [AGENTS.md](AGENTS.md) | Rules for coding agents (Codex) working in this repo |

## Layout

Everything for the project lives in this folder: our package, scripts, tests, docs, and vendored robot assets. The two upstream repos are pinned, read-only git submodules under `third_party/` (Walk These Ways @ `0e7236b` as the reference, IsaacLab @ `v3.0.0` as the installed framework). Clone with `git clone --recurse-submodules`. Only the conda env `wtw-isaaclab` (Isaac Sim binaries) lives outside, in `~/miniconda3/envs/`.

`tools/gpu_bridge.py` lets a sandboxed coding agent run GPU tests in a confined jail; see [docs/SETUP.md](docs/SETUP.md) §6.

## License

MIT. Robot assets and the Go1 actuator network are copied from Walk These Ways (MIT, © 2022 MIT Improbable AI Lab), which builds on legged_gym and rsl_rl (BSD-3, © ETH Zurich). Their licenses are kept alongside the copied files.
