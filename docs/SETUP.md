# Environment setup: `wtw-isaaclab` (Ubuntu 24.04, RTX 5080)

This installs **Isaac Sim 6.2.0 (pip) + IsaacLab v3.0.0 (source, as a submodule of this repo) + this repo** into a **new** conda env, `wtw-isaaclab`, and sets up the agent tooling (Codex plugin, GPU runner) used to build it.
Versions are IsaacLab v3.0.0's own pins (`[tool.isaaclab.versions]` in its `pyproject.toml`): **Isaac Sim 6.2.0.0, torch 2.11.0 + torchvision 0.26.0 built for CUDA 13.0, Python 3.12**. Your `symm_rl_isaaclab` env runs an earlier 3.0.0 pre-release fork (Isaac Sim 6.0.1, torch 2.10 + CUDA 12.8), so this is a newer stack on the same GPU; driver 595 (CUDA 13.2) supports CUDA 13.0 wheels, and Blackwell (sm_120) is supported by both.

## What this touches, and what it does not

| Created / modified | Not touched |
|---|---|
| conda env `~/miniconda3/envs/wtw-isaaclab` | conda envs `base`, `microduck`, `symm_rl_isaaclab` |
| this repo `~/Documents/walk-these-ways-isaaclab`, including submodules `third_party/walk-these-ways` (@ `0e7236b`), `third_party/IsaacLab` (@ `v3.0.0`) and, since 2026-12-23, `third_party/walk-these-ways-go2` (@ `d003207`, partial) | `~/Documents/symm-rl-isaaclab` and every other folder |
| **done:** Node.js 24.24.0 in `~/.local/opt/node-v24.24.0-linux-x64` (+ `~/.local/opt/node` link) with Codex CLI 0.177.3 installed into it | system packages (no `sudo` needed: cmake 3.28, make, g++, bubblewrap are already installed) |
| **done:** links `~/.local/bin/node`, `~/.local/bin/codex` (Ubuntu's `~/.profile` puts `~/.local/bin` on `PATH` for new login shells) | NVIDIA driver 595 / CUDA 13.2 runtime (pip wheels bring their own CUDA 13.0 libraries) |
| **done:** Codex plugin for Claude Code, this project only: `.claude/settings.local.json` + plugin cache in `~/.claude/plugins/` | `~/.bashrc`, `~/.profile` and other shell config; the ChatGPT app's bundled Codex |
| shared **caches** only: `~/.cache/pip`, `~/.cache/warp` (per-version subfolder `1.17.0`), `~/.nv` (CUDA JIT cache), `~/.nvidia-omniverse/logs`. Isaac Sim 6.2's pip build keeps its Kit cache, settings, and logs **inside the env** (`site-packages/isaacsim/kit/{cache,data,logs}`); runs through the GPU runner use `.sim/home/` as `HOME` | `~/.codex/` (Codex login, reused as is) |

> **Why §5 has a guard check.** `./isaaclab.sh --install` replaces Isaac Sim's bundled `torch`/`warp`/`nvidia` copies with links to the *active* env. It does this inside the env's own `site-packages/isaacsim/extscache` (fine) **and** under `~/.local/share/ov/data/exts` if that folder exists. That folder is shared by every Isaac Sim install. Today it does not exist on this machine, so the install is isolated. §5.1 re-checks before installing.

Disk: about 25 GB (Isaac Sim with extension cache ≈ 15–20 GB, torch ≈ 3 GB, IsaacLab and extras ≈ 2 GB), plus 0.2 GB for Node and Codex. 783 GB are free.

---

## 0. Pre-flight (read-only)

```bash
lsb_release -ds; nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv
```

```bash
ldd --version | head -1        # needs GLIBC >= 2.35 (24.04 ships 2.39)
```

```bash
conda env list                 # record the list; it must be unchanged afterwards except for wtw-isaaclab
```

```bash
ls -d ~/.local/share/ov/data/exts 2>/dev/null || echo "OK: no shared Kit extension cache"
```

Optional: snapshot the existing env so you can prove it was not changed.

```bash
mkdir -p ~/Documents/walk-these-ways-isaaclab/.sim/preinstall && ~/miniconda3/envs/symm_rl_isaaclab/bin/pip freeze | sha256sum > ~/Documents/walk-these-ways-isaaclab/.sim/preinstall/symm_freeze.sha256
```

## 1. Add the upstream sources as pinned submodules

Run these inside this repo. All of them land under `third_party/`, which nothing in this project edits.

```bash
cd ~/Documents/walk-these-ways-isaaclab && git submodule add https://github.com/Improbable-AI/walk-these-ways.git third_party/walk-these-ways
```

```bash
git -C third_party/walk-these-ways checkout 0e7236bdc81ce855cbe3d70345a7899452bdeb1c
```

```bash
git submodule add --depth 1 https://github.com/isaac-sim/IsaacLab.git third_party/IsaacLab
```

```bash
git -C third_party/IsaacLab fetch --depth 1 origin tag v3.0.0 && git -C third_party/IsaacLab checkout v3.0.0
```

```bash
git config -f .gitmodules submodule.third_party/IsaacLab.shallow true && git add .gitmodules third_party
```

The Go2 reference (MIGRATION_PLAN §13) is a third submodule, `third_party/walk-these-ways-go2` @ `d003207`. The whole repository is 1.1 GB, so it is fetched as a partial clone with a sparse checkout: 64 files, 66 MB, plus 32 MB of git data. Its files are untrusted data: nothing in it is run or unpickled (AGENTS.md).

```bash
cd ~/Documents/walk-these-ways-isaaclab/third_party && git clone --filter=blob:none --no-checkout https://github.com/Teddy-Liao/walk-these-ways-go2.git walk-these-ways-go2
```

```bash
cd ~/Documents/walk-these-ways-isaaclab/third_party/walk-these-ways-go2 && R=runs/gait-conditioned-agility/pretrain-go2/train/142238.667503 && git sparse-checkout set --no-cone /LICENSE /LICENSES/ /README.md /setup.py /go2_gym/ /go2_gym_learn/ /scripts/ /resources/robots/go2/ /resources/actuator_nets/ /$R/checkpoints/body_latest.jit /$R/checkpoints/adaptation_module_latest.jit /$R/checkpoints/ac_weights_last.pt /$R/curriculum/distribution.pkl /$R/metrics.pkl /$R/parameters.pkl /$R/parameters_cpu.pkl && git checkout --quiet d00320778c61567379b4a304047955c0c0dcae43
```

```bash
cd ~/Documents/walk-these-ways-isaaclab && git submodule add https://github.com/Teddy-Liao/walk-these-ways-go2.git third_party/walk-these-ways-go2 && git submodule absorbgitdirs third_party/walk-these-ways-go2
```

Later, a fresh machine gets the first two with `git clone https://github.com/JY-Din/wtw-isaaclab.git` followed by `git submodule update --init third_party/walk-these-ways third_party/IsaacLab`. Don't use `--recurse-submodules` there: it would download all 1.1 GB of the Go2 fork. Fetch the Go2 reference with the first two commands above instead (the partial-clone and sparse settings are local and are not stored in `.gitmodules`), then `git submodule init third_party/walk-these-ways-go2 && git submodule absorbgitdirs third_party/walk-these-ways-go2`.

## 2. Create the conda env

```bash
conda create -y -n wtw-isaaclab python=3.12
```

```bash
conda activate wtw-isaaclab
```

```bash
python -m pip install --upgrade pip
```

Every command below assumes `wtw-isaaclab` is active. Check with `which python`: it should print `~/miniconda3/envs/wtw-isaaclab/bin/python`.

## 3. Install Isaac Sim 6.2.0 and PyTorch (cu130)

```bash
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

```bash
pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```

## 4. Accept the Isaac Sim EULA (you do this step)

Read the [NVIDIA Omniverse License Agreement](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html). Then either answer `Yes` at the prompt on the first launch, or store your acceptance inside this env only:

```bash
conda env config vars set -n wtw-isaaclab OMNI_KIT_ACCEPT_EULA=YES
```

If you used the `config vars` option, re-activate the env afterwards (`conda deactivate`, then `conda activate wtw-isaaclab`).

Don't launch Isaac Sim yet: install IsaacLab first (§5). A first launch may create `~/.local/share/ov/data`, and the installer would then repoint the shared extension cache there (see the note at the top).

## 5. Install IsaacLab v3.0.0

### 5.1 Guard check (must print OK)

```bash
ls -d ~/.local/share/ov/data/exts 2>/dev/null && echo "STOP: shared cache exists, see SETUP.md note" || echo "OK"
```

If it prints `STOP`, something created the shared cache since the pre-flight check. Don't run the installer. Note the folder's contents and ask for the isolated variant, which runs the installer with a temporary `HOME` so the shared cache isn't repointed.

### 5.2 Install

```bash
cd ~/Documents/walk-these-ways-isaaclab/third_party/IsaacLab && ./isaaclab.sh -i
```

This installs the IsaacLab core packages plus the `newton`, `rl` (rsl_rl, skrl, rl_games, sb3), `visualizer`, `mimic`, and `teleop` extras into the active env. It also writes `.vscode/settings.json` and `*.egg-info` folders inside `third_party/IsaacLab` only (both are ignored by IsaacLab's own `.gitignore`, so `git status` stays clean).

### 5.3 Verify Isaac Sim and IsaacLab

First launch of Isaac Sim, headless. It builds caches and can take several minutes.

```bash
python -c "from isaacsim import SimulationApp; app = SimulationApp({'headless': True}); print('ISAAC SIM OK'); app.close()"
```

IsaacLab 3.0 runs headless unless you pass `--viz kit`. (Skip `scripts/tutorials/00_sim/create_empty.py`: it loops until the window is closed.) Then run a short reference training job from this repo's root, so logs land in the ignored `logs/`: the direct-workflow Anymal-C task for 10 iterations. In v3.0.0 it is registered as `IsaacContrib-Velocity-Flat-AnymalC-Direct`.

```bash
cd ~/Documents/walk-these-ways-isaaclab && third_party/IsaacLab/isaaclab.sh train --rl_library rsl_rl --task=IsaacContrib-Velocity-Flat-AnymalC-Direct --num_envs 512 --max_iterations 10
```

## 6. Agent tooling: Codex plugin and GPU runner

### 6.1 Node.js, Codex CLI, Codex plugin (already done)

These were installed on 2026-12-11 without `sudo` and without editing shell config:

| Piece | Where | Why |
|---|---|---|
| Node.js 24.24.0 (official build, SHA-256 checked) | `~/.local/opt/node-v24.24.0-linux-x64`, linked as `~/.local/opt/node` | the plugin's scripts and hooks run with `node` (needs ≥ 18.18) |
| Codex CLI 0.177.3 (`npm install -g @openai/codex@0.177.3`) | inside that Node folder | the plugin starts `codex app-server` from `PATH`; pinned instead of the ChatGPT app's bundled alpha build |
| `node`, `codex` links | `~/.local/bin/` | Ubuntu's `~/.profile` adds `~/.local/bin` to `PATH` in new login shells, which is where the Claude app reads `PATH` from. (Claude Code ignores `PATH` set in project settings, so a project-only `PATH` isn't possible.) |
| Codex plugin `codex@openai-codex` 1.0.6 | declared in `.claude/settings.local.json` (this project, this machine) | provides `/codex:rescue`, `/codex:status`, `/codex:result` |

**One step for you:** quit the Claude desktop app completely and reopen it, so it picks up the new `PATH` and loads the plugin. Then, in a session in this folder, run `/codex:setup`; it should report Codex as ready and logged in. Check from any new terminal:

```bash
node --version && codex --version && codex login status
```

### 6.2 GPU runner for Codex (`tools/gpu_bridge.py`)

Codex runs commands inside a bubblewrap sandbox that replaces `/dev` with a minimal copy, so the GPU device files are missing and Isaac Sim can't start. Codex 0.177 has no setting to expose them (tested: extra writable roots must be folders, `/dev` itself is refused, and the older Landlock mode is refused). The runner works around this:

* Claude starts it (approved 2026-12-12) or you do, outside the sandbox. It runs jobs one at a time in its own bubblewrap jail that exposes the GPU, keeps the rest of the disk read-only (including `.git/` and `third_party/`), sets `HOME` to `.sim/home/` (so warp and CUDA caches stay in this folder), and has no network. The only writable folders outside this repo are Isaac Sim's own `isaacsim/kit/{cache,data,logs}` inside the env, which is where Isaac Sim writes when run normally.
* Codex submits jobs from inside its sandbox and sees the output as if it ran them itself. Only `pytest ...` and `.py` scripts inside this repo are accepted.

```bash
cd ~/Documents/walk-these-ways-isaaclab && python3 tools/gpu_bridge.py serve --env wtw-isaaclab
```

Start it detached for long jobs (`setsid nohup … &`), or it dies with the app or terminal that started it, together with its job (ISSUE-016). A systemd user service doesn't work: Ubuntu's AppArmor policy blocks bubblewrap there.

```bash
python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q
```

```bash
python3 tools/gpu_bridge.py status
```

Stop the server with Ctrl-C. A job that exceeds its timeout (default 30 min, `--timeout` to change, max 14 h, enough for a full 25k-iteration Go1 run) is killed with exit code 124. If Isaac Sim turns out to need the network for anything, start the server with `--allow-net`.

## 7. Install this repo (after slice S1 has landed)

```bash
pip install -e ~/Documents/walk-these-ways-isaaclab
```

(`pytest` is already in the env.)

```bash
cd ~/Documents/walk-these-ways-isaaclab && python -m pytest tests/unit -q
```

```bash
cd ~/Documents/walk-these-ways-isaaclab && python -m pytest tests/sim -m sim -q
```

The same sim tests through the runner (what Codex does), which also proves Isaac Sim works inside the jail:

```bash
cd ~/Documents/walk-these-ways-isaaclab && python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q
```

## Setup record (2026-12-12)

All steps above were run on this machine. Logs are in `.sim/setup_logs/` (not tracked).

| Check | Result |
|---|---|
| Installed | `isaacsim 6.2.0.0`, `torch 2.11.0+cu130`, `torchvision 0.26.0+cu130`, `warp-lang 1.17.0`, `rsl-rl-lib 5.5.1`, `newton 1.6.1`, IsaacLab 3.0.0 packages (editable from `third_party/IsaacLab`), `pytest 9.2.0`; env size 24 GB |
| `pip check` | 3 minor pin mismatches from Isaac Sim's kernel package (`click 8.5.1` vs 8.3.3, `urllib3 2.8.0` vs 2.7.0, `psutil 5.9.8` vs ≥ 7 for ipython); no effect seen |
| Installer | repointed 7 prebundled packages inside the env only; `~/.local/share/ov` still absent |
| First headless Isaac Sim launch | OK in 12 s |
| Anymal-C direct, 512 envs, 10 iterations | OK, 67 s total, about 1.1 s per iteration (GPU shared with `microduck_rl`) |
| GPU runner, job submitted from inside Codex's sandbox | Isaac Sim booted on the RTX 5080, a dropped cube settled at z = 0.100 m, 4.5 s; no write errors |
| Isolation | env list unchanged except `wtw-isaaclab`; `symm_rl_isaaclab` package checksum OK; `~/.bashrc` and `~/.profile` untouched; `microduck_rl` job still running |

## 8. Isolation checks (after installing)

```bash
conda env list
```

```bash
~/miniconda3/envs/symm_rl_isaaclab/bin/pip freeze | sha256sum -c ~/Documents/walk-these-ways-isaaclab/.sim/preinstall/symm_freeze.sha256
```

```bash
git -C ~/Documents/symm-rl-isaaclab status --short | head
```

```bash
ls -d ~/.local/share/ov/data/exts 2>/dev/null || echo "OK: still no shared Kit extension cache"
```

Expected results: the env list differs only by `wtw-isaaclab`, the checksum line says `OK`, `git status` shows the same output as before (your own uncommitted work, if any; if you're working in that repo at the same time, compare file times instead), and the last command prints `OK`.

## 9. Day-to-day

```bash
conda activate wtw-isaaclab && cd ~/Documents/walk-these-ways-isaaclab
```

```bash
python scripts/train.py --robot go1 --num_envs 4000
```

```bash
python scripts/train.py --robot mini_cheetah --num_envs 4000
```

```bash
tensorboard --logdir runs
```

GPU sharing: another training job (`microduck_rl`) was using about 4 GB and 86% of the GPU when this guide was written. Both will run, but each will be slower.

## 10. Rollback (removes only what this guide created)

```bash
conda env remove -n wtw-isaaclab
```

```bash
rm -rf ~/.local/opt/node-v24.24.0-linux-x64 ~/.local/opt/node ~/.local/bin/node ~/.local/bin/codex
```

```bash
cd ~/Documents/walk-these-ways-isaaclab && claude plugin uninstall codex@openai-codex --scope local
```

(`claude` here is the Claude Code CLI; if it isn't on your `PATH`, delete `.claude/settings.local.json` instead.) The submodules and `.sim/` live inside this repo and go away with it.

The shared caches (`~/.cache/pip`, `~/.cache/ov`, `~/.cache/warp`) are safe to keep. They only speed up reinstalls.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: isaacsim` | the env isn't active; `conda activate wtw-isaaclab` |
| first launch hangs a few minutes | extension download and shader cache, which happens once per experience file |
| `undefined symbol: ncclDevCommCreate` | a prebundled torch is shadowing pip torch; re-run `./isaaclab.sh --install` with the env active |
| EULA prompt in non-interactive runs | set `OMNI_KIT_ACCEPT_EULA=YES` for this env (§4) |
| `/codex:rescue` says Codex is missing | the Claude app was started before `~/.local/bin` existed; quit and reopen it (§6.1) |
| `gpu_bridge: no GPU bridge server is running` | start the server (§6.2) |
| CUDA OOM at 4000 envs | another job is using VRAM; check `nvidia-smi`, or use `--num_envs 2048` for debugging |
