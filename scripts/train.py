"""Train a Walk-These-Ways policy headlessly and export WTW run artifacts."""

import argparse
import json
import pickle
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wtw_isaaclab.app_utils import arm_exit_watchdog  # noqa: E402
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg  # noqa: E402


def _commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train(args: argparse.Namespace, argv: list[str]) -> None:
    """Build a registered training scene and run PPO in a fresh directory."""
    import gymnasium as gym
    import torch

    from wtw_isaaclab.config.wtw_cfg import apply_params
    from wtw_isaaclab.learn.runner import Runner
    from wtw_isaaclab.learn.vec_env import WtwVecEnv

    task = "WTW-Go1-v0" if args.robot == "go1" else "WTW-MiniCheetah-v0"
    cfg = gym.envs.registration.load_env_creator(gym.spec(task).kwargs["env_cfg_entry_point"])()
    ignored = []
    if args.wtw_params:
        with open(args.wtw_params, "rb") as stream:
            cfg.wtw, ignored = apply_params(cfg.wtw, pickle.load(stream)["Cfg"])
    cfg.scene.num_envs = cfg.wtw.env.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.sim.dt = cfg.wtw.sim.dt
    cfg.decimation = cfg.sim.render_interval = cfg.wtw.control.decimation
    cfg.episode_length_s = cfg.wtw.env.episode_length_s

    run_dir = args.run_root / args.robot / datetime.now(timezone.utc).strftime("%Y-%m-%d/train/%H%M%S.%f")
    run_dir.mkdir(parents=True)
    print(f"Run directory: {run_dir}", flush=True)
    info = dict(robot=args.robot, task=task, seed=args.seed, num_envs=args.num_envs, argv=argv,
                git_commit=_commit(), resumed_from=args.resume, wtw_params=args.wtw_params, ignored_keys=ignored)
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    (run_dir / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(cfg.wtw)))

    # DEVIATION: headless training omits video recording and uses local JSONL/TensorBoard instead of ml_logger.
    settings = RunnerCfg(max_iterations=args.max_iterations, log_freq=args.log_freq, save_interval=args.save_interval,
                         resume=args.resume is not None, resume_path=args.resume)

    def progress(row: dict) -> None:
        seconds = row["time_iter/mean"]
        rate = args.num_envs * settings.num_steps_per_env / seconds
        reward = row.get("train/episode/rew_total/mean")
        total = f" rew_total={reward:.6g}" if reward is not None else ""
        print(f"iteration={row['iterations']} time_iter={seconds:.4f}s{total} {rate:.1f} env-steps/s", flush=True)

    torch.manual_seed(args.seed)
    with gym.make(task, cfg=cfg) as wrapped:
        env = WtwVecEnv(wrapped.unwrapped)
        runner = Runner(env, run_dir, ACCfg(), PPOCfg(), settings, device=env.device)
        try:
            # DEVIATION: seed the new run's stream so it can itself resume before
            # the next scheduled curriculum dump at a multiple of 500.
            if settings.resume and "curriculum/distribution" in env.extras:
                runner.logger.append_pkl("curriculum/distribution.pkl", {
                    "iteration": runner.current_learning_iteration - 1,
                    "distribution": env.extras["curriculum/distribution"],
                })
            runner.logger.on_summary = progress
            runner.learn(args.max_iterations, init_at_random_ep_len=True)
        finally:
            runner.logger.close()


def main() -> None:
    """Parse arguments before Kit consumes the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("go1", "mini_cheetah"), default="go1")
    parser.add_argument("--num_envs", type=int, default=4000)
    parser.add_argument("--max_iterations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run_root", type=Path, default=Path("runs"))
    parser.add_argument("--resume", help="Trusted run directory or .pt checkpoint")
    parser.add_argument("--wtw_params", help="WTW parameters.pkl (trusted files only, pickle can execute code)")
    parser.add_argument("--log_freq", type=int, default=RunnerCfg.log_freq)
    parser.add_argument("--save_interval", type=int, default=RunnerCfg.save_interval)
    add_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    argv = sys.argv.copy()
    sys.argv = [sys.argv[0]]  # ISSUE-007
    with launch_simulation(SimulationCfg(device=args.device), args):
        try:
            train(args, argv)
        finally:
            arm_exit_watchdog()


if __name__ == "__main__":
    main()
