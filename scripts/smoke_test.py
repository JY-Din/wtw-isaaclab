"""Run finite-value and throughput checks on one registered WTW task."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtw_isaaclab import ROBOT_NAMES, task_id  # noqa: E402


def run(args) -> None:
    """Time policy steps including observation, reward and torque checks."""
    import gymnasium as gym
    import torch

    from wtw_isaaclab.config.scene import apply_scene_settings

    task = task_id(args.robot, play=args.play)
    cfg = gym.envs.registration.load_env_creator(gym.spec(task).kwargs["env_cfg_entry_point"])()
    apply_scene_settings(cfg, cfg.wtw, device=args.device, seed=args.seed, num_envs=args.num_envs)
    with gym.make(task, cfg=cfg) as wrapped, torch.inference_mode():
        env = wrapped.unwrapped
        wrapped.reset()
        torch.cuda.synchronize(env.device)
        start = perf_counter()
        for step in range(args.steps):
            action = torch.empty(args.num_envs, 12, device=env.device).uniform_(-1, 1)
            obs, reward, _, _, _ = wrapped.step(action)
            for key, width in (("policy", 70), ("critic", 2), ("history", 2100)):
                assert obs[key].shape == (args.num_envs, width)
            for key, value in {**obs, "reward": reward, "torques": env.torques}.items():
                assert torch.isfinite(value).all(), (key, step)
        torch.cuda.synchronize(env.device)
        rate = args.steps / (perf_counter() - start)
        print(f"{task} {args.num_envs} envs, {args.steps} steps: {rate:.2f} steps/s, "
              f"{rate * args.num_envs:.2f} env-steps/s", flush=True)


def main() -> None:
    """Start headless Kit after consuming script arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=tuple(ROBOT_NAMES), default="go1")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    add_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    sys.argv = [sys.argv[0]]  # ISSUE-007
    from wtw_isaaclab.app_utils import add_kit_args, arm_exit_watchdog

    with launch_simulation(SimulationCfg(device=args.device), add_kit_args(args)):
        try:
            run(args)
        finally:
            arm_exit_watchdog()


if __name__ == "__main__":
    main()
