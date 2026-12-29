"""Play one WTW policy and save velocity and joint traces. Use --viz kit for the GUI."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtw_isaaclab import ROBOT_NAMES
from wtw_isaaclab.eval.commands import ALIASES, GAITS, INDEX, standard_command
from wtw_isaaclab.eval.config import RELEASE, check_checkpoint_source, evaluation_cfg, run_robot
from wtw_isaaclab.eval.policy import load_jit_policy


def save_traces(samples, dt, vx, headless, robot):
    """Plot forward velocity in m/s and joint angles in rad versus time in s."""
    if headless:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path("runs/go2/play") if robot == "go2" else Path("runs/play")
    folder = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    time_s = np.arange(1, len(samples) + 1) * dt
    target = np.full(len(samples), vx)
    np.savez(folder / "play.npz", time_s=time_s, measured_x_vels=samples[:, 0],
             target_x_vels=target, joint_positions=samples[:, 1:])
    fig, (velocity, joints) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    velocity.plot(time_s, samples[:, 0], label="Measured")
    velocity.plot(time_s, target, "k--", label="Desired")
    velocity.set(title="Forward linear velocity", ylabel="Velocity (m/s)")
    velocity.legend()
    joints.plot(time_s, samples[:, 1:])
    joints.set(title="Joint positions", xlabel="Time (s)", ylabel="Position (rad)")
    fig.savefig(folder / "play.png")
    plt.close(fig)
    print("Plot:", folder / "play.png", flush=True)


def main():
    """Play one fixed gait, starting from WTW's zero history."""
    from isaaclab.app import add_launcher_args

    from scripts.evaluate import play_env, simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, default=RELEASE,
                        help="Trusted run directory or converted reference (default is the Go1 release)")
    parser.add_argument("--robot", choices=tuple(ROBOT_NAMES))
    parser.add_argument("--steps", type=int, default=250)
    commands = dict(vx=1.5, vy=0., wz=0., body_height=0., frequency=3., duration=0.5,
                    footswing=0.08, pitch=0., roll=0., stance_width=0.25)
    for name, default in commands.items():
        parser.add_argument("--" + name, type=float, default=default)
    parser.add_argument("--gait", choices=(*ALIASES, *GAITS), default="trot")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    checkpoints = args.run_dir / "checkpoints"
    try:
        check_checkpoint_source(checkpoints)
        robot = args.robot or (run_robot(args.run_dir) if (args.run_dir / "run_info.json").exists() else "go1")
        cfg, _ = evaluation_cfg(args.run_dir, robot, 1, pretrained=not (args.run_dir / "wtw_cfg.yaml").exists())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    command = standard_command(args.gait, cfg=cfg, **{name: vars(args)[name] for name in commands})
    with simulation(args):
        with play_env(robot, cfg, args.device) as env, torch.inference_mode():
            policy = load_jit_policy(checkpoints, env.device)
            samples = torch.empty(args.steps, 13, device=env.device)
            obs = env.reset()
            command = command.to(env.device)
            # WTW-QUIRK: interactive play leaves stance length and aux at their sampled values.
            end = INDEX["stance_length"]
            for row in samples:
                actions = policy(obs)
                env.commands[:, :end].copy_(command[:end])
                obs, _, _, _ = env.step(actions)
                row[0] = env.base_lin_vel[0, 0]
                row[1:] = env.dof_pos[0]
        save_traces(samples.cpu().numpy(), cfg.dt, args.vx, not args.visualizer, robot)


if __name__ == "__main__":
    main()
