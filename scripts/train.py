"""Train a Walk-These-Ways policy headlessly and export WTW run artifacts."""

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wtw_isaaclab import ROBOT_NAMES, task_id  # noqa: E402
from wtw_isaaclab.app_utils import add_kit_args, arm_exit_watchdog  # noqa: E402
from wtw_isaaclab.config.scene import apply_scene_settings  # noqa: E402
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg  # noqa: E402
from wtw_isaaclab.learn.deploy_export import write_deploy_parameters  # noqa: E402
from wtw_isaaclab.provenance import code_identity_and_diff, package_versions  # noqa: E402


def _changed_keys(before: dict, after: dict, prefix: str = "") -> list[str]:
    changed = []
    for key, old in before.items():
        new = after[key]
        if isinstance(old, dict):
            changed.extend(_changed_keys(old, new, f"{prefix}{key}."))
        elif old != new:
            changed.append(prefix + key)
    return sorted(changed)


def training_config(args: argparse.Namespace):
    """Resolve the robot and effective WTW settings before launching the simulator."""
    from wtw_isaaclab.config.wtw_cfg import apply_params, robot_cfg, validate_robot
    from wtw_isaaclab.eval.config import load_wtw_params, refuse_go2_source, run_robot

    saved = None
    if args.resume:
        root = Path(args.resume)
        if root.is_dir():
            refuse_go2_source(root / "checkpoints/ac_weights_last.pt")
        else:
            refuse_go2_source(root)
            root = root.parent
            if root.name == "checkpoints":
                root = root.parent
        refuse_go2_source(root / "curriculum/distribution.pkl")
        # Legacy WTW exports lack both local metadata files.
        if (root / "run_info.json").exists() or (root / "wtw_cfg.yaml").exists():
            parent_robot = run_robot(root)
            if args.robot is not None and args.robot != parent_robot:
                raise ValueError(f"--robot {args.robot} conflicts with parent robot {parent_robot}")
            args.robot = parent_robot
            saved = yaml.safe_load((root / "wtw_cfg.yaml").read_text())
        else:
            if args.robot == "mini_cheetah":
                raise ValueError("--robot mini_cheetah cannot resume a legacy WTW Go1 export")
            params = root / "parameters.pkl"
            if params.is_file():
                saved = load_wtw_params(params)
                print(f"Resuming legacy WTW export with parameters from {params}", flush=True)
            elif not args.wtw_params:
                raise ValueError(f"Legacy WTW export lacks {params}, supply --wtw_params")

    args.robot = args.robot or "go1"
    if args.robot == "mini_cheetah" and args.wtw_params:
        raise ValueError("--wtw_params contains Go1 settings incompatible with --robot mini_cheetah")
    cfg = robot_cfg(args.robot)
    default_num_envs = cfg.env.num_envs
    ignored = []
    if saved is not None:
        cfg, ignored = apply_params(cfg, saved)
    before = asdict(cfg)
    if args.wtw_params:
        cfg, unsupported = apply_params(cfg, load_wtw_params(Path(args.wtw_params)))
        ignored.extend(unsupported)
    reset_history = getattr(args, "reset_history_on_episode_reset", None)
    if reset_history is not None:
        cfg.env.reset_history_on_episode_reset = reset_history
    if args.num_envs is None:
        args.num_envs = cfg.env.num_envs if saved is not None else default_num_envs
    cfg.env.num_envs = args.num_envs
    validate_robot(cfg, args.robot)
    changed = _changed_keys(before, asdict(cfg)) if args.resume else []
    if args.resume and (args.wtw_params or changed):
        print(f"Changed resume keys: {changed}", flush=True)
    if cfg.env.reset_history_on_episode_reset:
        print("DEVIATION from WTW: observation history is cleared at episode resets "
              "(env.reset_history_on_episode_reset)", flush=True)
    return cfg, sorted(set(ignored)), changed


def training_run(args: argparse.Namespace) -> tuple[str, Path]:
    """Resolve the registered task and output directory for a fresh training run."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d/train/%H%M%S.%f")
    return task_id(args.robot), args.run_root / args.robot / timestamp


def _write_run_metadata(run_dir: Path, args: argparse.Namespace, task: str, argv: list[str], resolved) -> None:
    """Record the effective training settings and the source snapshot used for this run."""
    wtw, ignored, changed = resolved
    code, diff = code_identity_and_diff(ROOT)
    info = dict(robot=args.robot, task=task, seed=args.seed, num_envs=args.num_envs, argv=argv,
                git_commit=code["git_commit"], code=code, versions=package_versions(),
                resumed_from=args.resume, wtw_params=args.wtw_params, ignored_keys=ignored, changed_keys=changed)
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    if diff is not None:
        (run_dir / "source.diff").write_bytes(diff)
    (run_dir / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(wtw)))
    if args.robot == "go1":
        write_deploy_parameters(run_dir, wtw)


def train(args: argparse.Namespace, argv: list[str], resolved) -> None:
    """Build a registered training scene and run PPO in a fresh directory."""
    import gymnasium as gym
    import torch

    from wtw_isaaclab.learn.runner import Runner
    from wtw_isaaclab.learn.vec_env import WtwVecEnv

    task, run_dir = training_run(args)
    cfg = gym.envs.registration.load_env_creator(gym.spec(task).kwargs["env_cfg_entry_point"])()
    apply_scene_settings(cfg, resolved[0], device=args.device, seed=args.seed, num_envs=args.num_envs)

    run_dir.mkdir(parents=True)
    print(f"Run directory: {run_dir}", flush=True)
    _write_run_metadata(run_dir, args, task, argv, resolved)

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
                iteration = runner.restored_distribution_iteration
                if iteration is None:
                    iteration = runner.current_learning_iteration - 1
                runner.logger.append_pkl("curriculum/distribution.pkl", {
                    "iteration": iteration,
                    "distribution": env.extras["curriculum/distribution"],
                })
            runner.logger.on_summary = progress
            runner.learn(args.max_iterations, init_at_random_ep_len=True)
        finally:
            runner.logger.close()


def training_parser() -> argparse.ArgumentParser:
    """Build the training CLI independently of Kit's launcher options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=tuple(ROBOT_NAMES))
    parser.add_argument("--num_envs", type=int)
    parser.add_argument("--max_iterations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run_root", type=Path, default=Path("runs"))
    parser.add_argument("--resume", help="Trusted run directory or .pt checkpoint")
    parser.add_argument("--wtw_params",
                        help="YAML with a top-level Cfg mapping or trusted WTW parameters.pkl (pickle can execute code)")
    parser.add_argument("--reset_history_on_episode_reset", action=argparse.BooleanOptionalAction, default=None,
                        help="Clear observation history at episode resets. Off by default (WTW behavior). "
                             "Omit to inherit the setting from --resume or --wtw_params.")
    parser.add_argument("--log_freq", type=int, default=RunnerCfg.log_freq)
    parser.add_argument("--save_interval", type=int, default=RunnerCfg.save_interval)
    return parser


def main() -> None:
    """Parse arguments before Kit consumes the command line."""
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg

    parser = training_parser()
    add_launcher_args(parser)
    args = parser.parse_args()
    try:
        resolved = training_config(args)
    except (ValueError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    args.headless = True
    argv = sys.argv.copy()
    sys.argv = [sys.argv[0]]  # ISSUE-007
    with launch_simulation(SimulationCfg(device=args.device), add_kit_args(args)):
        try:
            train(args, argv, resolved)
        finally:
            arm_exit_watchdog()


if __name__ == "__main__":
    main()
