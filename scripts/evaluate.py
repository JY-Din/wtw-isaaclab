"""Evaluate fixed commands. Table 4 in-distribution and §4 control-response tests are deferred to S5."""

import argparse
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtw_isaaclab.app_utils import arm_exit_watchdog
from wtw_isaaclab.eval.acceptance import SUITES, evaluate_checks, overall_pass
from wtw_isaaclab.eval.commands import standard_command
from wtw_isaaclab.eval.config import RELEASE, evaluation_cfg, run_robot
from wtw_isaaclab.eval.policy import load_jit_policy
from wtw_isaaclab.eval.report import provenance, write_report
from wtw_isaaclab.eval.rollout import max_trot_speed, run_fixed_command
from wtw_isaaclab.learn.vec_env import WtwVecEnv


@contextmanager
def simulation(args):
    """Hide script arguments from Kit and preserve exit status through shutdown."""
    sys.argv = [sys.argv[0]]
    if not args.visualizer:
        args.headless = True
    with launch_simulation(SimulationCfg(device=args.device), args):
        try:
            yield
        finally:
            arm_exit_watchdog()


@contextmanager
def play_env(robot, settings, device):
    """Construct a registered Play task with the run's policy timing."""
    import gymnasium as gym

    task = "WTW-Go1-Play-v0" if robot == "go1" else "WTW-MiniCheetah-Play-v0"
    cfg = gym.envs.registration.load_env_creator(gym.spec(task).kwargs["env_cfg_entry_point"])()
    cfg.wtw = settings
    cfg.scene.num_envs = settings.env.num_envs
    cfg.sim.device = device
    cfg.sim.dt = settings.sim.dt
    cfg.decimation = cfg.sim.render_interval = settings.control.decimation
    cfg.episode_length_s = settings.env.episode_length_s
    cfg.seed = 1
    with gym.make(task, cfg=cfg) as wrapped:
        yield WtwVecEnv(wrapped.unwrapped)


def display(report):
    """Print threshold comparisons and optional speed trials."""
    print(f"{'suite':12} {'metric':20} {'value':>10}   threshold   pass")
    for row in report["checks"]:
        value = "n/a" if row["value"] is None else f"{row['value']:.6f}"
        print(f"{row['suite']:12} {row['metric']:20} {value:>10}   {row['op']} {row['threshold']:.2f}      "
              f"{'yes' if row['pass'] else 'no'}")
    print("Overall:", "PASS" if report["overall_pass"] else "FAIL")
    if "sweep" in report:
        print("vx_cmd (m/s)   survival   mean_vx (m/s)   pass")
        for trial in report["sweep"]:
            s = trial["summary"]
            mean = "n/a" if s["mean_vx"] is None else f"{s['mean_vx']:.6f}"
            print(f"{trial['command'][0]:12.1f}   {s['survival']:.6f}   {mean:>13}   {trial['pass']}")
        print("max_trot_speed (m/s):", report["max_trot_speed"])


def main(pretrained: bool = False):
    """Run the requested suites sequentially in a single scene."""
    parser = argparse.ArgumentParser(description="WTW released Go1 parity (§2)" if pretrained else __doc__)
    parser.add_argument("--run_dir", type=Path, required=not pretrained, default=RELEASE,
                        help="Trusted run only (pickle and TorchScript may execute code)")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--episode_s", type=float, default=20.)
    parser.add_argument("--suites", help="Comma-separated names. " + " | ".join(
        f"{robot} {','.join(suites)}" for robot, suites in SUITES.items() if not pretrained or robot == "go1"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--strict", action="store_true", help="Exit 1 on a failed check")
    if not pretrained:
        parser.add_argument("--checkpoint_dir", type=Path)
        parser.add_argument("--max_trot_speed", action="store_true")
    add_launcher_args(parser)
    args = parser.parse_args()
    argv = sys.argv.copy()
    robot = "go1" if pretrained else run_robot(args.run_dir)
    suites = SUITES[robot]
    names = [s.strip() for s in args.suites.split(",")] if args.suites else list(suites)
    if set(names) - suites.keys():
        parser.error(f"Choose suites from {', '.join(suites)}")
    cfg, settings = evaluation_cfg(args.run_dir, robot, args.num_envs, args.episode_s, pretrained=pretrained)
    steps = round(args.episode_s / cfg.dt)
    if steps < 1 or args.num_envs < 1:
        parser.error("Need at least one policy step and one environment")
    checkpoints = getattr(args, "checkpoint_dir", None) or args.run_dir / "checkpoints"
    prefix = "pretrained_wtw" if pretrained else robot
    path = args.out or Path("runs/eval") / f"{prefix}_{datetime.now():%Y%m%d-%H%M%S}.json"
    meta = provenance(args.run_dir, checkpoints, argv, cfg.dt, steps, settings)
    meta.update(seed=1, settle_s=5., episode_s=args.episode_s)
    report = dict(robot=robot, provenance=meta, suites={})
    with simulation(args):
        with play_env(robot, cfg, args.device) as env:
            policy = load_jit_policy(checkpoints, env.device)
            for name in names:
                command = standard_command(**suites[name], cfg=cfg)
                summary = run_fixed_command(env, policy, command, steps, meta["settle_s"])
                report["suites"][name] = dict(command=command.tolist(), summary=summary)
                print(name, summary, flush=True)
            if not pretrained and args.max_trot_speed:
                report.update(max_trot_speed(env, policy, steps=steps))
        rows = evaluate_checks({k: v["summary"] for k, v in report["suites"].items()}, robot)
        report.update(checks=rows, overall_pass=overall_pass(rows))
        write_report(path, report)
        display(report)
        print("Report:", path, flush=True)
        if args.strict and not report["overall_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
