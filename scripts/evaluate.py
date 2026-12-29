"""Evaluate fixed commands or final Go1 (§4) and Go2 (§7.4) policies with --final."""

import argparse
import hashlib
import sys
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtw_isaaclab import task_id
from wtw_isaaclab.app_utils import add_kit_args, arm_exit_watchdog
from wtw_isaaclab.config.scene import apply_scene_settings
from wtw_isaaclab.eval.acceptance import SUITES, evaluate_checks, overall_pass
from wtw_isaaclab.eval.commands import standard_command
from wtw_isaaclab.eval.config import (
    RELEASE, check_checkpoint_source, evaluation_cfg, is_go2_reference, load_reference_report, parse_seeds,
    refuse_go2_source, run_robot, validate_eval_args,
)
from wtw_isaaclab.eval.eligibility import MIN_ENVS_PER_GAIT, score_final, strict_pass
from wtw_isaaclab.eval.final_policy import (
    CONTROL_SETTINGS, PHYSICAL_GAITS, control_summary, pooled_suite, select_distribution,
)
from wtw_isaaclab.eval.policy import CheckpointPolicy, checkpoint_iteration, jit_matches_weights, load_jit_policy
from wtw_isaaclab.eval.report import provenance, write_report
from wtw_isaaclab.eval.rollout import max_trot_speed, run_control_response, run_fixed_command, run_gait
from wtw_isaaclab.learn.vec_env import WtwVecEnv


@contextmanager
def simulation(args, launcher_args=None):
    """Hide script arguments from Kit and preserve exit status through shutdown."""
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg

    # Keep CLI help and input checks CPU-only. play.py already parsed the launcher options.
    if launcher_args is not None:
        sys.argv[1:] = launcher_args
        parser = argparse.ArgumentParser()
        add_launcher_args(parser)
        parser.parse_args(namespace=args)
    sys.argv = [sys.argv[0]]
    if not args.visualizer:
        args.headless = True
    with launch_simulation(SimulationCfg(device=args.device), add_kit_args(args)):
        try:
            yield
        finally:
            arm_exit_watchdog()


@contextmanager
def play_env(robot, settings, device, seed=1):
    """Construct a registered Play task with the run's policy timing."""
    import gymnasium as gym

    task = task_id(robot, play=True)
    cfg = gym.envs.registration.load_env_creator(gym.spec(task).kwargs["env_cfg_entry_point"])()
    apply_scene_settings(cfg, settings, device=device, seed=seed)
    with gym.make(task, cfg=cfg) as wrapped:
        yield WtwVecEnv(wrapped.unwrapped)


def display(report):
    """Print threshold comparisons and optional speed trials."""
    comparative = any(row.get("checked") for row in report["checks"])
    extra = "   reference" if comparative else ""
    print(f"{'suite':14} {'metric':20} {'value':>10}   threshold   pass{extra}")
    for row in report["checks"]:
        value = "n/a" if row["value"] is None else f"{row['value']:.6f}"
        threshold = "n/a"
        if row["threshold"] is not None:
            threshold = f"{row['op']} {row['threshold']:.{6 if comparative else 2}f}"
        verdict = "n/a" if row["pass"] is None else "yes" if row["pass"] else "no"
        if comparative:
            extra = "   n/a" if row["reference_value"] is None else f"   {row['reference_value']:.6f}"
        print(f"{row['suite']:14} {row['metric']:20} {value:>10}   {threshold:<12} {verdict}{extra}")
        if "note" in row:
            print(" ", row["note"])
        if row.get("reversal"):
            print("  Seed verdict differs from pooled verdict", row["per_seed"])
    if "protocol" in report:
        print("Protocol:", report["protocol"]["role"])
        for reason in report["protocol"]["reasons"]:
            print(" -", reason)
        print("Checks:", "PASS" if report["checks_pass"] else "FAIL")
    if report.get("protocol", {}).get("role", "acceptance") == "acceptance":
        print("Overall:", "PASS" if report["overall_pass"] else "FAIL")
    else:
        print("Overall: ineligible for acceptance")
    if "sweep" in report:
        print("vx_cmd (m/s)   survival   mean_vx (m/s)   pass")
        for trial in report["sweep"]:
            s = trial["summary"]
            mean = "n/a" if s["mean_vx"] is None else f"{s['mean_vx']:.6f}"
            print(f"{trial['command'][0]:12.1f}   {s['survival']:.6f}   {mean:>13}   {trial['pass']}")
        print("max_trot_speed (m/s):", report["max_trot_speed"])


def final_controls(cfg, device, policy, steps, report):
    """Measure one control at a time and sweep trot speed in the smaller scene."""
    cfg = deepcopy(cfg)
    cfg.env.num_envs = min(256, cfg.env.num_envs)
    with play_env(report["robot"], cfg, device, seed=report["provenance"]["seeds"][0]) as env:
        for field, settings in CONTROL_SETTINGS.items():
            trials = []
            for value in settings:
                command = standard_command("trot", 1., frequency=3., cfg=cfg, **{field: value})
                summary = run_control_response(env, policy, command, steps, report["provenance"]["settle_s"])
                trials.append(dict(command=command.tolist(), summary=summary))
            report["suites"][field] = dict(trials=trials, summary=control_summary(field, trials))
        report.update(max_trot_speed(env, policy, steps=steps))


def measure_suites(args, cfg, policy, report, names, record):
    """Use a fresh scene per seed and keep the same verified policy throughout."""
    meta = report["provenance"]
    steps, settle_s = meta["steps"], meta["settle_s"]
    robot = report["robot"]
    commands = {name: standard_command(**SUITES[robot][name], cfg=cfg) for name in names}
    samples = {}
    for i, seed in enumerate(meta["seeds"]):
        with play_env(robot, cfg, args.device, seed=seed) as env:
            if i == 0:
                policy.to(env.device)
            if args.final:
                for gait in PHYSICAL_GAITS:
                    entry = run_gait(env, policy, record, gait, seed, steps, settle_s)
                    samples.setdefault(f"table4_{gait}", {})[str(seed)] = entry
                    print(gait, seed, entry["summary"], flush=True)
            else:
                for name, command in commands.items():
                    summary = run_fixed_command(env, policy, command, steps, settle_s)
                    samples.setdefault(name, {})[str(seed)] = dict(summary=summary)
                    print(name, seed, summary, flush=True)
                if i == 0 and getattr(args, "max_trot_speed", False):
                    report.update(max_trot_speed(env, policy, steps=steps))

    for name, entries in samples.items():
        # Preserve the original single-seed fixed-command report format.
        suite = pooled_suite(entries) if args.final or len(entries) > 1 else entries[str(meta["seeds"][0])]
        if name in commands:
            suite["command"] = commands[name].tolist()
        report["suites"][name] = suite
    if args.final and args.dr == "off":
        final_controls(cfg, args.device, policy, steps, report)


def main(pretrained: bool = False):
    """Run the requested suites and write the acceptance report."""
    description = "WTW released Go1 parity (§2) and --final reference (§4)" if pretrained else __doc__
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run_dir", type=Path, required=not pretrained, default=RELEASE,
                        help="Trusted run only (pickle and TorchScript may execute code)")
    parser.add_argument("--num_envs", type=int, help="Default 1000 with --final, otherwise 256")
    parser.add_argument("--final", action="store_true", help="Evaluate the final Go1 curriculum (§4)" if pretrained
                        else "Evaluate the final Go1 (§4) or Go2 (§7.4) policy")
    parser.add_argument("--reference_report", type=Path, metavar="PATH",
                        help=argparse.SUPPRESS if pretrained else "Released Go2 --final JSON for the §7.4 comparison")
    parser.add_argument("--dr", choices=("off", "train"), default="off", help="Use training DR for survival only")
    parser.add_argument("--episode_s", type=float, default=20.)
    parser.add_argument("--seeds", help="Comma-separated scene seeds (default 1, or 1,2,3 with --final --dr train)")
    parser.add_argument("--distribution", type=Path,
                        help="Trusted --final curriculum run (own up to checkpoint, external last by default)")
    parser.add_argument("--distribution_iteration", type=int, help="Require this exact curriculum iteration")
    parser.add_argument("--suites", help="Comma-separated names. " + " | ".join(
        f"{robot} {','.join(suites)}" for robot, suites in SUITES.items() if not pretrained or robot == "go1"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--strict", action="store_true",
                        help="Exit 1 on failure or ineligibility (reference uses checks only)")
    if not pretrained:
        source = parser.add_mutually_exclusive_group()
        source.add_argument("--checkpoint_dir", type=Path)
        source.add_argument("--checkpoint", type=int, metavar="ITERATION",
                            help="Use this numbered state dict from the run (default is the exported pair)")
        parser.add_argument("--max_trot_speed", action="store_true")
    args, launcher_args = parser.parse_known_args()
    argv = sys.argv.copy()
    if args.num_envs is None:
        args.num_envs = MIN_ENVS_PER_GAIT if args.final else 256
    checkpoints = getattr(args, "checkpoint_dir", None) or args.run_dir / "checkpoints"
    record = None
    reference = pretrained
    reference_report = None
    try:
        seeds = parse_seeds(args.seeds, final=args.final, dr=args.dr)
        robot = "go1" if pretrained else run_robot(args.run_dir)
        cfg, settings = evaluation_cfg(args.run_dir, robot, args.num_envs, args.episode_s, pretrained=pretrained,
                                       domain_rand=args.dr == "train", final=args.final)
        names = validate_eval_args(args, robot, cfg, pretrained=pretrained)
        prefix = "pretrained_wtw" if pretrained else robot
        path = args.out or Path("runs/eval") / f"{prefix}_{datetime.now():%Y%m%d-%H%M%S}.json"
        if args.reference_report is not None:
            reference_report = load_reference_report(args.reference_report, path)
        elif args.final and robot == "go2":
            reference = is_go2_reference(args.run_dir)
        steps = round(args.episode_s / cfg.dt)
        check_checkpoint_source(checkpoints)
        numbered = getattr(args, "checkpoint", None) is not None
        if numbered:
            iteration = args.checkpoint
            policy = CheckpointPolicy(args.run_dir, iteration)
        else:
            iteration = checkpoint_iteration(checkpoints)
        if args.final:
            curriculum = (args.distribution or args.run_dir) / "curriculum/distribution.pkl"
            refuse_go2_source(curriculum)
            record, source = select_distribution(
                cfg, args.run_dir, None if pretrained else iteration,
                source=args.distribution, iteration=args.distribution_iteration,
            )
            with curriculum.open("rb") as stream:
                source["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            settings.update(distribution=source, distribution_iteration=source["iteration"])
        if not numbered:
            policy = load_jit_policy(checkpoints, "cpu")
            if args.final and not pretrained:
                settings["jit_matches_weights"] = jit_matches_weights(args.run_dir, checkpoints, policy=policy)
        elif args.final:
            last = checkpoint_iteration(checkpoints)
            settings["last_checkpoint_iteration"] = last
            if iteration == last:
                settings["jit_matches_weights"] = jit_matches_weights(args.run_dir, checkpoints)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    meta = provenance(args.run_dir, checkpoints, argv, cfg.dt, steps, settings, policy)
    meta.update(seed=seeds[0], seeds=seeds, settle_s=5., episode_s=args.episode_s, num_envs=args.num_envs,
                dr=args.dr, checkpoint_iteration=iteration)
    report = dict(robot=robot, provenance=meta, suites={})
    with simulation(args, launcher_args):
        measure_suites(args, cfg, policy, report, names, record)
        if args.final:
            report.update(score_final(report, reference=reference, reference_report=reference_report))
        else:
            rows = evaluate_checks({k: v["summary"] for k, v in report["suites"].items()}, robot)
            report.update(checks=rows, overall_pass=overall_pass(rows))
        write_report(path, report)
        display(report)
        print("Report:", path, flush=True)
        if args.strict and not strict_pass(report):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
