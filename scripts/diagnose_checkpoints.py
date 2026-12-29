"""Compare frozen WTW students in fresh, identically seeded training scenes."""

import argparse
import hashlib
import sys
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate import simulation
from wtw_isaaclab import ROBOT_NAMES, task_id
from wtw_isaaclab.config.scene import apply_scene_settings
from wtw_isaaclab.config.wtw_cfg import WtwCfg, apply_params, robot_cfg, validate_robot
from wtw_isaaclab.eval.config import ROOT, check_checkpoint_source, load_wtw_params, refuse_go2_source, run_robot
from wtw_isaaclab.eval.diagnostics import ACTION_KEYS, STRATIFIED_TERMS, Diagnostics
from wtw_isaaclab.eval.final_policy import load_distribution, validate_distribution
from wtw_isaaclab.eval.policy import (
    CheckpointPolicy, JitPolicy, available_iterations, checkpoint_iteration, load_jit_policy,
)
from wtw_isaaclab.eval.report import write_report
from wtw_isaaclab.learn.config import RunnerCfg
from wtw_isaaclab.learn.vec_env import WtwVecEnv
from wtw_isaaclab.provenance import code_identity, package_versions


@dataclass
class Policy:
    """A verified CPU student and the arms available for this experiment."""

    run_dir: Path
    iteration: int | None
    student: CheckpointPolicy | JitPolicy
    arms: tuple[str, ...]


def load_policy(spec: str, actions: str) -> Policy:
    """Resolve a trusted run's numbered checkpoint or its mean-only export."""
    path, sep, suffix = spec.rpartition(":")
    if not sep:
        path, suffix = spec, "last"
    if not path or (suffix != "last" and not suffix.isdecimal()):
        raise ValueError(f"Expected --policy RUN_DIR[:ITERATION|:last], got {spec!r}")
    run = Path(path).resolve()
    folder = run / "checkpoints"
    check_checkpoint_source(folder)
    arms = ("sampled", "mean") if actions == "both" else (actions,)
    if suffix == "last":
        iteration = checkpoint_iteration(folder)
        if iteration is None:
            # A saved set of numbered files may have no separate last copy.
            iteration = max(available_iterations(run), default=None)
        if iteration is None:
            return Policy(run, None, load_jit_policy(folder, "cpu"), ("mean",) if "mean" in arms else ())
    else:
        iteration = int(suffix)
    return Policy(run, iteration, CheckpointPolicy(run, iteration), arms)


def prepare(args, argv: list[str]) -> tuple[WtwCfg, dict, list[Policy], dict]:
    """Validate policies, the shared training config and the frozen grid before starting Kit."""
    if args.num_envs < 1 or args.steps < 1:
        raise ValueError("--num_envs and --steps must be positive")
    # IsaacLab interprets -1 as a fresh random seed for each scene.
    if not 0 <= args.seed < 2**32:
        raise ValueError("--seed must be in [0, 2**32) for paired scene initialization")
    policies = [load_policy(spec, args.actions) for spec in args.policy]
    first = policies[0].run_dir
    config = first / "wtw_cfg.yaml"
    params = first / "parameters.yaml"
    for source in (config, params, first / "run_info.json"):
        refuse_go2_source(source)
    legacy_export = not config.is_file() and not (first / "run_info.json").is_file()
    robot = args.robot or ("go1" if legacy_export else run_robot(first))
    log_freq = RunnerCfg.log_freq
    if config.is_file():
        data = config.read_bytes()
        settings = yaml.safe_load(data)
        if params.is_file():
            log_freq = yaml.safe_load(params.read_text()).get("RunnerArgs", {}).get("log_freq", log_freq)
    else:
        # WTW's original Go1 export predates the port's YAML files.
        config = first / "parameters.pkl"
        settings = load_wtw_params(config)
        data = config.read_bytes()
    cfg, ignored = apply_params(robot_cfg(robot), settings)
    cfg.env.num_envs = args.num_envs
    validate_robot(cfg, robot)
    if log_freq < 1:
        raise ValueError("RunnerArgs.log_freq must be positive")

    source = (args.distribution or first).resolve()
    refuse_go2_source(source / "curriculum/distribution.pkl")
    cutoff = min((p.iteration for p in policies if p.iteration is not None), default=None)
    record = load_distribution(source, iteration=args.distribution_iteration, at_most=cutoff)
    validate_distribution(cfg, record)
    limits = [
        "Random draws are paired only until the first reset that differs between two rollouts.",
        "Episode lengths and sums include the initial zero-action reset step, as in training. "
        "All-step rates cover only policy actions.",
        "Strata use the reward-time command for each step and the terminal command for completed episodes. "
        "Gait labels are curriculum categories (pace and bound are physically swapped).",
        "Legacy windows begin at the first policy action. The final window is marked partial if incomplete.",
    ]
    inputs = []
    for p in policies:
        if args.out and args.out.resolve().is_relative_to(p.run_dir):
            raise ValueError(f"Refusing to write into a source run: {args.out}")
        if p.iteration is None:
            limits.append(f"{p.run_dir}: exported pair only. No numbered iteration or sampled arm is available.")
        inputs.append(dict(run_dir=str(p.run_dir), iteration=p.iteration, sha256=p.student.sha256, arms=list(p.arms)))
    if not any(p.arms for p in policies):
        raise ValueError("Exported pairs support mean actions only. Choose --actions mean or both.")
    code = code_identity(ROOT)
    meta = dict(run_dir=str(first), policies=inputs, config_path=str(config),
                config_sha256=hashlib.sha256(data).hexdigest(),
                ignored_keys=ignored, distribution=dict(path=str(source), iteration=record["iteration"]),
                history_modes=["keep", "clear"] if args.history == "both" else [args.history],
                history_clear="env.reset_history_on_episode_reset",
                seed=args.seed, num_envs=args.num_envs, steps=args.steps, dt=cfg.dt, log_freq=log_freq,
                git_commit=code["git_commit"], code=code, versions=package_versions(), argv=argv, limits=limits)
    return cfg, record, policies, dict(robot=robot, provenance=meta, results=[])


@contextmanager
def training_env(robot, cfg, device, seed):
    """Make one registered training scene with the same initial RNG streams for every arm."""
    import gymnasium as gym

    task = task_id(robot)
    scene = gym.envs.registration.load_env_creator(gym.spec(task).kwargs["env_cfg_entry_point"])()
    apply_scene_settings(scene, cfg, device=device, seed=seed)
    torch.manual_seed(seed)
    with gym.make(task, cfg=scene) as wrapped:
        yield WtwVecEnv(wrapped.unwrapped)


@contextmanager
def reward_snapshot(env):
    """Capture the active command and terminal totals between periodic resampling and reset.

    A pre-step snapshot misses the resample in _get_dones. A post-step
    snapshot sees the next episode's commands and cleared sums on done rows.
    Only this scene's reward manager is observed, for the duration of the loop.
    """
    manager = env.reward_manager
    compute = manager.compute_reward
    snapshot = {}

    def observe(state, *args, **kwargs):
        reward = compute(state, *args, **kwargs)
        # These three functions are pure. Reuse the manager's exact scales instead of
        # differencing rounded episode buffers or evaluating stateful terms twice.
        terms = {}
        for name in STRATIFIED_TERMS:
            term = manager.reward_functions.get(name)
            terms[name] = (term(state, manager.cfg) * manager.reward_scales[name]
                           if term is not None else torch.zeros_like(reward))
        snapshot.update(category=torch.tensor(env.env_command_categories, device=env.device),
                        vx=state.commands[:, 0].clone(), lengths=env.episode_length_buf.clone(),
                        episode_sums={k: v.clone() for k, v in manager.episode_sums.items()}, terms=terms)
        return reward

    manager.compute_reward = observe
    try:
        yield snapshot
    finally:
        manager.compute_reward = compute


@torch.inference_mode()
def rollout(env, policy, record, steps, log_freq):
    """Run a frozen student with the scene's history setting.

    In clear mode, env.reset_history_on_episode_reset gives the policy 29 zero
    observations followed by the first observation of the new episode.
    """
    before = policy.model_sha256()
    distribution = record["distribution"]
    env.command_manager.freeze_curriculum = True
    for name, grid in zip(env.category_names, env.curricula, strict=True):
        grid.weights[:] = distribution[f"weights_{name}"]
    env.set_health_metrics(True)
    env.reset()
    # WTW-QUIRK: training draws random lengths on the wrapper only. Keep the
    # real counters synchronized and append the explicit initial observation.
    torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
    obs = env.get_observations()
    metrics = Diagnostics(env.num_envs, env.category_names, env.wtw.normalization.clip_actions, log_freq, env.device)
    with reward_snapshot(env) as snapshot:
        for _ in range(steps):
            actions = policy(obs)
            obs, rewards, dones, infos = env.step(actions)
            metrics.step(actions, policy.action_mean, policy.latent, rewards, dones, infos, **snapshot)
    after = policy.model_sha256()
    assert before == after, "Policy weights changed during inference"
    for name, grid in zip(env.category_names, env.curricula, strict=True):
        assert np.array_equal(grid.weights, distribution[f"weights_{name}"]), f"{name} curriculum weights changed"
    return dict(model_sha256_before=before, model_sha256_after=after, curriculum_unchanged=True, **metrics.summary())


def diagnose(cfg, record, policies, report, device):
    """Measure each policy, action mode and history mode in a fresh scene.

    Clear mode enables env.reset_history_on_episode_reset so the first policy
    input contains 29 zero observations and the new episode's first observation.
    """
    meta = report["provenance"]
    for p in policies:
        for arm, history in product(p.arms, meta["history_modes"]):
            print(p.run_dir, p.iteration if p.iteration is not None else "export", arm, history, flush=True)
            scene_cfg = deepcopy(cfg)
            scene_cfg.env.reset_history_on_episode_reset = history == "clear"
            with training_env(report["robot"], scene_cfg, device, meta["seed"]) as env:
                student = p.student.to(env.device)
                if isinstance(student, CheckpointPolicy):
                    student.generator = (torch.Generator(device=env.device).manual_seed(meta["seed"])
                                         if arm == "sampled" else None)
                summary = rollout(env, student, record, meta["steps"], meta["log_freq"])
            report["results"].append(dict(run_dir=str(p.run_dir), iteration=p.iteration, arm=arm, history=history,
                                          sha256=p.student.sha256, **summary))
    return report


def display(report):
    """Print a block per history mode, with one column per policy."""
    policies = report["provenance"]["policies"]
    for index, policy in enumerate(policies, 1):
        iteration = policy["iteration"] if policy["iteration"] is not None else "export"
        print(f"P{index}  {policy['run_dir']}  {iteration}")
    for history in report["provenance"]["history_modes"]:
        print(f"\nHistory: {history}")
        _display_actions(policies, [row for row in report["results"] if row["history"] == history])


def _display_actions(policies, results):
    for arm in ("sampled", "mean"):
        rows = [row for row in results if row["arm"] == arm]
        if not rows:
            continue
        labels = [f"P{i}" for i, policy in enumerate(policies, 1) if arm in policy["arms"]]
        print(f"\n{arm:40}" + "".join(label.rjust(13) for label in labels))
        for section, keys in (("all_steps", (*ACTION_KEYS, "majority_saturated_env_share", "rew_total",
                                             *(f"rew_{k}" for k in STRATIFIED_TERMS))),
                              ("episodes", ("falls", "timeouts", "falls_per_1000_episodes", "episode_length",
                                            "rew_total", "rew_dof_pos_limits")),
                              ("last_block", ("rew_total", "rew_dof_pos_limits"))):
            for key in keys:
                if section == "last_block":
                    values = [row["legacy"][-1].get(f"train/episode/{key}/mean") for row in rows]
                else:
                    values = [row[section].get(key) for row in rows]
                print(f"{section + '/' + key:40}" + "".join(
                    ("n/a" if x is None else f"{x:.6g}").rjust(13) for x in values))


def parser() -> argparse.ArgumentParser:
    """Build a simulator-independent command line."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--policy", action="append", required=True, metavar="RUN_DIR[:ITERATION|:last]",
                     help="Trusted run (repeatable). Omission of the iteration selects last.")
    cli.add_argument("--robot", choices=tuple(ROBOT_NAMES), help="Default from the first run")
    cli.add_argument("--num_envs", type=int, default=4000, help="Training environments per scene (default %(default)s)")
    cli.add_argument("--steps", type=int, default=3000, help="Policy steps per rollout (default %(default)s)")
    cli.add_argument("--seed", type=int, default=1, help="Common scene and action noise seed (default %(default)s)")
    cli.add_argument("--actions", choices=("sampled", "mean", "both"), default="both",
                     help="Default both. Exported pairs support only mean actions.")
    cli.add_argument("--history", choices=("keep", "clear", "both"), default="keep",
                     help="Keep history across episode resets (default), clear it, or run both modes. "
                          "Clear enables env.reset_history_on_episode_reset so the first policy input is "
                          "29 zero observations followed by the new episode's first observation.")
    cli.add_argument("--distribution", type=Path, help="Trusted curriculum run (default first policy run)")
    cli.add_argument("--distribution_iteration", type=int, help="Exact record (default at or before earliest checkpoint)")
    cli.add_argument("--out", type=Path, help="JSON destination (default runs/diag/checkpoints_<timestamp>.json)")
    return cli


def main():
    """Write strict JSON and print a side-by-side comparison."""
    cli = parser()
    args, launcher_args = cli.parse_known_args()
    try:
        cfg, record, policies, report = prepare(args, sys.argv.copy())
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        cli.error(str(exc))
    path = args.out or Path("runs/diag") / f"checkpoints_{datetime.now():%Y%m%d-%H%M%S}.json"
    with simulation(args, launcher_args):
        diagnose(cfg, record, policies, report, args.device)
        write_report(path, report)
        display(report)
        print("Report:", path, flush=True)


if __name__ == "__main__":
    main()
