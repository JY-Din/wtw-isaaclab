"""Convert the public Go2 release to a local CPU run with python -I."""

import argparse
import copy
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wtw_isaaclab import task_id
from wtw_isaaclab.config.wtw_cfg import WtwCfg, apply_params, go2_cfg
from wtw_isaaclab.eval import static_pickle
from wtw_isaaclab.eval.config import GO2_REFERENCE, GO2_ROOT
from wtw_isaaclab.eval.policy import checkpoint_iteration, jit_matches_weights
from wtw_isaaclab.learn.actor_critic import ActorCritic
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg
from wtw_isaaclab.provenance import code_identity, package_versions

RELEASE = GO2_ROOT / "runs/gait-conditioned-agility/pretrain-go2/train/142238.667503"
WEIGHTS = "checkpoints/ac_weights_last.pt"
DISTRIBUTION = "curriculum/distribution.pkl"
INPUTS = ("parameters.pkl", "metrics.pkl", DISTRIBUTION, WEIGHTS)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _plain(value, dropped: list[str], memo: dict, path: str = ""):
    """Convert arrays to lists and omit tensor stubs, retaining their source paths."""
    if isinstance(value, np.generic):
        return value.tolist()
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, np.ndarray):
        result = value.tolist()
    elif isinstance(value, (dict, tuple, list)):
        mapping = isinstance(value, dict)
        result = {} if mapping else []
        for key, item in (value.items() if mapping else enumerate(value)):
            child = f"{path}.{key}".lstrip(".") if mapping else f"{path}[{key}]"
            if isinstance(item, static_pickle.TensorStub):
                dropped.append(child)
            elif mapping:
                result[key] = _plain(item, dropped, memo, child)
            else:
                result.append(_plain(item, dropped, memo, child))
    else:
        return value
    memo[id(value)] = result
    return result


def _parameters(records: list, run_dir: Path) -> tuple[WtwCfg, ACCfg, RunnerCfg, list, list, list]:
    dropped = []
    if not records or not isinstance(records[0], dict):
        raise ValueError("Expected a parameters.pkl configuration record")
    params = _plain(records[0], dropped, {})
    defaults = go2_cfg()
    cfg, ignored = apply_params(defaults, params["Cfg"])
    before, effective = asdict(defaults), asdict(cfg)
    changed = sorted(f"{section}.{key}" for section, fields in effective.items()
                     for key, value in fields.items() if before[section][key] != value)
    ac = ACCfg(**params["AC_Args"])
    ppo = PPOCfg(**params["PPO_Args"])
    runner = RunnerCfg(**params["RunnerArgs"])
    learner = dict(AC_Args=asdict(ac), PPO_Args=asdict(ppo), RunnerArgs=asdict(runner))
    (run_dir / "release_params.yaml").write_text(yaml.safe_dump(params))
    (run_dir / "wtw_cfg.yaml").write_text(yaml.safe_dump(effective))
    (run_dir / "parameters.yaml").write_text(yaml.safe_dump(learner))
    return cfg, ac, runner, ignored, changed, dropped


def _metrics(rows: list, run_dir: Path, log_freq: int) -> int:
    with (run_dir / "metrics.jsonl").open("w") as stream:
        for row in rows:
            if not isinstance(row, dict) or not all(isinstance(key, str) for key in row):
                raise ValueError("Expected a metrics dictionary with string keys")
            plain = {key: v.item() if isinstance(v, np.generic) else v for key, v in row.items()}
            if type(plain.get("iterations")) is not int or not all(type(v) in (float, int) for v in plain.values()):
                raise ValueError("Expected numeric metrics with an integer iteration")
            print(json.dumps(plain, allow_nan=False), file=stream)
    if not rows or rows[-1].get("iterations") != 19_990 or log_freq != 10:
        raise ValueError("Expected a last logged iteration of 19990 and log_freq 10")
    # GO2-REF: go2_gym_learn/ppo_cse/__init__.py:253-257 saves after the last
    # iteration. The last logged block starts at 19,990 and spans 10 updates.
    return int(rows[-1]["iterations"]) + log_freq - 1


def _curriculum(records: list, run_dir: Path) -> None:
    """Rewrite only plain dictionaries and numerical grids as Logger.append_pkl records."""
    path = run_dir / DISTRIBUTION
    path.parent.mkdir()
    if not records:
        raise ValueError("Missing curriculum records")
    with path.open("wb") as stream:
        for record in records:
            iteration = record["iteration"]
            distribution = {}
            for key, value in record["distribution"].items():
                if (type(key) is not str or not key.startswith(("weights_", "grid_"))
                        or not isinstance(value, np.ndarray) or value.dtype.kind not in "fiu"):
                    raise ValueError("Invalid curriculum array")
                distribution[key] = np.asarray(value, dtype=np.float64)
            if not distribution or not isinstance(iteration, (int, np.integer)):
                raise ValueError("Invalid curriculum record")
            pickle.dump(dict(iteration=int(iteration), distribution=distribution), stream)


def _checkpoints(path: Path, run_dir: Path, cfg: WtwCfg, ac: ACCfg, iteration: int, timesteps: int) -> None:
    """Rebuild Runner._save's exports from our own model, ignoring upstream JIT files."""
    env = cfg.env
    width = env.num_observations * env.num_observation_history
    with torch.device("cpu"):
        model = ActorCritic(env.num_observations, env.num_privileged_obs, width, env.num_actions, ac)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)

    folder = run_dir / "checkpoints"
    folder.mkdir()
    numbered = folder / f"ac_weights_{iteration:06d}.pt"
    last = folder / "ac_weights_last.pt"
    torch.save(model.state_dict(), numbered)
    shutil.copyfile(numbered, last)
    counters = json.dumps(dict(iteration=iteration, timesteps=timesteps)) + "\n"
    for weights in (numbered, last):
        weights.with_suffix(".json").write_text(counters)
    for name, module in (("adaptation_module", model.adaptation_module), ("body", model.actor_body)):
        torch.jit.script(copy.deepcopy(module).cpu()).save(str(folder / f"{name}_latest.jit"))
    if checkpoint_iteration(folder) != 19_999 or not jit_matches_weights(run_dir, folder):
        raise ValueError("Converted checkpoint or TorchScript verification failed")


def _write_run(source: Path, run_dir: Path) -> dict:
    inputs = {}

    def records(name):
        data = (source / name).read_bytes()
        inputs[name] = hashlib.sha256(data).hexdigest()
        return static_pickle.load_all(data)

    cfg, ac, runner, ignored, changed, dropped = _parameters(records("parameters.pkl"), run_dir)
    iteration = _metrics(records("metrics.pkl"), run_dir, runner.log_freq)
    _curriculum(records(DISTRIBUTION), run_dir)
    timesteps = (iteration + 1) * runner.num_steps_per_env * cfg.env.num_envs
    inputs[WEIGHTS] = _sha256(source / WEIGHTS)
    _checkpoints(source / WEIGHTS, run_dir, cfg, ac, iteration, timesteps)

    # A synthetic fixture outside the checkout has no upstream commit.
    commit, run = None, source.name
    if source.is_relative_to(GO2_ROOT):
        commit = subprocess.check_output(["git", "-C", GO2_ROOT, "rev-parse", "HEAD"], text=True).strip()
        run = str(source.relative_to(GO2_ROOT))
    outputs = {str(p.relative_to(run_dir)): _sha256(p) for p in sorted(run_dir.rglob("*")) if p.is_file()}
    reference = dict(repo=GO2_ROOT.name, commit=commit, run=run, inputs=inputs, outputs=outputs,
                     final_iteration=iteration, dropped=dropped)
    info = dict(robot="go2", task=task_id("go2"), num_envs=cfg.env.num_envs, seed=None, reference=reference,
                ignored_keys=ignored, changed_keys=changed, code=code_identity(ROOT), versions=package_versions())
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info


def convert(source: Path, destination: Path, *, force: bool = False) -> dict:
    """Stage and verify the complete release before replacing a destination."""
    source = source.resolve()
    if source.is_relative_to(GO2_ROOT) and not sys.flags.isolated:
        raise ValueError("Use python -I scripts/import_go2_reference.py to read the Go2 reference")
    for name in INPUTS:
        path = source / name
        if path.resolve() != path:
            raise ValueError(f"Refusing linked release input {path}")
    if destination.is_symlink():
        raise ValueError(f"Refusing linked destination {destination}")
    destination = destination.resolve()
    if (destination.is_relative_to(ROOT / "third_party") or ROOT.is_relative_to(destination)
            or destination.is_relative_to(source) or source.is_relative_to(destination)):
        raise ValueError(f"Refusing to overwrite source files in {destination}")
    if destination.exists() and (not force or not destination.is_dir()):
        raise FileExistsError(f"{destination} already exists. Use --force to replace a run directory.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as temp:
        stage = Path(temp)
        info = _write_run(source, stage)
        if destination.exists():
            if not force:
                raise FileExistsError(destination)
            # Keep the previous run until the verified replacement is in place.
            previous = stage.with_name(stage.name + "-previous")
            destination.rename(previous)
            try:
                stage.rename(destination)
            except OSError:
                previous.rename(destination)
                raise
            shutil.rmtree(previous)
        else:
            stage.rename(destination)
    print("Changed keys:", ", ".join(info["changed_keys"]))
    return info


def main() -> None:
    """Import the release without launching a simulator or loading foreign code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RELEASE)
    parser.add_argument("--dest", "--destination", type=Path, default=GO2_REFERENCE)
    parser.add_argument("--force", action="store_true", help="Replace an existing run after successful verification")
    args = parser.parse_args()
    try:
        convert(args.source, args.dest, force=args.force)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
