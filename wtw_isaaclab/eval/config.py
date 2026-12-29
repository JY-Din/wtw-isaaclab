"""Load trusted policy metadata and validate evaluation options before Kit starts."""

import hashlib
import io
import json
import math
import os
import pickle
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from wtw_isaaclab.config.wtw_cfg import WtwCfg, apply_params, play_cfg, robot_cfg

from .acceptance import SUITES

ROOT = Path(__file__).resolve().parents[2]
WTW_ROOT = Path(os.getenv("WTW_ROOT", ROOT / "third_party/walk-these-ways"))
RELEASE = WTW_ROOT / "runs/gait-conditioned-agility/pretrain-v0/train/025417.456545"
GO2_ROOT = ROOT / "third_party/walk-these-ways-go2"
GO2_REFERENCE = ROOT / "runs/reference/go2/142238.667503"


def refuse_go2_source(path: Path) -> None:
    """Keep raw Go2 fork files out of readers for trusted run artifacts."""
    if path.resolve().is_relative_to(GO2_ROOT.resolve()):
        raise ValueError(f"Untrusted Go2 source {path}. Run scripts/import_go2_reference.py first.")


def check_checkpoint_source(checkpoints: Path) -> None:
    """Check individual policy files so a symlink cannot select the fork's TorchScript."""
    from .policy import FILES

    for name in (*FILES, "ac_weights_last.pt"):
        refuse_go2_source(checkpoints / name)


class _CPUUnpickler(pickle.Unpickler):
    """Remap the release's unused CUDA terrain storage without patching torch."""

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def _wtw_params(data: bytes) -> dict:
    return _CPUUnpickler(io.BytesIO(data)).load()["Cfg"]


def load_wtw_params(path: Path) -> dict:
    """Read a Cfg mapping from YAML or a trusted WTW pickle with CPU storage."""
    refuse_go2_source(path)
    if path.suffix == ".yaml":
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict) or not isinstance(data.get("Cfg"), dict):
            raise ValueError(f"--wtw_params requires a top-level Cfg mapping in {path}")
        return data["Cfg"]
    return _wtw_params(path.read_bytes())


def run_robot(run_dir: Path) -> str:
    """Read the robot from an IsaacLab training run."""
    path = run_dir / "run_info.json"
    refuse_go2_source(path)
    return json.loads(path.read_text())["robot"]


def validate_eval_cfg(cfg: WtwCfg, final: bool) -> None:
    """Check the gait conventions assumed by the fixed and curriculum commands."""
    if cfg.commands.pacing_offset:
        raise ValueError("Evaluation requires commands.pacing_offset=False")
    if final and not cfg.commands.gaitwise_curricula:
        raise ValueError("--final requires commands.gaitwise_curricula=True")


def parse_seeds(value: str | None, *, final: bool, dr: str) -> list[int]:
    """Resolve scene seeds and reject duplicates that would overwrite a reported rollout."""
    if value is None:
        return [1, 2, 3] if final and dr == "train" else [1]
    fields = [part.strip() for part in value.split(",")]
    if not all(field.isdecimal() and int(field) > 0 for field in fields):
        raise ValueError("--seeds requires comma-separated positive integers")
    seeds = list(map(int, fields))
    if len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must be distinct")
    return seeds


def is_go2_reference(run_dir: Path) -> bool:
    """Identify a converted Go2 release by its run metadata."""
    path = run_dir / "run_info.json"
    refuse_go2_source(path)
    return isinstance(json.loads(path.read_text()).get("reference"), dict)


def load_reference_report(path: Path, out: Path) -> dict:
    """Read the comparison input before launch, protecting it from output aliases."""
    refuse_go2_source(path)
    target = out.resolve()
    if target == path.resolve() or (target.exists() and target.samefile(path)):
        raise ValueError("--out must not overwrite --reference_report")
    report = json.loads(path.read_text())
    if not isinstance(report, dict):
        raise ValueError("--reference_report must contain a JSON object")
    # Missing measurements and protocol mismatches belong in the scored report.
    # Catch malformed input types before spending a rollout on an unreadable file.
    meta = report.get("provenance", {})
    if (not isinstance(report.get("protocol", {}), dict) or not isinstance(meta, dict)
            or not isinstance(meta.get("distribution", {}), dict)):
        raise ValueError("--reference_report has malformed protocol or provenance")
    checks = report.get("checks", [])
    if not isinstance(checks, list):
        raise ValueError("--reference_report checks must be a list")
    for row in checks:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in ("suite", "metric")):
            raise ValueError("--reference_report has a malformed check")
        value = row.get("value")
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError("--reference_report measurements must be finite numbers or null")
    return report


def _validate_mode(robot: str, *, pretrained: bool) -> None:
    if pretrained and robot != "go1":
        raise ValueError("Pretrained WTW evaluation is Go1-only. Pass a run with wtw_cfg.yaml.")


def validate_eval_args(args: Namespace, robot: str, cfg: WtwCfg, *, pretrained: bool) -> list[str]:
    """Check the requested protocol and return the names of any fixed-command suites."""
    _validate_mode(robot, pretrained=pretrained)
    if getattr(args, "reference_report", None) is not None:
        if not args.final or robot != "go2":
            raise ValueError("--reference_report requires --final on a Go2 run")
        if is_go2_reference(args.run_dir):
            raise ValueError("--reference_report cannot be used on the reference run itself")
    validate_eval_cfg(cfg, args.final)
    if not math.isfinite(args.episode_s) or round(args.episode_s / cfg.dt) < 1 or args.num_envs < 1:
        raise ValueError("Need at least one policy step and one environment")
    if args.final:
        if pretrained and args.run_dir.resolve() != RELEASE.resolve():
            raise ValueError("The --final reference requires the released WTW run")
        if robot not in ("go1", "go2"):
            raise ValueError("--final supports Go1 and Go2 runs only")
        if args.suites:
            raise ValueError("--suites selects fixed commands and cannot be combined with --final")
        return []
    if args.dr == "train":
        raise ValueError("--dr train requires --final")
    if args.distribution is not None or args.distribution_iteration is not None:
        raise ValueError("--distribution and --distribution_iteration require --final")
    if args.episode_s > cfg.env.episode_length_s:
        raise ValueError(f"--episode_s exceeds the run's env.episode_length_s ({cfg.env.episode_length_s} s)")
    suites = SUITES[robot]
    names = [s.strip() for s in args.suites.split(",")] if args.suites else list(suites)
    if set(names) - suites.keys():
        raise ValueError(f"Choose suites from {', '.join(suites)}")
    return names


def evaluation_cfg(run_dir: Path, robot: str, num_envs: int, episode_s: float = 20,
                   *, pretrained: bool = True, domain_rand: bool = False, final: bool = False) -> tuple[WtwCfg, dict]:
    """Apply run settings and record overrides for an episode lasting episode_s seconds."""
    _validate_mode(robot, pretrained=pretrained)
    config_path = run_dir / ("parameters.pkl" if pretrained else "wtw_cfg.yaml")
    refuse_go2_source(config_path)
    data = config_path.read_bytes()
    params = _wtw_params(data) if pretrained else yaml.safe_load(data)
    original, ignored = apply_params(robot_cfg(robot), params)
    cfg = play_cfg(original)
    before = asdict(original)
    if domain_rand:
        # Record the restoration relative to the play settings it replaces.
        before["domain_rand"] = asdict(cfg.domain_rand)
        cfg.domain_rand = original.domain_rand
    cfg.env.num_envs = num_envs
    cfg.env.send_timeouts = True
    # DEVIATION: avoid WTW play.py's random command at 10 s, including reset's extra step.
    cfg.commands.resampling_time = max(episode_s, cfg.env.episode_length_s) + 1
    if final:
        cfg.env.episode_length_s = episode_s
    # Include play settings even when already at their requested values.
    overrides = {}
    for section, fields in asdict(cfg).items():
        for key, value in fields.items():
            old = before[section][key]
            path = f"{section}.{key}"
            play_flag = (section == "domain_rand" and key.startswith("randomize_")
                         and key != "randomize_rigids_after_start")
            if old != value or play_flag or path in {
                "control.control_type", "env.num_envs", "env.send_timeouts", "commands.resampling_time",
                "domain_rand.push_robots", "domain_rand.lag_timesteps",
            }:
                overrides[path] = {"from": old, "to": value}
    return cfg, dict(ignored_keys=ignored, overrides=overrides, config_path=str(config_path.resolve()),
                     config_sha256=hashlib.sha256(data).hexdigest())
