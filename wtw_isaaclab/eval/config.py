"""Load trusted policy metadata and apply the fixed-command play settings."""

import io
import json
import os
import pickle
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from wtw_isaaclab.config.wtw_cfg import WtwCfg, apply_params, go1_cfg, mini_cheetah_cfg, play_cfg

ROOT = Path(__file__).resolve().parents[2]
WTW_ROOT = Path(os.getenv("WTW_ROOT", ROOT / "third_party/walk-these-ways"))
RELEASE = WTW_ROOT / "runs/gait-conditioned-agility/pretrain-v0/train/025417.456545"


class _CPUUnpickler(pickle.Unpickler):
    """Remap the release's unused CUDA terrain storage without patching torch."""

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def run_robot(run_dir: Path) -> str:
    """Read the robot from an IsaacLab training run."""
    return json.loads((run_dir / "run_info.json").read_text())["robot"]


def evaluation_cfg(run_dir: Path, robot: str, num_envs: int, episode_s: float = 20,
                   *, pretrained: bool = True) -> tuple[WtwCfg, dict]:
    """Apply run settings and record overrides for an episode lasting episode_s seconds."""
    if pretrained:
        with (run_dir / "parameters.pkl").open("rb") as stream:
            params = _CPUUnpickler(stream).load()["Cfg"]
    else:
        params = yaml.safe_load((run_dir / "wtw_cfg.yaml").read_text())
    factory = {"go1": go1_cfg, "mini_cheetah": mini_cheetah_cfg}[robot]
    original, ignored = apply_params(factory(), params)
    cfg = play_cfg(original)
    cfg.env.num_envs = num_envs
    # DEVIATION: avoid WTW play.py's random command at 10 s, including reset's extra step.
    cfg.commands.resampling_time = max(episode_s, cfg.env.episode_length_s) + 1
    # Include play settings even when already at their requested values.
    before = asdict(original)
    overrides = {}
    for section, fields in asdict(cfg).items():
        for key, value in fields.items():
            old = before[section][key]
            path = f"{section}.{key}"
            play_flag = (section == "domain_rand" and key.startswith("randomize_")
                         and key != "randomize_rigids_after_start")
            if old != value or play_flag or path in {
                "control.control_type", "env.num_envs", "commands.resampling_time",
                "domain_rand.push_robots", "domain_rand.lag_timesteps",
            }:
                overrides[path] = {"from": old, "to": value}
    return cfg, dict(ignored_keys=ignored, overrides=overrides)
