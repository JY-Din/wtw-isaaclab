"""Export a Go1 training run's parameters.pkl for WTW's go1_gym_deploy."""

import argparse
import json
import os
import pickle
from dataclasses import fields, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from wtw_isaaclab.config.wtw_cfg import WtwCfg, apply_params, go1_cfg


def _plain(value):
    """Strip dataclasses and numeric array types, including in direct config overrides."""
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):  # NumPy arrays and scalars, torch tensors
        return value.tolist()
    return value


def deploy_parameters(cfg: WtwCfg) -> dict:
    """Return the training config plus LCMAgent's settings for the 70-feature policy."""
    data = _plain(cfg)
    del data["env"]["reset_history_on_episode_reset"]  # Training only.
    data["env"].update(observe_vel=False, observe_only_lin_vel=False, observe_yaw=False,
                       observe_contact_states=False)
    # LCMAgent defaults to unit scales when training used unscaled joint angles.
    data["init_state"].update(default_hip_scales=1.0, default_thigh_scales=1.0, default_calf_scales=1.0)
    # Keep WTW's unused height sampling grid (m) and scale for the optional height branch.
    data["terrain"].update(measure_heights=False, measured_points_x=[i / 10 for i in range(-8, 9)],
                           measured_points_y=[i / 10 for i in range(-5, 6)])
    data["obs_scales"]["height_measurements"] = 5.0
    data["normalization"]["obs_scales"] = data["obs_scales"]  # LCMAgent's fallback location
    return {"Cfg": data}


def write_deploy_parameters(run_dir: str | Path, cfg: WtwCfg, *, overwrite: bool = True) -> Path:
    """Atomically publish the deploy pickle and return its path."""
    path = Path(run_dir) / "parameters.pkl"
    stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            pickle.dump(deploy_parameters(cfg), stream, protocol=4)
        if overwrite:
            os.replace(temp, path)
        else:
            os.link(temp, path)  # Fail atomically if another writer already created it.
    finally:
        temp.unlink(missing_ok=True)
    return path


def main() -> None:
    """Backfill the deploy pickle from a saved Go1 training configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--force", action="store_true", help="Replace an existing parameters.pkl")
    args = parser.parse_args()
    try:
        info = json.loads((args.run_dir / "run_info.json").read_text())
        robot = info.get("robot") if isinstance(info, dict) else None
        if robot != "go1":
            parser.error(f"Only Go1 runs can be exported, got robot {robot!r}")
        saved = yaml.safe_load((args.run_dir / "wtw_cfg.yaml").read_text())
        if not isinstance(saved, dict):
            parser.error("wtw_cfg.yaml must contain a configuration mapping")
        cfg, _ = apply_params(go1_cfg(), saved)
        path = write_deploy_parameters(args.run_dir, cfg, overwrite=args.force)
    except FileExistsError:
        parser.error("parameters.pkl already exists. Use --force to replace it.")
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(path)


if __name__ == "__main__":
    main()
