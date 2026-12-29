"""Portable JSON reports for fixed-command and final-policy measurements."""

import json
from pathlib import Path

from wtw_isaaclab.provenance import code_identity, package_versions

from .config import ROOT
from .policy import CheckpointPolicy, JitPolicy

CRITERIA_VERSION = "v4 (2026-12-23)"


def provenance(run_dir: Path, checkpoint_dir: Path, argv: list[str], dt: float, steps: int, settings: dict,
               policy: JitPolicy | CheckpointPolicy) -> dict:
    """Identify the evaluated code, policy files and policy period in seconds."""
    code = code_identity(ROOT)
    return dict(run_dir=str(run_dir.resolve()), checkpoint_dir=str(checkpoint_dir.resolve()), sha256=policy.sha256,
                git_commit=code["git_commit"], code=code, versions=package_versions(),
                argv=argv, dt=dt, steps=steps, criteria_version=CRITERIA_VERSION, **settings)


def write_report(path: Path, report: dict) -> None:
    """Save strict JSON outside the input run and vendored source trees."""
    target = path.resolve()
    meta = report["provenance"]
    sources = [ROOT / "third_party", Path(meta["run_dir"])]
    if "distribution" in meta:
        sources.append(Path(meta["distribution"]["path"]))
    if any(target.is_relative_to(p.resolve()) for p in sources):
        raise ValueError(f"Refusing to write into a source run or third_party: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
