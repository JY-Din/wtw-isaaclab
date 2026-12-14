"""Portable JSON reports for fixed-command measurements."""

import hashlib
import json
import subprocess
from pathlib import Path

from .config import ROOT
from .policy import FILES


def provenance(run_dir: Path, checkpoint_dir: Path, argv: list[str], dt: float, steps: int, settings: dict) -> dict:
    """Identify the evaluated code, policy files and policy period in seconds."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    hashes = {name: hashlib.sha256((checkpoint_dir / name).read_bytes()).hexdigest() for name in FILES}
    return dict(run_dir=str(run_dir.resolve()), checkpoint_dir=str(checkpoint_dir.resolve()), sha256=hashes,
                git_commit=commit, argv=argv, dt=dt, steps=steps, **settings)


def write_report(path: Path, report: dict) -> None:
    """Save strict JSON outside the input run and vendored source trees."""
    target = path.resolve()
    if any(target.is_relative_to(p.resolve()) for p in
           (ROOT / "third_party", Path(report["provenance"]["run_dir"]))):
        raise ValueError(f"Refusing to write into a source run or third_party: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
