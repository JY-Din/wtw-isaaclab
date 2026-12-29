"""Vendor WTW robot assets and record their provenance with python -I."""

import hashlib
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SOURCE = ROOT / "third_party/walk-these-ways"
GO2_SOURCE = ROOT / "third_party/walk-these-ways-go2"
DATA = ROOT / "wtw_isaaclab/assets/data"


def _commit(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    """Copy active resources, merge fixed links, and hash the outputs."""
    if not sys.flags.isolated:
        raise SystemExit("Run with python -I scripts/copy_wtw_assets.py to read the Go2 reference")

    from wtw_isaaclab.assets.urdf_tools import merge_fixed_joints

    sources = {}

    def copy(source: Path, relative: Path | str, repo: Path = SOURCE) -> Path:
        if repo == GO2_SOURCE and source.resolve() != source:
            raise ValueError(f"Unexpected Go2 asset symlink: {source}")
        path = DATA / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        sources[path] = (repo, str(source.relative_to(repo)))
        return path

    copy(SOURCE / "LICENSE", "LICENSES/LICENSE")
    for source in (SOURCE / "LICENSES").rglob("*"):
        if source.is_file():
            copy(source, source.relative_to(SOURCE))
    copy(GO2_SOURCE / "LICENSE", "LICENSES/walk-these-ways-go2/LICENSE", GO2_SOURCE)
    net = "actuator_nets/unitree_go1.pt"
    copy(SOURCE / "resources" / net, net)
    # WTW-QUIRK: IsaacGym collapses every fixed joint except those marked dont_collapse.
    # GO2-REF: resources/robots/go2/urdf/go2.urdf:72,110,369,628,887,1146 retain both heads and the feet.
    for repo, relative, keep in (
        (SOURCE, "go1/urdf/go1.urdf", ["*_foot_fixed"]),
        (SOURCE, "mini_cheetah/urdf/mini_cheetah_simple.urdf", ["*_foot_fixed"]),
        (GO2_SOURCE, "go2/urdf/go2.urdf", ["Head_upper_joint", "Head_lower_joint", "*_foot_joint"]),
    ):
        robots = repo / "resources/robots"
        source = robots / relative
        urdf = copy(source, relative, repo)
        for filename in {mesh.attrib["filename"] for mesh in ET.parse(urdf).iter("mesh")}:
            path = (source.parent / filename).resolve()
            if repo == GO2_SOURCE and (path.parent != robots / "go2/dae" or path.suffix != ".dae"):
                raise ValueError(f"Unexpected Go2 mesh: {filename}")
            copy(path, path.relative_to(robots), repo)
        merged = urdf.with_stem(urdf.stem + "_wtw")
        merge_fixed_joints(urdf, merged, keep_joint_patterns=keep)
        sources[merged] = (repo, "generated")

    files = []
    for path, (repo, source) in sorted(sources.items()):
        entry = dict(path=str(path.relative_to(DATA)), source=source, size=path.stat().st_size,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if repo != SOURCE:
            entry["repo"] = repo.name
        files.append(entry)
    manifest = dict(wtw_commit=_commit(SOURCE), go2_commit=_commit(GO2_SOURCE), files=files)
    (DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
