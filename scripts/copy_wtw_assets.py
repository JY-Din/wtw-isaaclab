"""Vendor WTW robot assets and record their provenance."""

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
DATA = ROOT / "wtw_isaaclab/assets/data"


def main() -> None:
    """Copy active resources, merge fixed links, and hash the outputs."""
    from wtw_isaaclab.assets.urdf_tools import merge_fixed_joints

    commit = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    sources = {}

    def copy(source: Path, relative: Path | str) -> Path:
        path = DATA / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        sources[path] = str(source.relative_to(SOURCE))
        return path

    copy(SOURCE / "LICENSE", "LICENSES/LICENSE")
    for source in (SOURCE / "LICENSES").rglob("*"):
        if source.is_file():
            copy(source, source.relative_to(SOURCE))
    net = "actuator_nets/unitree_go1.pt"
    copy(SOURCE / "resources" / net, net)
    robots = SOURCE / "resources/robots"
    for relative in ("go1/urdf/go1.urdf", "mini_cheetah/urdf/mini_cheetah_simple.urdf"):
        source = robots / relative
        urdf = copy(source, relative)
        for mesh in ET.parse(source).iter("mesh"):
            path = (source.parent / mesh.attrib["filename"]).resolve()
            copy(path, path.relative_to(robots))
        merged = urdf.with_stem(urdf.stem + "_wtw")
        # WTW-QUIRK: collapse fixed joints except the dont_collapse feet.
        merge_fixed_joints(urdf, merged, keep_joint_patterns=["*_foot_fixed"])
        sources[merged] = "generated"

    files = [
        dict(path=str(path.relative_to(DATA)), source=sources[path], size=path.stat().st_size,
             sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(sources)
    ]
    (DATA / "MANIFEST.json").write_text(json.dumps(dict(wtw_commit=commit, files=files), indent=2) + "\n")


if __name__ == "__main__":
    main()
