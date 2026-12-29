"""Offline integrity and policy-order checks for packaged WTW assets."""

import hashlib
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from wtw_isaaclab.assets.specs import DATA, GO1, GO2, MINI_CHEETAH, get_spec, match_bodies, urdf_joint_limits
from wtw_isaaclab.assets.urdf_tools import merge_fixed_joints

SOURCE = Path(__file__).resolve().parents[2] / "third_party/walk-these-ways"
GO2_SOURCE = SOURCE.with_name("walk-these-ways-go2")


def test_manifest():
    manifest = json.loads((DATA / "MANIFEST.json").read_text())
    assert manifest["wtw_commit"].startswith("0e7236b")
    assert manifest["go2_commit"].startswith("d003207")
    assert sorted(entry["path"] for entry in manifest["files"]) == sorted(
        str(path.relative_to(DATA)) for path in DATA.rglob("*") if path.is_file() and path.name != "MANIFEST.json"
    )
    go2_sources = {
        "LICENSES/walk-these-ways-go2/LICENSE": "LICENSE",
        "go2/urdf/go2.urdf": "resources/robots/go2/urdf/go2.urdf",
        "go2/urdf/go2_wtw.urdf": "generated",
    }
    for name in ("base", "calf", "calf_mirror", "foot", "hip", "thigh", "thigh_mirror"):
        go2_sources[f"go2/dae/{name}.dae"] = f"resources/robots/go2/dae/{name}.dae"
    assert {e["path"]: e["source"] for e in manifest["files"] if e.get("repo") == GO2_SOURCE.name} == go2_sources
    for entry in manifest["files"]:
        path = DATA / entry["path"]
        data = path.read_bytes()
        assert len(data) == entry["size"], path
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], path
        if entry["path"] in go2_sources or entry["source"] == "generated":
            continue
        if (SOURCE / "resources").exists():
            assert data == (SOURCE / entry["source"]).read_bytes(), path
    if (GO2_SOURCE / "resources").exists():
        # Only the isolated interpreter reads the fork, even under ordinary pytest.
        script = """
import filecmp, json, sys
from pathlib import Path

data, repo = map(Path, sys.argv[1:])
for path, source in json.load(sys.stdin).items():
    if source != "generated":
        assert filecmp.cmp(data / path, repo / source, shallow=False), path
"""
        subprocess.run([sys.executable, "-I", "-c", script, DATA, GO2_SOURCE],
                       input=json.dumps(go2_sources), text=True, check=True)
    assert GO1.actuator_net.is_file()
    assert GO2.actuator_net == GO1.actuator_net
    assert MINI_CHEETAH.actuator_net is None


@pytest.mark.parametrize("spec,keep", [
    (GO1, ["*_foot_fixed"]),
    (MINI_CHEETAH, ["*_foot_fixed"]),
    (GO2, ["Head_upper_joint", "Head_lower_joint", "*_foot_joint"]),
])
def test_reproducible_merge_and_meshes(tmp_path, spec, keep):
    # Preserve the relative URDF/mesh layout used by the path rewriter.
    original = spec.urdf.with_stem(spec.urdf.stem.removesuffix("_wtw"))
    copied = tmp_path / original.name
    shutil.copyfile(original, copied)
    merged = tmp_path / spec.urdf.name
    merge_fixed_joints(copied, merged, keep_joint_patterns=keep)
    assert merged.read_bytes() == spec.urdf.read_bytes()
    for mesh in ET.parse(spec.urdf).iter("mesh"):
        path = (spec.urdf.parent / mesh.attrib["filename"]).resolve()
        assert path.is_relative_to(DATA) and path.is_file()


@pytest.mark.parametrize("spec,effort,velocity", [
    (GO1, [33.5] * 3, [50, 28, 28]),
    (MINI_CHEETAH, [18, 18, 26], [40, 40, 26]),
    # GO2-REF: resources/robots/go2/urdf/go2.urdf:170,225,280 specify effort and speed limits.
    (GO2, [23.7, 23.7, 35.55], [30.1, 30.1, 20.07]),
])
def test_policy_order_and_limits(spec, effort, velocity):
    assert get_spec(spec.name) == spec
    legs = ("FL", "FR", "RL", "RR")
    assert spec.joint_names == tuple(f"{leg}_{part}_joint" for leg in legs for part in ("hip", "thigh", "calf"))
    assert spec.foot_names == tuple(f"{leg}_foot" for leg in legs)
    tree = ET.parse(spec.urdf)
    assert set(spec.joint_names) == {j.get("name") for j in tree.findall("joint[@type='revolute']")}
    assert {spec.base_name, *spec.foot_names} <= {link.get("name") for link in tree.findall("link")}
    limits = urdf_joint_limits(spec)
    np.testing.assert_array_equal(limits["effort"], effort * 4)
    np.testing.assert_array_equal(limits["velocity"], velocity * 4)
    for key in ("lower", "upper"):
        expected = [float(tree.find(f"joint[@name='{name}']/limit").get(key)) for name in spec.joint_names]
        np.testing.assert_array_equal(limits[key], expected)
    if spec == GO2:
        # GO2-REF: resources/robots/go2/urdf/go2.urdf:225,743 give different front and rear thigh limits.
        lower = [-1.0472, -1.5708, -2.7227] * 2 + [-1.0472, -0.5236, -2.7227] * 2
        upper = [1.0472, 3.4907, -0.83776] * 2 + [1.0472, 4.5379, -0.83776] * 2
        np.testing.assert_array_equal(limits["lower"], lower)
        np.testing.assert_array_equal(limits["upper"], upper)


def test_contact_matching():
    names = ["base", "FR_calf", "FR_thigh", "FL_calf"]
    assert match_bodies(names, ["thigh", "calf", "FR"]) == [
        "FR_thigh", "FR_calf", "FL_calf", "FR_calf", "FR_thigh"
    ]


def test_filtered_collision_pairs():
    assert GO1.filtered_collision_pairs == ()
    assert MINI_CHEETAH.filtered_collision_pairs == (("FL_hip", "FR_hip"), ("RL_hip", "RR_hip"))
    tree = ET.parse(MINI_CHEETAH.urdf)
    links = {link.attrib["name"] for link in tree.findall("link")}
    adjacent = {
        frozenset(joint.find(role).attrib["link"] for role in ("parent", "child"))
        for joint in tree.findall("joint")
    }
    for pair in MINI_CHEETAH.filtered_collision_pairs:
        assert set(pair) <= links
        assert frozenset(pair) not in adjacent
