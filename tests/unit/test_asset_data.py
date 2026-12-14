"""Offline integrity and policy-order checks for packaged WTW assets."""

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from wtw_isaaclab.assets.specs import DATA, GO1, MINI_CHEETAH, get_spec, match_bodies, urdf_joint_limits
from wtw_isaaclab.assets.urdf_tools import merge_fixed_joints

SOURCE = Path(__file__).resolve().parents[2] / "third_party/walk-these-ways"


def test_manifest():
    manifest = json.loads((DATA / "MANIFEST.json").read_text())
    assert manifest["wtw_commit"].startswith("0e7236b")
    assert sorted(entry["path"] for entry in manifest["files"]) == sorted(
        str(path.relative_to(DATA)) for path in DATA.rglob("*") if path.is_file() and path.name != "MANIFEST.json"
    )
    for entry in manifest["files"]:
        path = DATA / entry["path"]
        data = path.read_bytes()
        assert len(data) == entry["size"], path
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], path
        if (SOURCE / "resources").exists() and entry["source"] != "generated":
            assert data == (SOURCE / entry["source"]).read_bytes(), path
    assert GO1.actuator_net.is_file()
    assert MINI_CHEETAH.actuator_net is None


@pytest.mark.parametrize("spec", [GO1, MINI_CHEETAH])
def test_reproducible_merge_and_meshes(tmp_path, spec):
    # Preserve the relative URDF/mesh layout used by the path rewriter.
    original = spec.urdf.with_stem(spec.urdf.stem.removesuffix("_wtw"))
    copied = tmp_path / original.name
    shutil.copyfile(original, copied)
    merged = tmp_path / spec.urdf.name
    merge_fixed_joints(copied, merged, keep_joint_patterns=["*_foot_fixed"])
    assert merged.read_bytes() == spec.urdf.read_bytes()
    for mesh in ET.parse(spec.urdf).iter("mesh"):
        path = (spec.urdf.parent / mesh.attrib["filename"]).resolve()
        assert path.is_relative_to(DATA) and path.is_file()


@pytest.mark.parametrize("spec,effort,velocity", [
    (GO1, [33.5] * 3, [50, 28, 28]),
    (MINI_CHEETAH, [18, 18, 26], [40, 40, 26]),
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
