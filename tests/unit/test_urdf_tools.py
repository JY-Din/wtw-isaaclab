"""Independent zero-pose kinematics and Isaac Sim breadcrumb checks."""

import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from wtw_isaaclab.assets.specs import DATA
from wtw_isaaclab.assets.urdf_tools import merge_fixed_joints

ROBOTS = Path(__file__).resolve().parents[2] / "third_party/walk-these-ways/resources/robots"
GO1 = ROBOTS / "go1/urdf/go1.urdf"
MINI = ROBOTS / "mini_cheetah/urdf/mini_cheetah_simple.urdf"
GO2 = DATA / "go2/urdf/go2.urdf"
LEGS = ("FL", "FR", "RL", "RR")
KEEP = ["*_foot_fixed"]
GO2_KEEP = ["Head_upper_joint", "Head_lower_joint", "*_foot_joint"]


def _pose(element):
    """Read a homogeneous transform (m), applying roll, pitch, yaw in radians."""
    origin = element.find("origin")
    transform = np.eye(4)
    if origin is not None:
        transform[:3, 3] = origin.get("xyz", "0 0 0").split()
        for axis, angle in enumerate(map(float, origin.get("rpy", "0 0 0").split())):
            i, j = (axis + 1) % 3, (axis + 2) % 3
            c, s = np.cos(angle), np.sin(angle)
            transform[[i, j], :3] = np.array([[c, -s], [s, c]]) @ transform[[i, j], :3]
    return transform


def _frames(root):
    frames = {node.get("name"): np.eye(4) for node in root.findall("link")}
    edges = {j.find("child").get("link"): j for j in root.findall("joint")}
    for name in frames:
        current = name
        while current in edges:
            joint = edges[current]
            frames[name] = _pose(joint) @ frames[name]
            current = joint.find("parent").get("link")
    return frames


def _mass_properties(root):
    """Accumulate inertia about the root, then shift once to the COM (kg m²)."""
    frames = _frames(root)
    total, moment, tensor = 0.0, np.zeros(3), np.zeros((3, 3))
    for link in root.findall("link"):
        node = link.find("inertial")
        if node is None:
            continue
        mass = float(node.find("mass").get("value"))
        pose = frames[link.get("name")] @ _pose(node)
        rot, xyz = pose[:3, :3], pose[:3, 3]
        xx, xy, xz, yy, yz, zz = (float(node.find("inertia").get("i" + k))
                                  for k in ("xx", "xy", "xz", "yy", "yz", "zz"))
        tensor += rot @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ rot.T
        cross = np.cross(np.eye(3), xyz)
        tensor += mass * cross.T @ cross
        total += mass
        moment += mass * xyz
    com = moment / total
    cross = np.cross(np.eye(3), com)
    return total, com, tensor - total * cross.T @ cross


def _check_mass(source, output, report):
    before = _mass_properties(ET.parse(source))
    after = _mass_properties(ET.parse(output))
    for expected, actual in zip(before, after, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-15)
    assert report.total_mass == pytest.approx(after[0], rel=1e-9)
    np.testing.assert_allclose(report.com, after[1], rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("source", [GO1, MINI])
def test_mass_and_merged_trunk_pose(tmp_path, source):
    output = tmp_path / "merged.urdf"
    report = merge_fixed_joints(source, output, KEEP, min_link_mass=0)
    _check_mass(source, output, report)
    before, after = ET.parse(source), ET.parse(output)
    old = before.find("link[@name='trunk']/collision")
    new = after.find("link[@name='base']/collision")
    np.testing.assert_allclose(_frames(before)["trunk"] @ _pose(old), _pose(new), atol=1e-14)


def test_go1_topology(tmp_path):
    output = tmp_path / "robot.urdf"
    report = merge_fixed_joints(GO1, output, KEEP)
    root = ET.parse(output)
    links = {node.get("name") for node in root.findall("link")}
    joints = {(j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"))
              for j in root.findall("joint")}
    assert len(root.findall("link")) == len(report.links) == 17
    assert len(root.findall("joint")) == len(report.joints) == 16
    assert links == set(report.links) == {"base"} | {
        f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf", "foot")
    }
    assert joints == set(report.joints)
    assert len(report.merged_pairs) == 6
    assert not root.findall("joint[@dont_collapse]")
    for leg in LEGS:
        parent = "base"
        for part in ("hip", "thigh", "calf"):
            child = f"{leg}_{part}"
            assert (child + "_joint", "revolute", parent, child) in joints
            parent = child
        foot = leg + "_foot"
        assert (foot + "_fixed", "fixed", parent, foot) in joints
        joint = root.find(f"joint[@name='{foot}_fixed']")
        collision = root.find(f"link[@name='{foot}']/collision")
        assert float(collision.find("geometry/sphere").get("radius")) == 0.02
        np.testing.assert_allclose(_pose(joint)[:3, 3], [0, 0, -0.213])
        np.testing.assert_allclose(_pose(collision), np.eye(4))


def test_mini_feet_and_commented_meshes(tmp_path):
    output = tmp_path / "mini.urdf"
    report = merge_fixed_joints(MINI, output, KEEP)
    root = ET.parse(output)
    assert report.total_mass == pytest.approx(_mass_properties(ET.parse(MINI))[0] + 0.004)
    for leg in LEGS:
        assert root.find(f"joint[@name='{leg}_foot_fixed']").get("type") == "fixed"
        node = root.find(f"link[@name='{leg}_foot']/inertial")
        assert float(node.find("mass").get("value")) == 1e-3
        assert float(node.find("inertia").get("ixx")) == 2.5e-5
    assert report.missing_meshes == [MINI.parent.parent / "meshes/trunk.dae"]
    assert all(not path.exists() for path in report.missing_meshes)


def test_go2_topology_and_mass(tmp_path):
    output = tmp_path / "go2.urdf"
    report = merge_fixed_joints(GO2, output, GO2_KEEP)
    before, after = ET.parse(GO2), ET.parse(output)
    assert len(after.findall("link")) == 19
    assert {link.get("name") for link in after.findall("link")} == {"base", "Head_upper", "Head_lower"} | {
        f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf", "foot")
    }
    keep = {joint.get("name") for joint in before.findall("joint[@dont_collapse='true']")}
    assert {joint.get("name") for joint in after.findall("joint[@type='fixed']")} == keep
    assert not report.missing_meshes
    _check_mass(GO2, output, report)
    assert report.total_mass == pytest.approx(15.019, rel=1e-6)
    # Compare the original boxes and spheres separately from the new capsule end caps.
    for link in before.findall("link"):
        for collision in link.findall("collision"):
            shape = collision.find("geometry")[0]
            if shape.tag in ("box", "sphere"):
                new, = after.findall(f"link[@name='{link.get('name')}']/collision")
                assert new.find(f"geometry/{shape.tag}").attrib == shape.attrib
                np.testing.assert_allclose(_pose(new), _pose(collision))


def _groups(root):
    """Group direct comment children by link, original type and source prim name."""
    groups = defaultdict(dict)
    names = set()
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            for node in collision:
                if node.tag != ET.Comment or "isaac:source_geometry" not in node.text:
                    continue
                data = json.loads(node.text.split("isaac:source_geometry", 1)[1])
                assert node.text == f" isaac:source_geometry {json.dumps(data, sort_keys=True)} "
                source, role = data["source_prim_name"], data["role"]
                assert collision.get("name") == source + "_" + role
                assert collision.get("name") not in names
                names.add(collision.get("name"))
                groups[link.get("name"), data["type"], source][role] = (collision, data)
            if collision.find("geometry/cylinder") is not None:
                assert collision.get("name") in names
    return groups


@pytest.mark.parametrize("source,keep,count", [(GO1, KEEP, 4), (MINI, KEEP, 16), (GO2, GO2_KEEP, 17)])
def test_capsule_groups(tmp_path, source, keep, count):
    output = tmp_path / "capsules.urdf"
    report = merge_fixed_joints(source, output, keep)
    root = ET.parse(output, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    original = ET.parse(source)
    groups = _groups(root)
    assert len(groups) == report.capsules_created == count
    assert len(root.findall("link/collision/geometry/cylinder")) == count
    if source == GO2:
        counts = Counter(link for link, _, _ in groups)
        assert counts["Head_upper"] == 1
        for leg in LEGS:
            assert counts[f"{leg}_hip"] == 1
            assert counts[f"{leg}_calf"] == 3
    incoming = {j.find("child").get("link"): j for j in original.findall("joint")}
    cylinders = [(link.get("name"), col) for link in original.findall("link")
                 for col in link.findall("collision") if col.find("geometry/cylinder") is not None]
    for ((link, kind, name), parts), (expected_link, col) in zip(groups.items(), cylinders, strict=True):
        # Express cylinders on collapsed links in the surviving body's frame.
        pose = _pose(col)
        while expected_link not in report.links:
            joint = incoming[expected_link]
            assert joint.get("type") == "fixed"
            pose = _pose(joint) @ pose
            expected_link = joint.find("parent").get("link")
        assert (link, kind) == (expected_link, "Capsule")
        assert set(parts) == {"body", "top_cap", "bottom_cap"}
        cylinder = col.find("geometry/cylinder")
        radius, height = float(cylinder.get("radius")), float(cylinder.get("length"))
        for role, sign in (("body", 0), ("top_cap", 1), ("bottom_cap", -1)):
            part, data = parts[role]
            assert data == dict(source_prim_name=name, type=kind, role=role, radius=radius, height=height, axis="Z")
            shape = part.find("geometry/sphere" if sign else "geometry/cylinder")
            assert float(shape.get("radius")) == radius
            if not sign:
                assert float(shape.get("length")) == height
            shift = np.eye(4)
            shift[2, 3] = sign * height / 2
            np.testing.assert_allclose(_pose(part), pose @ shift, atol=1e-14)
    path = "link/visual/geometry/cylinder"
    assert [v.attrib for v in root.findall(path)] == [v.attrib for v in original.findall(path)]


@pytest.mark.parametrize("source", [GO1, MINI])
def test_relocation_and_idempotence(tmp_path, source):
    output = tmp_path / "nested/converted.urdf"
    report = merge_fixed_joints(source, output, KEEP)
    first = output.read_bytes()
    header, body = first.split(b"\n", 1)
    assert all(s in header.decode() for s in (source.name, KEEP[0], "urdf_tools v"))
    merge_fixed_joints(source, output, KEEP)
    assert output.read_bytes() == first
    again = output.with_name("again.urdf")
    assert merge_fixed_joints(output, again, KEEP).capsules_created == 0
    assert again.read_bytes().split(b"\n", 1)[1] == body
    if source == GO1:
        assert not report.missing_meshes
        def meshes(path):
            return [(path.parent / m.get("filename")).resolve() for m in ET.parse(path).iter("mesh")]

        assert meshes(output) == meshes(source)


@pytest.mark.parametrize("reverse", [False, True])
def test_rotated_chain(tmp_path, reverse):
    source, output = tmp_path / "chain.urdf", tmp_path / "collapsed.urdf"
    edges = [
        '<joint name="one" type="fixed"><parent link="a"/><child link="b"/>'
        '<origin xyz="1 2 3" rpy=".2 .3 -.6"/></joint>',
        '<joint name="two" type="fixed"><parent link="b"/><child link="c"/>'
        '<origin xyz="0 1 0" rpy=".7 -.5 .4"/></joint>',
    ]
    if reverse:
        edges.reverse()
    source.write_text(f"""<robot name="chain">
      <link name="a"><inertial><mass value="2"/><origin xyz=".2 0 0"/>
        <inertia ixx="1" iyy="2" izz="2" ixy="0" ixz="0" iyz="0"/></inertial></link>
      <link name="b"/><link name="c">
        <inertial><mass value="3"/><origin xyz=".1 .3 -.6" rpy="1 2 3"/>
          <inertia ixx="2" iyy="2" izz="3" ixy=".2" ixz=".3" iyz=".1"/></inertial>
        <visual><origin xyz="1 0 1" rpy=".1 .2 .3"/><geometry><mesh filename="missing.obj"/></geometry></visual>
        <collision><origin xyz=".1 0 0" rpy="-.4 .6 .2"/>
          <geometry><cylinder radius=".1" length=".5"/></geometry></collision>
      </link><link name="d"><visual><geometry><mesh filename="package://robot/a.obj"/></geometry></visual>
        <visual><geometry><mesh filename="{tmp_path}/abs.obj"/></geometry></visual></link>
      {''.join(edges)}
      <joint name="end" type="continuous"><parent link="c"/><child link="d"/>
        <origin xyz="1 0 2" rpy=".2 .1 -.5"/></joint></robot>""")
    report = merge_fixed_joints(source, output, [], min_link_mass=0, capsules=False)
    _check_mass(source, output, report)
    before, after = ET.parse(source), ET.parse(output)
    a, b = _frames(before), _frames(after)
    assert report.links == ["a", "d"]
    assert report.joints == [("end", "continuous", "a", "d")]
    np.testing.assert_allclose(a["d"], b["d"], atol=1e-14)
    for tag in ("visual", "collision"):
        old = before.find(f"link[@name='c']/{tag}")
        new = after.find(f"link[@name='a']/{tag}")
        np.testing.assert_allclose(a["c"] @ _pose(old), _pose(new), atol=1e-14)
    assert after.find("link/collision/geometry/cylinder") is not None
    assert set(report.missing_meshes) == {tmp_path / "missing.obj", tmp_path / "abs.obj"}
    assert [m.get("filename") for m in after.iter("mesh")] == [
        "missing.obj", "package://robot/a.obj", str(tmp_path / "abs.obj")
    ]
    merge_fixed_joints(source, output, [], min_link_mass=0.002, capsule_segment="overall_length")
    after = ET.parse(output)
    node = after.find("link[@name='d']/inertial")
    assert float(node.find("mass").get("value")) == 0.002
    assert [float(node.find("inertia").get(k)) for k in ("ixx", "iyy", "izz")] == [1e-7] * 3
    assert float(after.find("link/collision/geometry/cylinder").get("length")) == pytest.approx(0.3)
