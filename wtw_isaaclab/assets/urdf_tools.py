"""Prepare WTW URDFs for Isaac Sim 6.2 without loading the simulator."""

import json
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import NamedTuple

import numpy as np

_VERSION = "1.0"
_AXES = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
_UPPER = np.triu_indices(3)
type Origin = tuple[np.ndarray, np.ndarray]  # translation (m), rotation matrix


class Joint(NamedTuple):
    name: str
    type: str
    parent: str
    child: str


@dataclass
class MergeReport:
    """Output topology, parent-child merges, zero-pose mass (kg) and root-frame COM (m)."""

    links: list[str]
    joints: list[Joint]
    merged_pairs: list[tuple[str, str]]
    total_mass: float
    com: tuple[float, float, float]
    capsules_created: int
    missing_meshes: list[Path]


class Inertial(NamedTuple):
    """Mass (kg), COM (m) and inertia about the COM (kg m²) in common axes."""

    mass: float
    com: np.ndarray
    inertia: np.ndarray


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """Return the URDF fixed-axis rotation matrix for roll, pitch and yaw in radians."""
    sr, sp, sy = np.sin(rpy)
    cr, cp, cy = np.cos(rpy)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def compose(origin_a: Origin, origin_b: Origin) -> Origin:
    """Express B in A's parent frame.

    Args:
        origin_a: Translation (m) and rotation matrix of A in its parent.
        origin_b: Translation (m) and rotation matrix of B relative to A.

    Returns:
        Translation (m) and rotation matrix of B in A's parent.
    """
    a, ra = origin_a
    b, rb = origin_b
    return a + ra @ b, ra @ rb


def combine_inertials(parts: list[Inertial]) -> Inertial:
    """Combine parts expressed in the same frame by the parallel-axis theorem.

    Args:
        parts: Masses (kg), centers (m) and central inertia tensors (kg m²).

    Returns:
        Total mass (kg), COM (m) and inertia about the combined COM (kg m²).
    """
    mass = sum(p.mass for p in parts)
    com = sum(p.mass * p.com for p in parts) / mass if mass else np.zeros(3)
    tensor = np.zeros((3, 3))
    for part in parts:
        d = part.com - com
        tensor += part.inertia + part.mass * ((d @ d) * np.eye(3) - np.outer(d, d))
    return Inertial(mass, com, tensor)


def _origin(element: ET.Element) -> Origin:
    node = element.find("origin")
    attrs = {} if node is None else node.attrib
    xyz = np.array(attrs.get("xyz", "0 0 0").split(), dtype=float)
    rpy = np.array(attrs.get("rpy", "0 0 0").split(), dtype=float)
    return xyz, rpy_to_matrix(rpy)


def _set_origin(element: ET.Element, pose: Origin) -> None:
    xyz, rot = pose
    cp = math.hypot(rot[0, 0], rot[1, 0])
    pitch = math.atan2(-rot[2, 0], cp)
    if cp > 1e-14:
        roll = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(rot[1, 0], rot[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-rot[0, 1], rot[1, 1])
    node = element.find("origin")
    if node is None:
        node = ET.Element("origin")
        element.insert(0, node)
    node.set("xyz", " ".join(map(str, xyz)))
    node.set("rpy", f"{roll} {pitch} {yaw}" if roll or pitch or yaw else "0 0 0")


def _inertial(link: ET.Element, pose: Origin | None = None) -> Inertial:
    node = link.find("inertial")
    if node is None:
        return Inertial(0.0, np.zeros(3), np.zeros((3, 3)))
    com, rot = _origin(node)
    if pose is not None:
        com, rot = compose(pose, (com, rot))
    tensor = np.zeros((3, 3))
    inertia = node.find("inertia")
    if inertia is not None:
        tensor[_UPPER] = [float(inertia.get(k, "0")) for k in _AXES]
        tensor = tensor + np.triu(tensor, 1).T
    return Inertial(float(node.find("mass").attrib["value"]), com, rot @ tensor @ rot.T)


def _write_inertial(link: ET.Element, part: Inertial) -> None:
    old = link.find("inertial")
    if old is not None:
        link.remove(old)
    node = ET.SubElement(link, "inertial")
    _set_origin(node, (part.com, np.eye(3)))
    ET.SubElement(node, "mass", value=str(part.mass))
    ET.SubElement(node, "inertia", dict(zip(_AXES, map(str, part.inertia[_UPPER]))))


def _joint(node: ET.Element) -> Joint:
    return Joint(
        node.attrib["name"],
        node.attrib["type"],
        node.find("parent").attrib["link"],
        node.find("child").attrib["link"],
    )


def _collapse(root: ET.Element, links: dict[str, ET.Element], keep: list[str]) -> list[tuple[str, str]]:
    merged = []
    # Read each edge after earlier contractions, including any new parent and pose.
    for node in root.findall("joint"):
        joint = _joint(node)
        node.attrib.pop("dont_collapse", None)
        if joint.type != "fixed" or any(fnmatch(joint.name, pattern) for pattern in keep):
            continue
        parent = links[joint.parent]
        child = links.pop(joint.child)
        pose = _origin(node)
        _write_inertial(parent, combine_inertials([_inertial(parent), _inertial(child, pose)]))
        for part in child:
            if part.tag in ("visual", "collision"):
                _set_origin(part, compose(pose, _origin(part)))
                parent.append(part)
        for outgoing in root.findall("joint"):
            if outgoing.find("parent").get("link") == joint.child:
                outgoing.find("parent").set("link", joint.parent)
                _set_origin(outgoing, compose(pose, _origin(outgoing)))
        root.remove(node)
        root.remove(child)
        merged.append((joint.parent, joint.child))
    return merged


def _robot_inertial(links: dict[str, ET.Element], root: ET.Element) -> Inertial:
    incoming = {_joint(node).child: node for node in root.findall("joint")}
    poses = {}

    def pose(name: str) -> Origin:
        if name not in poses:
            edge = incoming.get(name)
            if edge is None:
                poses[name] = (np.zeros(3), np.eye(3))
            else:
                poses[name] = compose(pose(_joint(edge).parent), _origin(edge))
        return poses[name]

    return combine_inertials([_inertial(link, pose(name)) for name, link in links.items()])


def _capsules(root: ET.Element, segment: str) -> int:
    count = 0
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            cylinder = collision.find("geometry/cylinder")
            if cylinder is None or any(
                c.tag is ET.Comment and "isaac:source_geometry" in c.text for c in collision
            ):
                continue
            radius = float(cylinder.attrib["radius"])
            length = float(cylinder.attrib["length"])
            # WTW-QUIRK: assume IsaacGym used cylinder length as the segment, excluding caps.
            if segment == "cylinder_length":
                height = length
            elif segment == "overall_length":
                height = max(0.0, length - 2 * radius)
            else:
                raise ValueError(f"Unknown capsule_segment: {segment}")
            # The importer looks up wrappers by name across the entire stage.
            name = re.sub(r"[^a-zA-Z0-9_]", "_", f"capsule_{link.attrib['name']}_{count}")
            meta = dict(type="Capsule", radius=radius, height=height, axis="Z", source_prim_name=name)
            pose = _origin(collision)
            position = list(link).index(collision)
            link.remove(collision)
            for offset, (role, sign) in enumerate((("body", 0), ("top_cap", 1), ("bottom_cap", -1))):
                part = ET.Element("collision", name=f"{name}_{role}")
                xyz, rot = pose
                center = xyz + rot[:, 2] * (sign * height / 2)
                if center.any() or not np.array_equal(rot, np.eye(3)):
                    _set_origin(part, (center, rot))
                geom = ET.SubElement(part, "geometry")
                if sign:
                    ET.SubElement(geom, "sphere", radius=str(radius))
                else:
                    ET.SubElement(geom, "cylinder", radius=str(radius), length=str(height))
                data = json.dumps(dict(meta, role=role), sort_keys=True)
                part.append(ET.Comment(f" isaac:source_geometry {data} "))
                link.insert(position + offset, part)
            count += 1
    return count


def _relocate(root: ET.Element, source: Path, target: Path) -> list[Path]:
    missing = set()

    def rewrite(filename: str, mesh: bool) -> str:
        if filename.startswith("package://"):
            return filename
        path = (source / filename).resolve()
        if mesh and not path.is_file():
            missing.add(path)
        return filename if Path(filename).is_absolute() else os.path.relpath(path, target.resolve())

    # Mini Cheetah's simple URDF keeps its mesh alternatives inside comments.
    mesh_ref = re.compile(r"""(\bmesh\s+filename\s*=\s*["'])([^"']+)(["'])""")
    for node in root.iter():
        if "filename" in node.attrib:
            node.set("filename", rewrite(node.attrib["filename"], node.tag == "mesh"))
        elif node.tag is ET.Comment and node.text:
            node.text = mesh_ref.sub(lambda m: m[1] + rewrite(m[2], True) + m[3], node.text)
    return sorted(missing)


def merge_fixed_joints(
    urdf_in: Path,
    urdf_out: Path,
    keep_joint_patterns: list[str],
    min_link_mass: float = 1e-3,
    capsules: bool = True,
    capsule_segment: str = "cylinder_length",
) -> MergeReport:
    """Collapse fixed children into their parents and write a relocated URDF.

    Args:
        urdf_in: Source URDF path.
        urdf_out: Destination URDF path.
        keep_joint_patterns: Shell-style patterns of fixed joints to retain.
        min_link_mass: Mass floor (kg). Raised links with zero inertia receive
            1e-7 kg m² per axis, equivalent to 1 g at a 1 cm radius of gyration.
        capsules: Encode collision cylinders as Isaac Sim capsule groups.
        capsule_segment: Use cylinder_length for segment length or overall_length
            to subtract two radii from the original length (m), clamped at zero.

    Returns:
        Topology, zero-pose mass properties, conversion count and missing mesh paths.
    """
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.parse(urdf_in, parser).getroot()
    links = {link.attrib["name"]: link for link in root.findall("link")}
    merged = _collapse(root, links, keep_joint_patterns)
    for link in links.values():
        part = _inertial(link)
        if part.mass < min_link_mass:
            tensor = part.inertia if part.inertia.any() else np.eye(3) * 1e-7
            _write_inertial(link, Inertial(min_link_mass, part.com, tensor))
    missing = _relocate(root, urdf_in.parent, urdf_out.parent)
    count = _capsules(root, capsule_segment) if capsules else 0
    robot = _robot_inertial(links, root)
    header = f"urdf_tools v{_VERSION} source={urdf_in.name} keep={keep_joint_patterns!r}"
    ET.indent(root)
    urdf_out.parent.mkdir(parents=True, exist_ok=True)
    # XML comments cannot contain consecutive hyphens, even in a filename.
    comment = ET.Comment(" " + re.sub(r"-(?=-)", "- ", header) + " ")
    with urdf_out.open("wb") as stream:
        stream.write(ET.tostring(comment, encoding="utf-8") + b"\n")
        stream.write(ET.tostring(root, encoding="utf-8") + b"\n")
    return MergeReport(
        links=list(links),
        joints=[_joint(j) for j in root.findall("joint")],
        merged_pairs=merged,
        total_mass=robot.mass,
        com=tuple(map(float, robot.com)),
        capsules_created=count,
        missing_meshes=missing,
    )
