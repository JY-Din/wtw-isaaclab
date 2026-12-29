"""Simulator-independent WTW asset metadata."""

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .urdf_tools import Inertial, _inertial

DATA = Path(__file__).resolve().parent / "data"
# WTW-QUIRK: WTW policies use IsaacGym's sorted DFS order (ISSUE-012, go1_gym_deploy/envs/lcm_agent.py:64).
_LEGS = ("FL", "FR", "RL", "RR")


@dataclass(frozen=True)
class RobotSpec:
    """Merged robot description with policy-ordered joints and feet."""

    name: str
    urdf: Path
    joint_names: tuple[str, ...] = tuple(
        f"{leg}_{part}_joint" for leg in _LEGS for part in ("hip", "thigh", "calf")
    )
    foot_names: tuple[str, ...] = tuple(f"{leg}_foot" for leg in _LEGS)
    base_name: str = "base"
    actuator_net: Path | None = None
    filtered_collision_pairs: tuple[tuple[str, str], ...] = ()


GO1 = RobotSpec("go1", DATA / "go1/urdf/go1_wtw.urdf", actuator_net=DATA / "actuator_nets/unitree_go1.pt")
# GO2-REF: scripts/train.py:32 and go2_gym/envs/base/legged_robot.py:1239 train Go2 with Go1's network.
GO2 = RobotSpec("go2", DATA / "go2/urdf/go2_wtw.urdf", actuator_net=DATA / "actuator_nets/unitree_go1.pt")
MINI_CHEETAH = RobotSpec(
    "mini_cheetah", DATA / "mini_cheetah/urdf/mini_cheetah_simple_wtw.urdf",
    # DEVIATION: capsule sizing makes opposing hips overlap at every pose (ISSUE-010).
    filtered_collision_pairs=(("FL_hip", "FR_hip"), ("RL_hip", "RR_hip")),
)


def get_spec(name: str) -> RobotSpec:
    """Look up a robot by its CLI name."""
    return {spec.name: spec for spec in (GO1, MINI_CHEETAH, GO2)}[name]


def urdf_joint_limits(spec: RobotSpec) -> dict[str, np.ndarray]:
    """Return policy-ordered lower/upper (rad), effort (N m) and velocity (rad/s) limits."""
    joints = {j.attrib["name"]: j.find("limit") for j in ET.parse(spec.urdf).findall("joint")}
    return {
        key: np.array([float(joints[name].attrib[key]) for name in spec.joint_names])
        for key in ("lower", "upper", "effort", "velocity")
    }


def urdf_body_inertials(spec: RobotSpec) -> dict[str, Inertial]:
    """Return mass (kg), COM (m) and inertia about COM in link axes (kg m²)."""
    return {link.attrib["name"]: _inertial(link) for link in ET.parse(spec.urdf).findall("link")}


def match_bodies(body_names: Sequence[str], substrings: Sequence[str]) -> list[str]:
    """Select contact bodies in WTW order."""
    # WTW-QUIRK: extend once per substring, retaining duplicates for overlapping matches.
    return [body for name in substrings for body in body_names if name in body]
