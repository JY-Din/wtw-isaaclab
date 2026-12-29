"""Build and inspect WTW articulations with a running Isaac Sim Kit app."""

import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import isaaclab.sim as sim
import numpy as np
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from pxr import PhysxSchema, Usd

from wtw_isaaclab.config.wtw_cfg import PhysxCfg

from .specs import RobotSpec, urdf_body_inertials, urdf_joint_limits
from .usd_cache import cached_usd
from .usd_tools import collider_summary, filter_collision_pairs, filtered_pairs, rebuild_capsules

_TOOL_VERSION = "2"
_DEFAULT_CACHE = Path(__file__).resolve().parents[2] / ".cache/usd"


def build_robot_usd(spec: RobotSpec, *, cache_dir: Path | None = None, force: bool = False) -> Path:
    """Convert and repair a robot in a content-keyed cache. Requires Kit to be running."""
    drive = UrdfConverterCfg.JointDriveCfg
    # WTW-QUIRK: self_collisions=0 enables collisions. Feet survived the prior merge.
    settings = dict(
        fix_base=False, merge_fixed_joints=False, self_collision=True, link_density=0.001,
        collision_from_visuals=False, merge_mesh=False, run_asset_transformer=False,
        joint_drive=drive(target_type="none", gains=drive.PDGainsCfg(stiffness=0.0, damping=0.0)),
    )
    key = hashlib.sha256(spec.urdf.read_bytes())
    key.update(_TOOL_VERSION.encode())
    key.update(json.dumps(settings, default=vars, sort_keys=True).encode())
    key.update(json.dumps(spec.filtered_collision_pairs).encode())
    root = cache_dir or Path(os.getenv("WTW_ISAACLAB_CACHE") or _DEFAULT_CACHE)
    folder = root.resolve() / key.hexdigest()

    def convert(staging: Path) -> Path:
        cfg = UrdfConverterCfg(
            asset_path=str(spec.urdf), usd_dir=str(staging), force_usd_conversion=True, **settings
        )
        path = Path(UrdfConverter(cfg).usd_path)
        rebuild_capsules(path)
        filter_collision_pairs(path, spec.filtered_collision_pairs)
        return path

    return cached_usd(folder, convert, force=force)


def robot_articulation_cfg(
    spec: RobotSpec,
    *,
    usd_path: Path,
    init_pos: tuple[float, float, float],
    default_joint_angles: dict[str, float],
    prim_path: str = "/World/envs/env_.*/Robot",
) -> ArticulationCfg:
    """Configure a floating robot with initial position (m) and joint angles (rad)."""
    limits = urdf_joint_limits(spec)
    effort = dict(zip(spec.joint_names, limits["effort"].tolist()))
    velocity = dict(zip(spec.joint_names, limits["velocity"].tolist()))
    # WTW-QUIRK: the environment supplies final torques. Only clip to URDF effort here.
    actuator = IdealPDActuatorCfg(
        joint_names_expr=list(spec.joint_names), stiffness=0.0, damping=0.0,
        armature=0.0, friction=0.0, dynamic_friction=0.0, viscous_friction=0.0,
        actuator_effort_limit=effort, joint_effort_limit=effort,
        # WTW-QUIRK: assume IsaacGym passed URDF velocity limits to PhysX (RISK-07).
        joint_velocity_limit=velocity,
    )
    # WTW-QUIRK: retain WTW's undamped bodies, contact offsets and 4/0 solver iterations.
    physics = PhysxCfg()
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim.UsdFileCfg(
            usd_path=str(usd_path), activate_contact_sensors=True,
            rigid_props=sim.RigidBodyPropertiesCfg(
                disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
                max_linear_velocity=1000.0, max_depenetration_velocity=physics.max_depenetration_velocity,
                # IsaacGym specifies 1000 rad/s. IsaacLab authors deg/s at spawn.
                max_angular_velocity=math.degrees(1000.0),
            ),
            articulation_props=sim.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True, solver_position_iteration_count=physics.num_position_iterations,
                solver_velocity_iteration_count=physics.num_velocity_iterations,
            ),
            collision_props=sim.CollisionPropertiesCfg(
                contact_offset=physics.contact_offset, rest_offset=physics.rest_offset,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=init_pos, rot=(0.0, 0.0, 0.0, 1.0), joint_pos=default_joint_angles, joint_vel={".*": 0.0},
        ),
        actuators={"legs": actuator},
    )


def inspect_robot(robot: Articulation, spec: RobotSpec, usd_path: Path) -> dict:
    """Read the first instance in SI units, keeping joint arrays in policy order."""
    joint_ids, _ = robot.find_joints(spec.joint_names, preserve_order=True)
    foot_ids, _ = robot.find_bodies(spec.foot_names, preserve_order=True)
    view = robot.root_view
    bodies = robot.backend_body_names
    masses = view.get_masses().numpy()[0]
    coms = view.get_coms().numpy()[0, :, :3]
    # PhysX returns column-major tensors about the COM, already in link axes.
    tensors = view.get_inertias().numpy()[0].reshape(-1, 3, 3).transpose(0, 2, 1)
    inertials = {
        name: dict(mass=float(mass), com=com.tolist(), inertia=tensor.tolist())
        for name, mass, com, tensor in zip(bodies, masses, coms, tensors, strict=True)
    }
    # The tensor view has no solver iteration or self-collision getters.
    root = sim.get_current_stage().GetPrimAtPath(view.prim_paths[0])
    api = PhysxSchema.PhysxArticulationAPI(root)
    stage = Usd.Stage.Open(str(usd_path))
    positions = view.get_dof_limits().numpy()[0, joint_ids]
    return dict(
        name=spec.name, body_names=bodies, joint_names=robot.backend_joint_names,
        joint_ids=joint_ids, foot_ids=foot_ids, inertials=inertials,
        total_mass=float(masses.sum(dtype=np.float64)),
        limits=dict(
            lower=positions[:, 0].tolist(), upper=positions[:, 1].tolist(),
            effort=view.get_dof_max_forces().numpy()[0, joint_ids].tolist(),
            velocity=view.get_dof_max_velocities().numpy()[0, joint_ids].tolist(),
        ),
        armature=view.get_dof_armatures().numpy()[0, joint_ids].tolist(),
        friction=view.get_dof_friction_properties().numpy()[0, joint_ids].tolist(),
        stiffness=view.get_dof_stiffnesses().numpy()[0, joint_ids].tolist(),
        damping=view.get_dof_dampings().numpy()[0, joint_ids].tolist(),
        self_collision=api.GetEnabledSelfCollisionsAttr().Get(),
        solver_position_iterations=api.GetSolverPositionIterationCountAttr().Get(),
        solver_velocity_iterations=api.GetSolverVelocityIterationCountAttr().Get(),
        colliders=collider_summary(stage),
        filtered_pairs=filtered_pairs(stage),
    )


def _check_colliders(spec: RobotSpec, colliders: dict[str, list[dict]]) -> list[str]:
    """Match each URDF primitive to one USD collider, independent of traversal order."""
    problems = []
    for link in ET.parse(spec.urdf).findall("link"):
        name = link.attrib["name"]
        remaining = colliders.get(name, []).copy()
        for collision in link.findall("collision"):
            if collision.get("name", "").endswith(("_top_cap", "_bottom_cap")):
                continue
            shape = collision.find("geometry")[0]
            if shape.tag == "box":
                kind = "Cube"
                dims = {"size": np.fromstring(shape.attrib["size"], sep=" ")}
            elif shape.tag == "sphere":
                kind = "Sphere"
                dims = {"radius": float(shape.attrib["radius"])}
            elif shape.tag == "cylinder":
                # WTW-QUIRK: the cylinder length is the capsule's straight segment.
                kind = "Capsule"
                dims = {"radius": float(shape.attrib["radius"]), "height": float(shape.attrib["length"])}
            else:
                problems.append(f"{name} unsupported URDF collider {shape.tag}")
                continue
            for actual in remaining:
                if actual["type"] != kind or (kind == "Capsule" and actual.get("axis") != "Z"):
                    continue
                if all(np.allclose(actual[key], value) for key, value in dims.items()):
                    remaining.remove(actual)
                    break
            else:
                problems.append(f"{name} missing {kind} with dimensions {dims}")
        if remaining:
            problems.append(f"{name} unexpected colliders {remaining}")
    return problems


def check_robot(report: dict, spec: RobotSpec) -> list[str]:
    """Compare live properties against the merged URDF and WTW settings."""
    problems = _check_colliders(spec, report["colliders"])
    actual_pairs = {tuple(sorted(pair)) for pair in report["filtered_pairs"]}
    expected_pairs = {tuple(sorted(pair)) for pair in spec.filtered_collision_pairs}
    if actual_pairs != expected_pairs:
        problems.append(f"filtered_pairs got {actual_pairs}, expected {expected_pairs}")
    expected = urdf_body_inertials(spec)
    bodies = report["body_names"]
    joints = report["joint_names"]
    if sorted(bodies) != sorted(expected):
        problems.append(f"Unexpected bodies {bodies}")
    elif tuple(bodies[i] for i in report["foot_ids"]) != spec.foot_names:
        problems.append("Incorrect canonical foot order")
    if sorted(joints) != sorted(spec.joint_names):
        problems.append(f"Unexpected joints {joints}")
    elif tuple(joints[i] for i in report["joint_ids"]) != spec.joint_names:
        problems.append("Incorrect canonical joint order")

    def compare(label, actual, target, atol=2e-8):
        if not np.allclose(actual, target, rtol=1e-5, atol=atol):
            problems.append(f"{label} got {actual}, expected {target}")

    compare("total mass", report["total_mass"], sum(x.mass for x in expected.values()))
    for name, part in expected.items():
        if name not in report["inertials"]:
            problems.append(f"Missing inertial for {name}")
            continue
        for field, value in part._asdict().items():
            compare(f"{name} {field}", report["inertials"][name][field], value)
    for field, limits in urdf_joint_limits(spec).items():
        compare(field, report["limits"][field], limits)
    for field in ("armature", "friction", "stiffness", "damping"):
        compare(field, report[field], 0.0, atol=0.0)
    for field, value in (("self_collision", True), ("solver_position_iterations", 4), ("solver_velocity_iterations", 0)):
        if report[field] != value:
            problems.append(f"{field} got {report[field]}, expected {value}")
    return problems
