"""Verify imported WTW articulations and torque delivery on PhysX."""

import shutil

import isaaclab.sim as sim
import numpy as np
import pytest
import torch
from isaaclab.assets import Articulation
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

from wtw_isaaclab.assets.robots import build_robot_usd, check_robot, inspect_robot, robot_articulation_cfg
from wtw_isaaclab.assets.specs import GO1, GO2, MINI_CHEETAH, urdf_body_inertials, urdf_joint_limits
from wtw_isaaclab.assets.usd_tools import filter_collision_pairs
from wtw_isaaclab.config.wtw_cfg import go1_cfg


@pytest.mark.sim
@pytest.mark.parametrize("spec", [GO1, MINI_CHEETAH, GO2], ids=lambda spec: spec.name)
def test_robot_assets(spec):
    path = build_robot_usd(spec)
    with sim.build_simulation_context(device="cuda:0", gravity_enabled=False, dt=0.005) as context:
        for i in range(2):
            env = UsdGeom.Xform.Define(sim.get_current_stage(), f"/World/envs/env_{i}")
            env.AddTranslateOp().Set((2.0 * i, 0.0, 0.0))
        cfg = robot_articulation_cfg(
            spec, usd_path=path, init_pos=(0.0, 0.0, 0.34),
            default_joint_angles=go1_cfg().init_state.default_joint_angles,
        )
        robot = Articulation(cfg)
        context.reset()
        assert robot.num_instances == 2
        stage = sim.get_current_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        bodies = {p.GetName(): p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        for link in (spec.base_name, "FL_calf"):
            prim = bodies[link]
            cap = PhysxSchema.PhysxRigidBodyAPI(prim).GetMaxAngularVelocityAttr()
            assert cap.HasAuthoredValueOpinion()
            assert cap.Get() == pytest.approx(57295.8, abs=0.05)  # deg/s
        report = inspect_robot(robot, spec, path)
        assert report["filtered_pairs"] == sorted(spec.filtered_collision_pairs)
        assert check_robot(report, spec) == []
        legs = ("FL", "FR", "RL", "RR")
        parts = ("hip", "thigh", "calf")
        # GO2-REF: resources/robots/go2/urdf/go2.urdf:72,110 retain both fixed head joints.
        heads = ["Head_upper", "Head_lower"] if spec == GO2 else []
        assert sorted(robot.body_names) == sorted(["base", *heads] + [
            f"{leg}_{part}" for leg in legs for part in (*parts, "foot")
        ])
        ids, names = robot.find_joints(spec.joint_names, preserve_order=True)
        assert names == [f"{leg}_{part}_joint" for leg in legs for part in parts]
        _, feet = robot.find_bodies(spec.foot_names, preserve_order=True)
        assert feet == [f"{leg}_foot" for leg in legs]
        mass = sum(part.mass for part in urdf_body_inertials(spec).values())
        assert report["total_mass"] == pytest.approx(mass, rel=1e-4)
        limits = urdf_joint_limits(spec)
        for key, values in limits.items():
            np.testing.assert_allclose(report["limits"][key], values, rtol=1e-6)

        effort = torch.as_tensor(limits["effort"], device=robot.device, dtype=torch.float32)
        ramp = torch.linspace(-0.9, 0.9, 12, device=robot.device)
        signed = torch.stack((ramp, -ramp))
        for command, expected in (
            (signed * effort, signed * effort),
            (signed.sign() * effort * 1.5, signed.sign() * effort),
        ):
            robot.actuators.target_command.set_effort_index(value=command, joint_ids=ids)
            robot.write_data_to_sim()
            context.step()
            robot.update(context.get_physics_dt())
            torch.testing.assert_close(robot.actuators.applied_effort.torch[:, ids], expected)
            forces = robot.root_view.get_dof_actuation_forces().numpy()
            np.testing.assert_allclose(forces[:, ids], expected.cpu().numpy(), atol=1e-6)


@pytest.mark.sim
def test_filter_collision_pairs(tmp_path):
    source = build_robot_usd(MINI_CHEETAH)
    path = shutil.copyfile(source, tmp_path / source.name)
    original = path.read_bytes()
    for _ in range(2):
        assert filter_collision_pairs(path, MINI_CHEETAH.filtered_collision_pairs) == 2
        assert path.read_bytes() == original
    with pytest.raises(ValueError, match="unknown_body"):
        filter_collision_pairs(path, [("FL_hip", "unknown_body")])
