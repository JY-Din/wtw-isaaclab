"""Check the real Isaac Sim importer reconstruction of Go1 collision shapes."""

from pathlib import Path

import pytest
from isaaclab.test.utils import launch_test_simulation

launch_test_simulation()

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from pxr import Usd, UsdGeom, UsdPhysics

from wtw_isaaclab.assets.urdf_tools import merge_fixed_joints

GO1 = Path(__file__).resolve().parents[2] / "third_party/walk-these-ways/resources/robots/go1/urdf/go1.urdf"


@pytest.mark.sim
def test_go1_capsules(tmp_path):
    urdf = tmp_path / "go1.urdf"
    merge_fixed_joints(GO1, urdf, ["*_foot_fixed"])
    drive = UrdfConverterCfg.JointDriveCfg
    cfg = UrdfConverterCfg(
        asset_path=str(urdf),
        usd_dir=str(tmp_path / "usd"),
        force_usd_conversion=True,
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=True,
        link_density=0.001,
        joint_drive=drive(target_type="none", gains=drive.PDGainsCfg(stiffness=0.0, damping=0.0)),
    )
    converter = UrdfConverter(cfg)
    stage = Usd.Stage.Open(converter.usd_path)
    assert stage
    legs = ("FR", "FL", "RR", "RL")
    expected = {"base"} | {f"{leg}_{part}" for leg in legs for part in ("hip", "thigh", "calf", "foot")}
    prims = list(stage.Traverse(Usd.TraverseInstanceProxies()))
    bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert sorted(p.GetName() for p in bodies) == sorted(expected)
    colliders = {name: [] for name in expected}
    for prim in prims:
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        assert not prim.IsA(UsdGeom.Cylinder), prim.GetPath()
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        assert owner, prim.GetPath()
        colliders[owner.GetName()].append(prim)

    for leg in legs:
        hip = colliders[f"{leg}_hip"]
        assert len(hip) == 1 and hip[0].IsA(UsdGeom.Capsule), hip
        capsule = UsdGeom.Capsule(hip[0])
        assert capsule.GetRadiusAttr().Get() == pytest.approx(0.046)
        assert capsule.GetHeightAttr().Get() == pytest.approx(0.04)
        assert capsule.GetAxisAttr().Get() == "Z"
        foot = colliders[f"{leg}_foot"]
        assert len(foot) == 1 and foot[0].IsA(UsdGeom.Sphere), foot
        assert UsdGeom.Sphere(foot[0]).GetRadiusAttr().Get() == pytest.approx(0.02)
