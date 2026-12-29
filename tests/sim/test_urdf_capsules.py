"""Check real collision geometry after conversion and capsule repair."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from wtw_isaaclab.assets.robots import build_robot_usd
from wtw_isaaclab.assets.specs import GO1, GO2, MINI_CHEETAH
from wtw_isaaclab.assets.urdf_tools import _origin
from wtw_isaaclab.assets.usd_tools import collider_summary, rebuild_capsules


@pytest.mark.sim
@pytest.mark.parametrize("spec,count,foot_radius", [
    (GO1, 4, 0.02),
    (MINI_CHEETAH, 16, 0.0175),
    # GO2-REF: resources/robots/go2/urdf/go2.urdf:363,622,881,1140 specify the foot spheres.
    (GO2, 17, 0.022),
])
def test_capsules(tmp_path, spec, count, foot_radius):
    path = build_robot_usd(spec, cache_dir=tmp_path)
    assert rebuild_capsules(path) == 0
    stage = Usd.Stage.Open(str(path))
    shapes = collider_summary(stage)
    colliders = [p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    _check_body_frames(spec, colliders)
    assert not any(p.IsA(UsdGeom.Cylinder) for p in colliders)
    assert sum(p.IsA(UsdGeom.Capsule) for p in colliders) == count
    for foot in spec.foot_names:
        assert shapes[foot] == [dict(type="Sphere", radius=pytest.approx(foot_radius))]
        if spec == GO1:
            assert shapes[foot.replace("foot", "hip")] == [
                dict(type="Capsule", radius=pytest.approx(0.046), height=pytest.approx(0.04), axis="Z")
            ]


def _check_body_frames(spec, colliders):
    links = {link.get("name"): link for link in ET.parse(spec.urdf).findall("link")}
    cylinders = {
        (name, col.get("name")): col
        for name, link in links.items()
        for col in link.findall("collision")
        if col.find("geometry/cylinder") is not None
    }
    transforms = UsdGeom.XformCache()
    for prim in colliders:
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        assert owner, prim.GetPath()
        link = links[owner.GetName()]
        if prim.IsA(UsdGeom.Capsule):
            # Match by name even when several cylinders share a link and radius.
            collision = cylinders.pop((owner.GetName(), f"{prim.GetName()}_body"), None)
        else:
            # Each remaining link has one box or sphere.
            collision, = link.findall("collision")
        assert collision is not None, prim.GetPath()
        xyz, rotation = _origin(collision)
        relative, reset = transforms.ComputeRelativeTransform(prim, owner)
        assert not reset, prim.GetPath()
        np.testing.assert_allclose(relative.ExtractTranslation(), xyz, atol=1e-6, err_msg=str(prim.GetPath()))
        if prim.IsA(UsdGeom.Capsule):
            cylinder = collision.find("geometry/cylinder")
            capsule = UsdGeom.Capsule(prim)
            assert capsule.GetRadiusAttr().Get() == pytest.approx(float(cylinder.get("radius")))
            assert capsule.GetHeightAttr().Get() == pytest.approx(float(cylinder.get("length")))
            assert capsule.GetAxisAttr().Get() == "Z"
            direction = np.array(relative.TransformDir(Gf.Vec3d(0, 0, 1)))
            axis = rotation[:, 2]
            if direction @ axis < 0:
                direction = -direction
            np.testing.assert_allclose(direction, axis, atol=1e-5, err_msg=str(prim.GetPath()))
    assert not cylinders, f"Missing USD capsules for {list(cylinders)}"


@pytest.mark.sim
def test_capsule_requires_complete_local_group(tmp_path):
    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.Xform.Define(stage, "/Link")
    body = UsdGeom.Cylinder.Define(stage, "/Link/capsule_hip_0_body")
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="Incomplete capsule"):
        rebuild_capsules(source)

    for role in ("top_cap", "bottom_cap"):
        cap = UsdGeom.Sphere.Define(stage, f"/Link/capsule_hip_0_{role}")
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
    stage.GetRootLayer().Save()
    wrapper = tmp_path / "wrapper.usda"
    target = Usd.Stage.CreateNew(str(wrapper))
    target.DefinePrim("/Link").GetReferences().AddReference(str(source), "/Link")
    target.GetRootLayer().Save()
    with pytest.raises(ValueError, match="not defined in"):
        rebuild_capsules(wrapper)
