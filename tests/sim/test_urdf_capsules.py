"""Check real collision geometry after conversion and capsule repair."""

import xml.etree.ElementTree as ET

import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from wtw_isaaclab.assets.robots import build_robot_usd
from wtw_isaaclab.assets.specs import GO1, MINI_CHEETAH
from wtw_isaaclab.assets.usd_tools import collider_summary, rebuild_capsules


@pytest.mark.sim
@pytest.mark.parametrize("spec,count,radius", [(GO1, 4, 0.02), (MINI_CHEETAH, 16, 0.0175)])
def test_capsules(tmp_path, spec, count, radius):
    path = build_robot_usd(spec, cache_dir=tmp_path)
    assert rebuild_capsules(path) == 0
    stage = Usd.Stage.Open(str(path))
    shapes = collider_summary(stage)
    colliders = [p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert not any(p.IsA(UsdGeom.Cylinder) for p in colliders)
    assert sum(p.IsA(UsdGeom.Capsule) for p in colliders) == count
    for foot in spec.foot_names:
        assert shapes[foot] == [dict(type="Sphere", radius=pytest.approx(radius))]
        if spec == GO1:
            assert shapes[foot.replace("foot", "hip")] == [
                dict(type="Capsule", radius=pytest.approx(0.046), height=pytest.approx(0.04), axis="Z")
            ]
    for link in ET.parse(spec.urdf).findall("link"):
        cylinders = link.findall("collision/geometry/cylinder")
        if cylinders:
            expected = sorted((float(c.get("radius")), float(c.get("length"))) for c in cylinders)
            actual = shapes[link.attrib["name"]]
            assert all(s["type"] == "Capsule" and s["axis"] == "Z" for s in actual)
            assert len(actual) == len(expected)
            for shape, dims in zip(sorted(actual, key=lambda s: s["radius"]), expected):
                assert (shape["radius"], shape["height"]) == pytest.approx(dims)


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
