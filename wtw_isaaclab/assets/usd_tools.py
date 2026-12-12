"""Inspect and repair WTW collision geometry after Isaac Sim import."""

import re
from collections.abc import Sequence
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

_PART = re.compile(r"(capsule_.+)_(body|top_cap|bottom_cap)")


def rebuild_capsules(usd_path: Path) -> int:
    """Replace authored collision triples in a flat USD and return the replacement count."""
    stage = Usd.Stage.Open(str(usd_path))
    layer = stage.GetRootLayer()
    groups = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        match = _PART.fullmatch(prim.GetName())
        if not match:
            continue
        path = prim.GetPath()
        local = layer.GetPrimAtPath(path)
        if not local or local.specifier != Sdf.SpecifierDef:
            raise ValueError(f"{path} is not defined in {usd_path}")
        name, role = match.groups()
        dest = path.GetParentPath().AppendChild(name)
        groups.setdefault(dest, {})[role] = prim

    for dest, parts in groups.items():
        missing = {"body", "top_cap", "bottom_cap"} - parts.keys()
        if missing:
            raise ValueError(f"Incomplete capsule {dest}, missing {sorted(missing)}")
        if stage.GetPrimAtPath(dest):
            raise ValueError(f"Capsule destination already exists at {dest}")
        for role, prim in parts.items():
            shape = UsdGeom.Cylinder if role == "body" else UsdGeom.Sphere
            if not prim.IsA(shape) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"Expected {shape.__name__} collider at {prim.GetPath()}")

    for dest, parts in groups.items():
        body = UsdGeom.Cylinder(parts["body"])
        radius = body.GetRadiusAttr().Get()
        height = body.GetHeightAttr().Get()
        axis = body.GetAxisAttr().Get()
        # ISSUE-008: copy the geometry prim itself, including xform ops, purpose and physics APIs.
        if not Sdf.CopySpec(layer, body.GetPath(), layer, dest):
            raise RuntimeError(f"Cannot copy collider to {dest}")
        capsule = UsdGeom.Capsule.Define(stage, dest)
        capsule.GetRadiusAttr().Set(radius)
        capsule.GetHeightAttr().Set(height)
        capsule.GetAxisAttr().Set(axis)
        capsule.GetExtentAttr().Clear()
        capsule.GetExtentAttr().Set(capsule.ComputeExtent(Usd.TimeCode.Default()))
        for prim in parts.values():
            if not stage.RemovePrim(prim.GetPath()):
                raise RuntimeError(f"Cannot remove {prim.GetPath()}")
    if groups:
        layer.Save()
    return len(groups)


def collider_summary(stage: Usd.Stage) -> dict[str, list[dict]]:
    """Group colliders by owning rigid body, with dimensions in m."""
    result = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            result[prim.GetName()] = []
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        if not owner:
            raise ValueError(f"Collider has no rigid body at {prim.GetPath()}")
        shape = {"type": prim.GetTypeName()}
        for attr in ("radius", "height", "axis", "size"):
            if prim.HasAttribute(attr):
                shape[attr] = prim.GetAttribute(attr).Get()
        if prim.IsA(UsdGeom.Cube):
            scale = UsdGeom.Xformable(prim).GetLocalTransformation().ExtractRotationMatrix()
            shape["size"] = [shape["size"] * row.GetLength() for row in scale]
        result[owner.GetName()].append(shape)
    return result


def filter_collision_pairs(usd_path: Path, pairs: Sequence[tuple[str, str]]) -> int:
    """Exclude named rigid-body pairs from collisions and return the pair count."""
    stage = Usd.Stage.Open(str(usd_path))
    bodies = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.setdefault(prim.GetName(), []).append(prim)

    for name in {name for pair in pairs for name in pair}:
        count = len(bodies.get(name, ()))
        if count != 1:
            raise ValueError(f"Expected one rigid body named {name} in {usd_path}, found {count}")

    for first, second in pairs:
        source = bodies[first][0]
        target = bodies[second][0].GetPath()
        if not source.HasAPI(UsdPhysics.FilteredPairsAPI):
            UsdPhysics.FilteredPairsAPI.Apply(source)
        rel = UsdPhysics.FilteredPairsAPI(source).CreateFilteredPairsRel()
        if target not in rel.GetTargets():
            rel.AddTarget(target)
    layer = stage.GetRootLayer()
    if layer.dirty:
        layer.Save()
    return len(pairs)


def filtered_pairs(stage: Usd.Stage) -> list[tuple[str, str]]:
    """Return collision exclusions as sorted pairs of source and target body names."""
    return sorted(
        (prim.GetName(), target.name)
        for prim in stage.Traverse(Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI)
        for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
    )
