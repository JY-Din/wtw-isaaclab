"""Batched IsaacGym rotations. Quaternions store (x, y, z, w)."""

import math

import torch
from torch import Tensor


def normalize(x: Tensor, eps: float = 1e-9) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    """Compose rotations, applying b first."""
    x1, y1, z1, w1 = a.unbind(-1)
    x2, y2, z2, w2 = b.unbind(-1)
    # IsaacGym's factored Hamilton product.
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return torch.stack((x, y, z, w), -1)


def quat_conjugate(q: Tensor) -> Tensor:
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def quat_apply(q: Tensor, v: Tensor) -> Tensor:
    xyz = q[..., :3]
    t = torch.cross(xyz, v, dim=-1) * 2
    return v + q[..., 3:] * t + torch.cross(xyz, t, dim=-1)


def _rotate(q: Tensor, v: Tensor, sign: int) -> Tensor:
    xyz, w = q[..., :3], q[..., 3:]
    return (v * (2 * w.square() - 1) + sign * torch.cross(xyz, v, dim=-1) * w * 2
            + xyz * (xyz * v).sum(-1, keepdim=True) * 2)


def quat_rotate(q: Tensor, v: Tensor) -> Tensor:
    return _rotate(q, v, 1)


def quat_rotate_inverse(q: Tensor, v: Tensor) -> Tensor:
    return _rotate(q, v, -1)


def quat_from_angle_axis(angle: Tensor, axis: Tensor) -> Tensor:
    """Convert angles in radians and unit or unnormalized axes to rotations."""
    half = angle.reshape(-1, 1) * 0.5
    return normalize(torch.cat((normalize(axis) * half.sin(), half.cos()), -1))


def quat_apply_yaw(quat: Tensor, vec: Tensor) -> Tensor:
    yaw = quat.clone()
    yaw[..., :2] = 0
    return quat_apply(normalize(yaw), vec)


def wrap_to_pi(angles: Tensor) -> Tensor:
    """Wrap angles in place to (-π, π] radians."""
    angles %= 2 * math.pi
    angles -= 2 * math.pi * (angles > math.pi)
    return angles


def torch_rand_float(lower: float, upper: float, shape: tuple[int, ...], device: str | torch.device) -> Tensor:
    return (upper - lower) * torch.rand(shape, device=device) + lower


def get_scale_shift(bounds: list[float]) -> tuple[float, float]:
    """Return scale and midpoint for mapping bounds to [-1, 1]."""
    low, high = bounds
    return 2 / (high - low), (high + low) / 2
