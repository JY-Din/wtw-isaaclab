"""WTW physics randomization arithmetic."""

import torch
from torch import Tensor


def gravity_events(counter: int, interval: int, duration: int) -> list[str]:
    """Return ordered gravity changes for a global policy step (all counts in steps)."""
    events = []
    if counter % interval == 0:
        events.append("sample")
    if int(counter - duration) % interval == 0:
        events.append("clear")
    return events


def total_gravity(offset: Tensor) -> Tensor:
    """Add a world-frame acceleration offset to nominal gravity (m/s²)."""
    # WTW-QUIRK: _randomize_gravity uses -9.8 m/s² despite the configured -9.81.
    return offset + offset.new_tensor([0, 0, -9.8])


def gravity_direction(total: Tensor) -> Tensor:
    """Normalize world-frame gravity (m/s²) for the policy projection."""
    return total / total.norm(dim=-1, keepdim=True)


def material_table(friction: Tensor, restitution: Tensor, num_shapes: int) -> Tensor:
    """Expand per-robot coefficients into contiguous (N, S, 3) PhysX materials."""
    values = torch.stack((friction.flatten(), friction.flatten(), restitution.flatten()), dim=1)
    return values[:, None, :].expand(-1, num_shapes, -1).contiguous()


def scaled_inertia(inertia: Tensor, mass: Tensor, new_mass: Tensor) -> Tensor:
    """Scale flattened inertia tensors (kg·m²) by the ratio of new to old masses (kg)."""
    return inertia * (new_mass / mass)[..., None]
