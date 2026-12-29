"""Compare XYZW rotations with the installed IsaacLab backend."""

import pytest
import torch
from isaaclab.utils import math as lab

from wtw_isaaclab.envs import math_utils as wtw


@pytest.mark.sim
def test_quaternion_math():
    rng = torch.Generator().manual_seed(175)
    q, other = torch.nn.functional.normalize(torch.randn(2, 256, 4, generator=rng), dim=-1)
    v = torch.randn(256, 3, generator=rng)
    angles = torch.randn(256, generator=rng)
    torch.testing.assert_close(wtw.quat_from_angle_axis(angles, v), lab.quat_from_angle_axis(angles, v))
    torch.testing.assert_close(wtw.quat_conjugate(q), lab.quat_conjugate(q))
    product = lab.quat_mul(q, other)
    assert not torch.allclose(product, lab.quat_mul(other, q))
    torch.testing.assert_close(wtw.quat_mul(q, other), product)
    torch.testing.assert_close(wtw.quat_apply(q, v), lab.quat_apply(q, v))
    torch.testing.assert_close(wtw.quat_rotate(q, v), lab.quat_apply(q, v))
    torch.testing.assert_close(wtw.quat_rotate_inverse(q, v), lab.quat_apply_inverse(q, v))
    # WTW's yaw projection is tested separately. Lab extracts Euler yaw.
