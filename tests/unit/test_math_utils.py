import math

import torch

import wtw_ref as ref
from wtw_isaaclab.envs import math_utils as m


def test_reference_math():
    torch.manual_seed(13)
    a, b = torch.randn(2, 96, 4)
    v = torch.randn(96, 3)
    angles = torch.randn(96) * 10
    for name, args in [
        ("normalize", (a,)), ("quat_conjugate", (a,)), ("quat_mul", (a, b)),
        ("quat_rotate", (a, v)), ("quat_rotate_inverse", (a, v)),
        ("quat_apply", (a, v)), ("quat_from_angle_axis", (angles, v)),
    ]:
        torch.testing.assert_close(getattr(m, name)(*args), getattr(ref.utils, name)(*args))
    torch.testing.assert_close(m.quat_apply_yaw(a, v), ref.math_utils.quat_apply_yaw(a, v))
    torch.testing.assert_close(m.wrap_to_pi(angles.clone()), ref.math_utils.wrap_to_pi(angles.clone()))
    assert m.get_scale_shift([-2, 5]) == ref.math_utils.get_scale_shift([-2, 5])
    torch.manual_seed(92)
    actual = m.torch_rand_float(-3, 2, (5, 3), "cpu")
    torch.manual_seed(92)
    torch.testing.assert_close(actual, ref.utils.torch_rand_float(-3, 2, (5, 3), "cpu"))


def test_xyzw_roll_pitch_yaw():
    axes = torch.eye(3)
    q = m.quat_from_angle_axis(torch.full((3,), math.pi / 2), axes)
    torch.testing.assert_close(q, torch.cat((axes, torch.ones(3, 1)), 1) / math.sqrt(2))
    v = axes[[1, 2, 0]]
    identity = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
    torch.testing.assert_close(m.quat_apply(identity, v), v)
    torch.testing.assert_close(m.quat_apply(q, v), axes[[2, 0, 1]])
    torch.testing.assert_close(m.quat_rotate_inverse(q, m.quat_rotate(q, v)), v)
    torch.testing.assert_close(m.quat_mul(q, m.quat_conjugate(q)), identity)
