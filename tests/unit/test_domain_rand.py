"""CPU checks for WTW's domain randomization."""

import torch

from wtw_isaaclab.envs.domain_rand import (
    gravity_direction, gravity_events, material_table, scaled_inertia, total_gravity,
)


def test_gravity_events():
    timeline = {"sample": [], "clear": []}
    for counter in range(2501):
        expected = []
        if counter % int(401) == 0:
            expected.append("sample")
        if int(counter - 397) % int(401) == 0:
            expected.append("clear")
        events = gravity_events(counter, 401, 397)
        assert events == expected
        assert len(events) <= 1
        for event in events:
            timeline[event].append(counter)
    assert timeline["sample"] == list(range(0, 2501, 401))
    assert timeline["clear"] == list(range(397, 2501, 401))
    assert gravity_events(0, 401, 401) == ["sample", "clear"]


def test_gravity():
    total = total_gravity(torch.tensor([3., 4., -2.2]))
    torch.testing.assert_close(total, torch.tensor([3., 4., -12.]))
    direction = gravity_direction(total)
    torch.testing.assert_close(direction, total / 13)
    torch.testing.assert_close(direction.norm(), torch.tensor(1.))


def test_material_table():
    table = material_table(torch.tensor([0.1, 2.]), torch.tensor([0.4, 0.]), 7)
    expected = torch.tensor([[0.1, 0.1, 0.4], [2., 2., 0.]])
    assert table.shape == (2, 7, 3)
    torch.testing.assert_close(table, expected[:, None].expand(2, 7, 3))


def test_scaled_inertia():
    inertia = torch.arange(18.).reshape(2, 1, 9)
    result = scaled_inertia(inertia, torch.tensor([[4.], [2.]]), torch.tensor([[3.], [5.]]))
    torch.testing.assert_close(result[0], inertia[0] * 0.75)
    torch.testing.assert_close(result[1], inertia[1] * 2.5)
