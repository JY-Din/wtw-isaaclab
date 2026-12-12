import numpy as np
import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.envs.curriculum import RewardThresholdCurriculum


@pytest.mark.filterwarnings(
    r"ignore:__array__ implementation doesn't accept a copy keyword:DeprecationWarning:"
    r"^go1_gym\.envs\.base\.curriculum$"
)
def test_seeded_samples_and_updates():
    grid = dict(x=(-2, 2, 13), y=(-1, 1, 7), yaw=(-1, 1, 9))
    ours = RewardThresholdCurriculum(41, **grid)
    theirs = ref.curriculum.RewardThresholdCurriculum(41, **grid)
    rng = torch.Generator().manual_seed(99)
    for obj in (ours, theirs):
        obj.set_to(-np.ones(3) * 0.4, np.ones(3) * 0.4)
    for _ in range(7):
        values, ids = ours.sample(32)
        expected, bins = theirs.sample(32)
        np.testing.assert_array_equal(ids, bins)
        np.testing.assert_array_equal(values, expected)
        rewards = torch.rand(2, 32, generator=rng)
        for obj in (ours, theirs):
            obj.update(ids, rewards, [0.5, 0.7], local_range=0.35)
        np.testing.assert_array_equal(ours.weights, theirs.weights)
