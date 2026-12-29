import numpy as np
import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.commands import CommandManager, resampling_env_ids


@pytest.mark.parametrize("gaitwise,binary,exclusive", [
    (True, True, False), (True, False, False), (False, True, False), (False, False, True),
])
def test_resampling(gaitwise, binary, exclusive):
    cfg = go1_cfg()
    n = 128
    env = ref.fake_env(n)
    for c in (cfg.commands, env.cfg.commands):
        c.gaitwise_curricula = gaitwise
        c.binary_phases = binary
        c.exclusive_phase_offset = exclusive
    torch.manual_seed(123)
    np.random.seed(123)
    ids = torch.arange(n)
    env.commands = torch.zeros(n, 15)
    ref.call("_prepare_reward_function", env)
    ref.call("_init_command_distribution", env, ids)
    manager = CommandManager(cfg, n)
    assert manager.category_names == env.category_names
    for a, b in zip(manager.curricula, env.curricula, strict=True):
        assert a.keys == b.keys
        np.testing.assert_array_equal(a.grid, b.grid)
        np.testing.assert_array_equal(a.weights, b.weights)
        assert a.weights.sum() == 25

    for i, rows in enumerate([ids, ids[::2], ids[1::3], ids, ids[:1], ids[:0]]):
        for key, total in env.command_sums.items():
            total.uniform_(0, 1)
            if key in env.curriculum_thresholds:
                total.mul_(0.6).add_(0.65).mul_(500 * env.reward_scales[key] if i else 0)
        sums = {k: v.clone() for k, v in env.command_sums.items()}
        torch.manual_seed(49 + i)
        ref.call("_resample_commands", env, rows)
        torch.manual_seed(49 + i)
        manager.resample(rows, sums)
        torch.testing.assert_close(manager.commands, env.commands, atol=0, rtol=0)
        torch.testing.assert_close(sums, env.command_sums)
        np.testing.assert_array_equal(manager.env_command_bins, env.env_command_bins)
        np.testing.assert_array_equal(manager.env_command_categories, env.env_command_categories)
        for a, b in zip(manager.curricula, env.curricula, strict=True):
            np.testing.assert_array_equal(a.weights, b.weights)
    assert any(c.weights.sum() > 25 for c in manager.curricula)
    assert (manager.commands[:, :2].norm(dim=1) == 0).any()


def test_due_ids():
    lengths = torch.tensor([0, 1, 499, 500, 501, 999, 1000, 1001])
    env = ref.fake_env(len(lengths))
    env.episode_length_buf = lengths
    env.common_step_counter = 1
    env.cfg.domain_rand.rand_interval = 200
    env.cfg.domain_rand.gravity_rand_interval = 400
    env.cfg.domain_rand.gravity_rand_duration = 396
    env._call_train_eval = lambda *args: None
    env._teleport_robots = env._push_robots = env._randomize_dof_props = None
    env._step_contact_targets = lambda: None
    sampled = []
    env._resample_commands = sampled.append
    ref.LeggedRobot._post_physics_step_callback(env)
    torch.testing.assert_close(resampling_env_ids(lengths, go1_cfg()), sampled[0])
    assert sampled[0].tolist() == [0, 3, 6]


def test_training_and_evaluation_postprocess_the_same_raw_commands(monkeypatch):
    from wtw_isaaclab.envs.curriculum import RewardThresholdCurriculum
    from wtw_isaaclab.eval.final_policy import sample_in_distribution

    cfg = go1_cfg()
    manager = CommandManager(cfg, 3)
    weights = {f"weights_{name}": grid.weights for name, grid in zip(manager.category_names, manager.curricula)}
    raw = np.zeros((3, 15))
    raw[:, :2] = [[0.1, -0.1], [0.2, 0], [0.2, 0.1]]
    raw[:, 5:8] = [0.2, 0.4, 0.6]
    monkeypatch.setattr(RewardThresholdCurriculum, "sample", lambda self, n: (raw.copy(), np.zeros(n, dtype=int)))
    # Force the training draw into the trot category for all three robots.
    monkeypatch.setattr(torch, "rand", lambda n, device: torch.full((n,), 0.3, device=device))
    manager.resample(torch.arange(3), {})
    commands = sample_in_distribution(cfg, {"distribution": weights}, "trot", 3, seed=1)
    assert torch.equal(manager.commands, commands)
    assert torch.equal(commands[:, 5:8], torch.tensor([[0.5, 0., 0.]]).expand(3, 3))
    assert torch.equal(commands[:, :2], torch.tensor([[0., 0.], [0., 0.], [0.2, 0.1]]))
