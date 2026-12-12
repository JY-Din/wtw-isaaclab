from dataclasses import asdict

import numpy as np
import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.state import time_outs


def test_effective_training_config():
    cfg = go1_cfg()
    for name, section in asdict(cfg).items():
        expected = getattr(ref.Cfg, name)
        for field, value in section.items():
            assert value == getattr(expected, field), (name, field)
    assert vars(cfg.reward_scales) == ref.fields(ref.Cfg.reward_scales)
    assert cfg.dt == 4 * float(np.float32(0.005))
    assert cfg.max_episode_length == 1001
    cfg.commands.limit_vel_x[0] = 0
    assert go1_cfg().commands.limit_vel_x[0] == -5


def test_timeout_boundary():
    env = ref.fake_env(3)
    env.episode_length_buf = torch.tensor([1000, 1001, 1002])
    env.contact_forces = torch.zeros(3, 1, 3)
    env.termination_contact_indices = torch.tensor([0])
    env.root_states = torch.ones(3, 13)
    env.measured_heights = 0
    ref.LeggedRobot.check_termination(env)
    actual = time_outs(env.episode_length_buf, go1_cfg())
    torch.testing.assert_close(actual, env.time_out_buf)
    assert actual.tolist() == [False, False, True]
