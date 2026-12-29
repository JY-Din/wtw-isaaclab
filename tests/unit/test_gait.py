import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.gait import step_contact_targets


@pytest.mark.parametrize("pacing", [True, False])
def test_gaits_and_random_commands(pacing):
    cfg = go1_cfg()
    env = ref.fake_env(40)
    ref.random_inputs(env)
    cfg.commands.pacing_offset = env.cfg.commands.pacing_offset = pacing
    env.commands[:4, 5:8] = torch.cat((torch.zeros(1, 3), torch.eye(3) / 2))
    env.commands[:4, 8] = 0.5
    env.commands[4, 4:9] = torch.tensor([0, 1, 0, 0, 0.25])
    env.gait_indices[4] = 0.25
    env.doubletime_clock_inputs = torch.zeros_like(env.clock_inputs)
    env.halftime_clock_inputs = torch.zeros_like(env.clock_inputs)
    gait = env.gait_indices.clone()
    commands = env.commands.clone()
    for _ in range(30):
        ref.LeggedRobot._step_contact_targets(env)
        old = gait.clone()
        result = step_contact_targets(gait, commands, cfg, cfg.dt)
        torch.testing.assert_close(gait, old)
        torch.testing.assert_close(commands, env.commands)
        for key, value in result._asdict().items():
            torch.testing.assert_close(value, getattr(env, key))
        gait = result.gait_indices


@pytest.mark.parametrize("pacing", [True, False])
def test_observe_gait_commands_guard(pacing):
    cfg = go1_cfg()
    env = ref.fake_env(8)
    cfg.commands.pacing_offset = env.cfg.commands.pacing_offset = pacing
    ref.init_buffers(env, "desired_contact_states")
    env.gait_indices = torch.zeros(8)
    env.clock_inputs = torch.zeros(8, 4)
    env.doubletime_clock_inputs = torch.zeros_like(env.clock_inputs)
    env.halftime_clock_inputs = torch.zeros_like(env.clock_inputs)
    env.commands = torch.rand(8, 15, generator=torch.Generator().manual_seed(39))
    gait = env.gait_indices.clone()
    previous = None
    # Check initial zeros, then nonzero clock state left over from an enabled step.
    for observe in (False, True, False):
        cfg.env.observe_gait_commands = env.cfg.env.observe_gait_commands = observe
        env.commands[:, 9] += 0.01
        ref.LeggedRobot._step_contact_targets(env)
        result = step_contact_targets(gait, env.commands.clone(), cfg, cfg.dt, previous=previous)
        for name, value in result._asdict().items():
            if name == "foot_indices" and previous is None:
                assert not hasattr(env, name)
                assert not value.any()
            else:
                torch.testing.assert_close(value, getattr(env, name))
        previous = result
        gait = result.gait_indices
