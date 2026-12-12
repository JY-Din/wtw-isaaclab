import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.observations import compute_observations, noise_scale_vec
from wtw_isaaclab.envs.state import WtwState


@pytest.mark.parametrize("noise", [False, True])
def test_observations(noise):
    cfg = go1_cfg()
    env = ref.fake_env(17)
    state = WtwState(**ref.random_inputs(env))
    ref.init_buffers(env, "commands_scale")
    env.cfg.noise.add_noise = cfg.noise.add_noise = noise
    env.noise_scale_vec = ref.LeggedRobot._get_noise_scale_vec(env, env.cfg)
    torch.testing.assert_close(noise_scale_vec(cfg), env.noise_scale_vec)
    state.friction_coeffs[0, 0] = env.friction_coeffs[0, 0] = 70
    state.dof_vel[2, 1] = env.dof_vel[2, 1] = -3000
    torch.manual_seed(91)
    ref.LeggedRobot.compute_observations(env)
    gen = torch.Generator().manual_seed(91) if noise else None
    obs, privileged = compute_observations(state, cfg, generator=gen)
    assert obs.shape == (17, 70)
    assert privileged.shape == (17, 2)
    # Upstream clips both buffers in step(), after compute_observations().
    torch.testing.assert_close(obs, env.obs_buf.clip(-100, 100))
    torch.testing.assert_close(privileged, env.privileged_obs_buf.clip(-100, 100))
    if not noise:
        scales = torch.tensor([2, 2, .25, 2, 1, 1, 1, 1, 1, .15, .3, .3, 1, 1, 1])
        torch.testing.assert_close(obs[:, :3], state.projected_gravity)
        torch.testing.assert_close(obs[:, 3:18], state.commands * scales)
        torch.testing.assert_close(obs[:, 18:30], state.dof_pos - state.default_dof_pos)
        torch.testing.assert_close(obs[:, 30:42], (state.dof_vel * .05).clip(-100, 100))
        torch.testing.assert_close(obs[:, 42:54], state.actions)
        torch.testing.assert_close(obs[:, 54:66], state.last_actions)
        torch.testing.assert_close(obs[:, 66:], state.clock_inputs)
