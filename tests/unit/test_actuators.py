import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.actuators import ActuatorNetGo1, LagBuffer, compute_torques
from wtw_isaaclab.envs.state import WtwState


@pytest.mark.parametrize("controller", ["P", "actuator_net"])
@pytest.mark.parametrize("use_lag", [True, False])
@torch.inference_mode()
def test_substeps_and_episode_reset(controller, use_lag):
    cfg = go1_cfg()
    n = 5
    env = ref.fake_env(n)
    state = WtwState(**ref.random_inputs(env))
    cfg.control.control_type = env.cfg.control.control_type = controller
    cfg.domain_rand.randomize_lag_timesteps = env.cfg.domain_rand.randomize_lag_timesteps = use_lag
    env.p_gains = torch.full((12,), env.cfg.control.stiffness["joint"])
    env.d_gains = torch.full((12,), env.cfg.control.damping["joint"])
    ref.init_buffers(env, "lag_buffer", "actuator_network", "joint_pos_err_last",
                     "joint_pos_err_last_last", "joint_vel_last", "joint_vel_last_last")
    lag = LagBuffer(n, 12, cfg.domain_rand.lag_timesteps, "cpu")
    net = ActuatorNetGo1(ref.NET, n, "cpu") if controller == "actuator_net" else None
    rng = torch.Generator().manual_seed(4)
    for step in range(20):
        if step == 9:
            ids = torch.tensor([0, 2])
            for sample in env.lag_buffer:
                sample[ids] = 0
            lag.reset(ids)
        if step % cfg.control.decimation == 0:
            state.actions.normal_(generator=rng)
        state.dof_pos.normal_(generator=rng)
        state.dof_vel.normal_(generator=rng)
        env.dof_pos.copy_(state.dof_pos)
        env.dof_vel.copy_(state.dof_vel)
        expected = ref.LeggedRobot._compute_torques(env, state.actions.clone())
        actual = compute_torques(state, cfg, lag, net)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(state.joint_pos_target, env.joint_pos_target)
        torch.testing.assert_close(lag.buffer, env.lag_buffer)
        if use_lag and step < 6:
            torch.testing.assert_close(state.joint_pos_target, state.default_dof_pos.expand(n, 12))
