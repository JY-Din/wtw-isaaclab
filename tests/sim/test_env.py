"""WTW policy transitions with live PhysX articulations."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from wtw_isaaclab.envs.go1_env_cfg import Go1EnvCfg
from wtw_isaaclab.envs.mini_cheetah_env_cfg import MiniCheetahEnvCfg
from wtw_isaaclab.envs.wtw_env import WtwLocomotionEnv

pytestmark = pytest.mark.sim


def _disable_physics_dr(cfg):
    dr = cfg.wtw.domain_rand
    dr.randomize_friction = dr.randomize_restitution = False
    dr.randomize_base_mass = dr.randomize_gravity = False


@pytest.fixture(scope="module", params=[Go1EnvCfg, MiniCheetahEnvCfg])
def scene(request):
    cfg = request.param()
    _disable_physics_dr(cfg)
    cfg.scene.num_envs = 4
    cfg.seed = 42
    cfg.wtw.noise.add_noise = False
    env = WtwLocomotionEnv(cfg)
    try:
        yield env
    finally:
        env.close()


@pytest.fixture
def env(scene):
    scene.reset(seed=42)
    return scene


def test_step_and_efforts(env):
    assert env._physics_handles_decimation is False
    assert env.action_space.shape == (4, 12)
    assert env.observation_space.shape == (4, 70)
    assert env.state_space.shape == (4, 2)
    assert env.joint_names == list(env.spec.joint_names)
    assert env.foot_names == [f"{leg}_foot" for leg in ("FR", "FL", "RR", "RL")]
    assert [env.contact_sensor.body_names[i] for i in env.sensor_ids.tolist()] == env.robot.body_names
    assert [env.robot.body_names[i] for i in env.termination_contact_indices.tolist()] == ["base"]
    assert len(env.penalised_contact_indices) == 8
    base = env.robot.backend_body_names.index("base")
    np.testing.assert_allclose(env.robot.root_view.get_coms().numpy()[:, base, :3], 0, atol=1e-7)
    materials = env.robot.root_view.get_material_properties().numpy()
    np.testing.assert_allclose(materials, np.broadcast_to([1., 1., 0.], materials.shape))
    assert not env.obs_history.any()
    first = env.get_observations()
    assert first.keys() == {"obs", "privileged_obs", "obs_history"}
    action = torch.rand_like(env.actions)
    env.step(action)
    with patch.object(env, "_apply_action", wraps=env._apply_action) as apply, \
            patch.object(env.lag_buffer, "push", wraps=env.lag_buffer.push) as push:
        obs, _, _, _, _ = env.step(-action)
    assert apply.call_count == push.call_count == 4
    assert {k: v.shape for k, v in obs.items()} == {"policy": (4, 70), "critic": (4, 2), "history": (4, 2100)}
    torch.testing.assert_close(obs["history"][:, -70:], obs["policy"])
    torch.testing.assert_close(obs["critic"], action.new_tensor([1, -1]).expand(4, 2))
    torch.testing.assert_close(env.robot.actuators.applied_effort.torch[:, env.joint_ids], env.torques)
    forces = env.robot.root_view.get_dof_actuation_forces().numpy()
    np.testing.assert_allclose(forces[:, env.joint_ids.tolist()], env.torques.cpu().numpy(), atol=1e-6)


def test_standing(scene, monkeypatch):
    env = scene
    dr = env.wtw.domain_rand
    monkeypatch.setattr(dr, "randomize_motor_strength", False)
    monkeypatch.setattr(dr, "randomize_motor_offset", False)
    env.motor_strengths.fill_(1)
    env.motor_offsets.zero_()
    env.reset(seed=42)
    action = torch.zeros_like(env.actions)
    support = []
    non_feet = [i for i, name in enumerate(env.robot.body_names) if name not in env.spec.foot_names]
    for step in range(250):
        _, _, terminated, timeout, _ = env.step(action)
        assert not (terminated | timeout).any(), step
        z = env.base_pos[:, 2]
        assert ((z > 0.15) & (z < 0.5)).all(), (step, z)
        if step >= 200:
            forces = env.contact_forces[:, non_feet].norm(dim=-1)
            assert (forces <= 1.0).all(), (step, forces)
            support.append(env.contact_forces[:, env.feet_indices, 2].sum(1))
    weight = env.robot.root_view.get_masses().numpy().sum(1) * 9.8
    np.testing.assert_allclose(torch.stack(support).mean(0).cpu().numpy(), weight, rtol=0.1)


def test_partial_reset(env):
    action = torch.rand_like(env.actions)
    env.step(action)
    ids = torch.tensor([0, 2], device=env.device)
    history = env.obs_history.clone()
    gravity = env.projected_gravity.clone()
    old_pos = env.dof_pos.clone()
    old_commands = env.commands.clone()
    net = env.actuator_net
    if net:
        previous = [t.clone() for t in (*net.errors, *net.velocities)]
    env._reset_idx(ids)
    ratio = env.dof_pos[ids] / env.default_dof_pos
    assert ((ratio >= 0.5) & (ratio <= 1.5)).all()
    assert not env.dof_vel[ids].any()
    positions = env.robot.root_view.get_dof_positions().numpy()[:, env.joint_ids.tolist()]
    np.testing.assert_allclose(positions[ids.tolist()], env.dof_pos[ids].cpu().numpy(), atol=1e-6)
    assert (env.root_states[ids, 7:].abs() <= 0.5).all()
    assert ((env.root_states[ids, :2] - env.env_origins[ids, :2]).abs() <= 0.2).all()
    assert not env.gait_indices[ids].any()
    assert not env.last_actions[ids].any() and not env.last_last_actions[ids].any()
    assert all(not item[ids].any() for item in env.lag_buffer.buffer)
    assert not torch.equal(old_commands[ids], env.commands[ids])
    assert not torch.equal(old_pos[ids], env.dof_pos[ids])
    torch.testing.assert_close(old_pos[1::2], env.dof_pos[1::2])
    torch.testing.assert_close(history, env.obs_history)
    assert history.any()
    if net:
        for saved, current in zip(previous, (*net.errors, *net.velocities)):
            assert saved.any()
            torch.testing.assert_close(saved, current)
    obs = env._get_observations()["policy"]
    torch.testing.assert_close(obs[ids, :3], gravity[ids])
    torch.testing.assert_close(obs[ids, 18:30], env.dof_pos[ids] - env.default_dof_pos)
    assert not obs[ids, 30:42].any()
    assert not obs[ids, 54:66].any()
    torch.testing.assert_close(env.last_actions[ids], action[ids])


def test_termination_and_timeout(env):
    action = torch.zeros_like(env.actions)
    env.episode_length_buf[0] = 1000
    assert not env.step(action)[3].any()
    _, _, _, timeout, extras = env.step(action)
    assert timeout.tolist() == [True, False, False, False]
    torch.testing.assert_close(timeout, extras["time_outs"])
    assert env.episode_length_buf[0] == 0
    # Isolate height and the exact contact threshold from penetration correction.
    with patch.object(env, "_read_state"):
        env.contact_forces.zero_()
        env.base_pos[:, 2] = action.new_tensor([0.049, 0.05, 0.3, 0.3])
        env.contact_forces[2:, env.termination_contact_indices, 2] = action.new_tensor([[1.0], [1.01]])
        assert env._get_dones()[0].tolist() == [True, False, False, True]


def test_commands_and_extras(env):
    old = env.commands.clone()
    env.episode_length_buf.fill_(498)
    action = torch.zeros_like(env.actions)
    env.step(action)
    torch.testing.assert_close(env.commands, old)
    # Make one previous bin successful at the edge of the active grid.
    curriculum = env.curricula[env.env_command_categories[0]]
    env.env_command_bins[0] = np.flatnonzero(curriculum.weights)[0]
    area = curriculum.weights.sum()
    for key in vars(env.wtw.curriculum_thresholds):
        env.command_sums[key][0] = 500 * env.reward_manager.reward_scales[key]
    env.step(action)
    assert curriculum.weights.sum() > area
    assert not torch.equal(env.commands, old)
    assert (env.command_sums["ep_timesteps"] == 1).all()
    env._reset_idx(torch.arange(4, device=env.device))
    assert "curriculum" not in env.extras
    assert env.extras["env_bins"].shape == (4,)
    episode = env.extras["train/episode"]
    assert {"rew_" + key for key in env.episode_sums} <= episode.keys()
    assert {"min_action", "max_action", "max_command_swing_height", "min_command_x_vel"} <= episode.keys()
    for category in env.category_names:
        assert "command_area_" + category in episode
        assert {"weights_" + category, "grid_" + category} <= env.extras["curriculum/distribution"].keys()


def test_motor_draws(env):
    action = torch.zeros_like(env.actions)
    env.episode_length_buf.fill_(199)
    strength, offset = env.motor_strengths.clone(), env.motor_offsets.clone()
    env.step(action)
    torch.testing.assert_close(env.motor_strengths, strength)
    torch.testing.assert_close(env.motor_offsets, offset)
    for advance in (lambda: env.step(action), lambda: env._reset_idx(torch.arange(4, device=env.device))):
        advance()
        assert not torch.equal(strength, env.motor_strengths)
        assert not torch.equal(offset, env.motor_offsets)
        strength, offset = env.motor_strengths.clone(), env.motor_offsets.clone()
        assert ((strength >= 0.9) & (strength <= 1.1)).all()
        assert (strength == strength[:, :1]).all()
        assert (offset.abs() <= 0.02).all()


def test_upside_down_contact(env):
    pose = env.root_states[:, :7].clone()
    pose[:, 2] = 0.13
    pose[:, 3:] = pose.new_tensor([1, 0, 0, 0])
    env.robot.write_root_pose_to_sim_index(root_pose=pose)
    env.robot.write_root_velocity_to_sim_index(root_velocity=pose.new_zeros((4, 6)))
    for _ in range(30):
        _, _, terminated, _, _ = env.step(torch.zeros_like(env.actions))
        contact = (env.contact_forces[:, env.termination_contact_indices].norm(dim=-1) > 1).any(1)
        if contact.any():
            assert terminated[contact].all()
            assert (env.projected_gravity[contact, 2] > 0).all()
            torch.testing.assert_close(env.obs_buf["policy"][contact, :3], env.projected_gravity[contact])
            torch.testing.assert_close(env.obs_buf["policy"][contact, 18:30],
                                       env.dof_pos[contact] - env.default_dof_pos)
            return
    pytest.fail("No upside-down base contact measured")
