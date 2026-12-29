import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs import rewards
from wtw_isaaclab.envs.state import WtwState


@pytest.mark.parametrize("name", [k for k in vars(ref.CoRLRewards) if k.startswith("_reward_")])
def test_terms(name):
    env = ref.fake_env(31)
    state = WtwState(**ref.random_inputs(env))
    expected = getattr(ref.CoRLRewards(env), name)()
    actual = getattr(rewards, name)(state, go1_cfg())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(state.last_contacts, env.last_contacts)


@pytest.mark.parametrize("positive,ji22,termination", [
    (False, True, False), (True, True, True), (False, False, False),
])
def test_reward_accumulation(positive, ji22, termination):
    cfg = go1_cfg()
    n = 32
    env = ref.fake_env(n)
    state = WtwState(**ref.random_inputs(env))
    for settings in (cfg.rewards, env.cfg.rewards):
        settings.only_positive_rewards = positive
        settings.only_positive_rewards_ji22_style = ji22
    done = torch.arange(n) % 3 == 0
    if termination:
        cfg.reward_scales.termination = env.reward_scales["termination"] = -2.0
    ref.call("_prepare_reward_function", env)
    if termination:
        # CoRLRewards has no termination method. Exercise the real combination
        # path with a supplied indicator on both sides.
        env.reward_container._reward_termination = lambda: done
    env.rew_buf, env.rew_buf_pos, env.rew_buf_neg = torch.zeros(3, n)
    manager = rewards.RewardManager(cfg, n)
    assert manager.reward_scales == env.reward_scales
    assert list(manager.reward_functions) == env.reward_names
    # Give one row small penalties to prevent ji22 underflow, keeping the
    # remaining randomized rows for full-scale penalty and clipping checks.
    for key in ("base_pos", "dof_pos", "contact_forces", "projected_gravity",
                "foot_positions", "foot_velocities", "base_lin_vel", "base_ang_vel",
                "joint_pos_target", "last_joint_pos_target", "last_last_joint_pos_target"):
        getattr(state, key)[0].zero_()
    state.commands[0].zero_()
    state.commands[0, 3:5] = torch.tensor([-0.3, 3.0])
    state.gravity_vec[0] = torch.tensor([0., 0., -1.])
    for key, value in vars(state).items():
        setattr(env, key, value.clone())
    for step in range(5):
        state.contact_forces[:, 4, 2] = env.contact_forces[:, 4, 2] = 2 * (step % 2)
        ref.LeggedRobot.compute_reward(env)
        actual = manager.compute_reward(state, done if termination else None)
        torch.testing.assert_close(actual, env.rew_buf, atol=1e-8, rtol=1e-5)
        if ji22 and not positive:
            assert actual.max() > 1e-5
        torch.testing.assert_close(manager.episode_sums, env.episode_sums)
        torch.testing.assert_close(manager.command_sums, env.command_sums)
        torch.testing.assert_close(state.last_contacts, env.last_contacts)
        if step == 2:
            ids = torch.arange(0, n, 3)
            manager.reset(ids)
            for sums in (env.command_sums, env.episode_sums):
                for values in sums.values():
                    values[ids] = 0


@pytest.mark.parametrize("values", [[-1., 1.], [-2., 1.], [-1., 2.]])
def test_ji22_buckets_whole_batch_by_term_sum(values):
    """The stock terms have uniform signs, so inject one mixed-sign term."""
    cfg = go1_cfg()
    env = ref.fake_env(2)
    state = WtwState(**ref.random_inputs(env))
    ref.call("_prepare_reward_function", env)
    env.rew_buf, env.rew_buf_pos, env.rew_buf_neg = torch.zeros(3, 2)
    manager = rewards.RewardManager(cfg, 2)
    env.reward_names = ["tracking_lin_vel", "tracking_ang_vel"]
    env.reward_functions = [lambda: torch.ones(2), lambda: torch.tensor(values)]
    manager.reward_functions = {
        "tracking_lin_vel": lambda state, cfg: torch.ones(2),
        "tracking_ang_vel": lambda state, cfg: torch.tensor(values),
    }
    ref.LeggedRobot.compute_reward(env)
    torch.testing.assert_close(manager.compute_reward(state), env.rew_buf)


@pytest.mark.parametrize("name,file", [("go1", "go1.urdf"), ("mini_cheetah", "mini_cheetah_simple.urdf")])
def test_soft_limits(name, file):
    import xml.etree.ElementTree as ET

    import numpy as np

    from wtw_isaaclab.assets.specs import get_spec, urdf_joint_limits
    from wtw_isaaclab.config.wtw_cfg import mini_cheetah_cfg

    spec = get_spec(name)
    cfg = go1_cfg() if name == "go1" else mini_cheetah_cfg()
    root = ET.parse(ref.WTW_ROOT / "resources/robots" / name / "urdf" / file)
    props = np.zeros(12, dtype=[(k, "f4") for k in ("lower", "upper", "velocity", "effort")])
    for i, joint in enumerate(spec.joint_names):
        limit = root.find(f"joint[@name='{joint}']/limit")
        for key in props.dtype.names:
            props[key][i] = float(limit.attrib[key])
    env = ref.fake_env(12)
    state = WtwState(**ref.random_inputs(env))
    ref.call("_process_dof_props", env, props, 0)
    raw = urdf_joint_limits(spec)
    low, high = (torch.tensor(raw[k], dtype=torch.float32) for k in ("lower", "upper"))
    bounds = rewards.soft_position_limits(low, high, cfg.rewards.soft_dof_pos_limit)
    assert torch.equal(bounds, env.dof_pos_limits)
    state.dof_pos_limits = bounds
    rows = torch.arange(12)
    for side in (0, 1):
        for delta in (-1e-4, 0., 1e-4):
            q = bounds.mean(1).repeat(12, 1)
            q[rows, rows] = bounds[:, side] + delta
            state.dof_pos = env.dof_pos = q
            penalty = rewards._reward_dof_pos_limits(state, cfg)
            assert torch.equal(penalty, ref.CoRLRewards(env)._reward_dof_pos_limits())
            assert (penalty > 0).tolist() == [delta * (2 * side - 1) > 0] * 12
