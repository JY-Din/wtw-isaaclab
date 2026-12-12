from dataclasses import asdict

import numpy as np
import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg, mini_cheetah_cfg, play_cfg
from wtw_isaaclab.envs.state import time_outs


def test_effective_training_config():
    cfg = go1_cfg()
    for name, section in asdict(cfg).items():
        expected = getattr(ref.Cfg, name)
        for field, value in section.items():
            if field == "physx":
                assert value == ref.fields(expected.physx)
                continue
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


def test_randomization_and_step_counts():
    cfg = go1_cfg()
    assert vars(cfg.domain_rand) == ref.fields(ref.Cfg.domain_rand)
    env = ref.fake_env(1)
    env.sim_params = ref.SimpleNamespace(dt=float(np.float32(env.cfg.sim.dt)))
    ref.LeggedRobot._parse_cfg(env, env.cfg)
    assert cfg.max_episode_length == env.max_episode_length
    for name, expected in (("rand_interval", 201), ("gravity_rand_interval", 401),
                           ("gravity_rand_duration", 397), ("push_interval", 751)):
        assert getattr(cfg, name) == getattr(env.cfg.domain_rand, name) == expected
    assert cfg.resampling_steps == int(env.cfg.commands.resampling_time / env.dt) == 500


def test_mini_cheetah_config():
    cfg = mini_cheetah_cfg()
    assert cfg.init_state.pos == [0, 0, 0.32]
    for leg in ("FR", "FL", "RR", "RL"):
        angles = cfg.init_state.default_joint_angles
        assert angles[f"{leg}_hip_joint"] == (-0.1 if leg.endswith("R") else 0.1)
        assert angles[f"{leg}_thigh_joint"] == -0.8
        assert angles[f"{leg}_calf_joint"] == 1.62
    assert cfg.control.control_type == "P"
    assert cfg.control.stiffness == {"joint": 20}
    assert cfg.control.damping == {"joint": 0.5}
    assert cfg.rewards.base_height_target == 0.27
    c = cfg.commands
    assert c.body_height_cmd == c.limit_body_height == [-0.22, 0.13]
    assert c.footswing_height_range == c.limit_footswing_height == [0.03, 0.30]
    assert c.stance_width_range == c.limit_stance_width == [0.09, 0.39]
    assert c.stance_length_range == c.limit_stance_length == [0.35, 0.45]
    assert cfg.domain_rand == go1_cfg().domain_rand


def test_play_cfg():
    for cfg, control in ((go1_cfg(), "actuator_net"), (mini_cheetah_cfg(), "P")):
        dr = cfg.domain_rand
        flags = (
            "push_robots", "randomize_friction", "randomize_gravity", "randomize_restitution",
            "randomize_motor_offset", "randomize_motor_strength", "randomize_friction_indep",
            "randomize_ground_friction", "randomize_base_mass", "randomize_Kd_factor",
            "randomize_Kp_factor", "randomize_com_displacement",
        )
        for flag in flags:
            setattr(dr, flag, True)
        dr.lag_timesteps = 0
        dr.randomize_lag_timesteps = False
        cfg.control.control_type = "P" if control == "actuator_net" else "actuator_net"
        before = asdict(cfg)
        play = play_cfg(cfg)
        assert asdict(cfg) == before
        assert play.env.num_envs == 1
        assert play.control.control_type == control
        assert play.domain_rand.lag_timesteps == 6
        assert play.domain_rand.randomize_lag_timesteps
        for flag in flags:
            assert getattr(play.domain_rand, flag) is False
