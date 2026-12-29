import io
import pickle
from dataclasses import asdict

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml

import wtw_ref as ref
from wtw_isaaclab import task_id
from wtw_isaaclab.config.wtw_cfg import (
    apply_params, go1_cfg, go2_cfg, mini_cheetah_cfg, play_cfg, robot_cfg, validate_robot,
)
from wtw_isaaclab.envs.state import time_outs


def test_effective_training_config():
    cfg = go1_cfg()
    for name, section in asdict(cfg).items():
        expected = getattr(ref.Cfg, name)
        for field, value in section.items():
            if (name, field) == ("env", "reset_history_on_episode_reset"):
                assert not hasattr(ref.Cfg.env, field)
                assert value is False
                continue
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
    for leg in ("FL", "FR", "RL", "RR"):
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


def test_go2_config():
    go1 = asdict(go1_cfg())
    changes = {
        f"{section}.{key}": value
        for section, fields in asdict(go2_cfg()).items()
        for key, value in fields.items() if value != go1[section][key]
    }
    assert changes == {
        "env.num_envs": 4096,
        "control.stiffness": {"joint": 25.0},
        "control.damping": {"joint": 0.6},
    }


@pytest.mark.parametrize("robot,factory,name", [
    ("go1", go1_cfg, "Go1"),
    ("mini_cheetah", mini_cheetah_cfg, "MiniCheetah"),
    ("go2", go2_cfg, "Go2"),
])
def test_robot_config_and_tasks(robot, factory, name):
    assert robot_cfg(robot) == factory()
    for play, variant in ((False, ""), (True, "Play")):
        task = task_id(robot, play=play)
        assert task == f"WTW-{name}{'-Play' if play else ''}-v0"
        entry = gym.spec(task).kwargs["env_cfg_entry_point"]
        assert entry == f"wtw_isaaclab.envs.{robot}_env_cfg:{name}{variant}EnvCfg"


def test_unknown_robot():
    with pytest.raises(ValueError, match="unknown_robot"):
        robot_cfg("unknown_robot")


def test_validate_robot():
    validate_robot(go1_cfg(), "go1")
    validate_robot(go2_cfg(), "go2")
    cfg = mini_cheetah_cfg()
    validate_robot(cfg, "mini_cheetah")
    cfg.control.control_type = "actuator_net"
    with pytest.raises(ValueError, match="mini_cheetah.*control.control_type.*actuator_net"):
        validate_robot(cfg, "mini_cheetah")


def test_play_cfg():
    for cfg, control in ((go1_cfg(), "actuator_net"), (mini_cheetah_cfg(), "P"), (go2_cfg(), "actuator_net")):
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


def test_pretrained_params(monkeypatch):
    # The trusted release includes CUDA storage even though Cfg is plain data.
    def load_cpu(data):
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)

    monkeypatch.setattr(torch.storage, "_load_from_bytes", load_cpu)
    with (ref.WTW_RUN / "parameters.pkl").open("rb") as stream:
        params = pickle.load(stream)["Cfg"]
    cfg = go1_cfg()
    result, ignored = apply_params(cfg, params)
    expected = go1_cfg()
    expected.domain_rand.gravity_range = [-2, 2]
    assert cfg == go1_cfg()
    assert result == expected
    original = asdict(cfg)
    assert ignored == sorted(
        f"{section}.{key}" for section, values in params.items()
        for key in values if key not in original.get(section, {})
    )


@pytest.mark.parametrize("factory", [go1_cfg, mini_cheetah_cfg, go2_cfg])
@pytest.mark.parametrize("reset_history", [False, True])
def test_yaml_round_trip(factory, reset_history):
    cfg = factory()
    assert cfg.env.reset_history_on_episode_reset is False
    cfg.env.reset_history_on_episode_reset = reset_history
    cfg.env.num_envs = 64
    cfg.sim.physx.num_threads = 5
    data = yaml.safe_load(yaml.safe_dump(asdict(cfg)))
    assert data["env"]["reset_history_on_episode_reset"] is reset_history
    assert apply_params(factory(), data) == (cfg, [])


def test_saved_history_setting():
    saved = asdict(go1_cfg())
    del saved["env"]["reset_history_on_episode_reset"]
    cfg, ignored = apply_params(go1_cfg(), saved)
    assert not ignored
    assert cfg.env.reset_history_on_episode_reset is False

    saved["env"]["reset_history_on_episode_reset"] = True
    cfg, ignored = apply_params(go1_cfg(), saved)
    assert not ignored
    assert cfg.env.reset_history_on_episode_reset is True


def test_partial_updates():
    cfg = go1_cfg()
    changed, ignored = apply_params(cfg, {
        "init_state": {"default_joint_angles": {"FR_hip_joint": np.float32(0.5)}},
        "domain_rand": {"gravity_range": np.array([-2, 2])},
    })
    assert not ignored
    assert changed.init_state.default_joint_angles == {**cfg.init_state.default_joint_angles, "FR_hip_joint": 0.5}
    yaml.safe_dump(asdict(changed))
    with pytest.raises(TypeError, match="domain_rand.gravity_range"):
        apply_params(cfg, {"domain_rand": {"gravity_range": 1.0}})


def test_empty_contact_list_keeps_element_type():
    cfg = go1_cfg()
    cfg.asset.penalize_contacts_on = []
    restored, ignored = apply_params(cfg, {"asset": {"penalize_contacts_on": ["calf"]}})
    assert not ignored and restored.asset.penalize_contacts_on == ["calf"]
    with pytest.raises(TypeError, match="asset.penalize_contacts_on"):
        apply_params(cfg, {"asset": {"penalize_contacts_on": [1]}})


def test_physics_overrides():
    from types import SimpleNamespace

    from wtw_isaaclab.config.wtw_cfg import validate_physics

    cfg = go1_cfg()
    scene = SimpleNamespace(
        dt=0.005, physics_material=go1_cfg().terrain,
        physics=SimpleNamespace(solver_type=1, bounce_threshold_velocity=0.5,
                                gpu_max_rigid_contact_count=2**23),
    )
    validate_physics(cfg, scene)
    cfg.sim.dt = 0.01
    cfg.sim.gravity[2] = -8.0
    for name in vars(cfg.sim.physx):
        setattr(cfg.sim.physx, name, getattr(cfg.sim.physx, name) + 1)
    cfg.terrain.static_friction = cfg.terrain.dynamic_friction = cfg.terrain.restitution = 0.25
    with pytest.raises(ValueError) as exc:
        validate_physics(cfg, scene)
    for name in vars(cfg.sim.physx):
        assert f"sim.physx.{name}" in str(exc.value)
    for name in ("sim.dt", "sim.gravity", "terrain.static_friction", "terrain.dynamic_friction", "terrain.restitution"):
        assert name in str(exc.value)
    cfg = go1_cfg()
    cfg.sim.dt = scene.dt = 0.01
    cfg.terrain.restitution = scene.physics_material.restitution = 0.25
    validate_physics(cfg, scene)


def test_observation_layout():
    from wtw_isaaclab.config.wtw_cfg import validate_observation_layout

    validate_observation_layout(go1_cfg())
    validate_observation_layout(mini_cheetah_cfg())
    validate_observation_layout(go2_cfg())
    with pytest.raises(ValueError, match="actor.*66.*history.*2100.*1980"):
        apply_params(go1_cfg(), {"env": {"observe_clock_inputs": False}})
    with pytest.raises(ValueError, match="commands.num_commands"):
        apply_params(go1_cfg(), {"env": {"observe_clock_inputs": False}, "commands": {"num_commands": 19}})
    with pytest.raises(ValueError, match="num_privileged_obs"):
        apply_params(go1_cfg(), {"env": {"num_privileged_obs": 1}})
    with pytest.raises(ValueError, match="num_observation_history"):
        apply_params(go1_cfg(), {"env": {"num_observation_history": 0}})
    with pytest.raises(ValueError, match="observation_space.*state_space"):
        validate_observation_layout(go1_cfg(), observation_space=69, state_space=1)
    with pytest.raises(ValueError, match="compute_final_obs"):
        validate_observation_layout(go1_cfg(), compute_final_obs=True)
