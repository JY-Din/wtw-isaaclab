"""Offline compatibility with the pinned WTW Go1 deploy reader."""

import json
import pickle
import runpy
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.learn.deploy_export import deploy_parameters, write_deploy_parameters


def _check_builtins(value):
    if type(value) is dict:
        for key, item in value.items():
            assert type(key) is str
            _check_builtins(item)
    elif type(value) is list:
        for item in value:
            _check_builtins(item)
    else:
        assert type(value) in (str, int, float, bool, type(None))


def test_deploy_parameters(tmp_path):
    cfg = go1_cfg()
    cfg.domain_rand.gravity_range = [-2.0, 2.0]
    path = write_deploy_parameters(tmp_path, cfg)
    assert path == tmp_path / "parameters.pkl"
    blob = path.read_bytes()
    assert blob.startswith(b"\x80\x04")
    params = pickle.loads(blob)
    _check_builtins(params)
    assert params == deploy_parameters(cfg)
    expected = asdict(cfg)
    del expected["env"]["reset_history_on_episode_reset"]
    for section, fields in expected.items():
        for key, value in fields.items():
            assert params["Cfg"][section][key] == value
    data = params["Cfg"]
    for key in ("measure_heights", "measured_points_x", "measured_points_y"):
        assert data["terrain"][key] == getattr(ref.Cfg.terrain, key)
    assert data["obs_scales"]["height_measurements"] == ref.Cfg.obs_scales.height_measurements
    assert data["normalization"]["obs_scales"] == data["obs_scales"]


def test_history_setting_is_training_only():
    cfg = go1_cfg()
    original = deploy_parameters(cfg)
    cfg.env.reset_history_on_episode_reset = True
    exported = deploy_parameters(cfg)
    assert "reset_history_on_episode_reset" not in exported["Cfg"]["env"]
    assert exported == original


def test_numeric_overrides_are_plain():
    cfg = go1_cfg()
    cfg.domain_rand.gravity_range = np.array([-2, 2])
    cfg.init_state.default_joint_angles["FL_hip_joint"] = np.float32(0.25)
    cfg.control.stiffness["joint"] = torch.tensor(21.0)
    data = deploy_parameters(cfg)["Cfg"]
    _check_builtins(data)
    assert data["domain_rand"]["gravity_range"] == [-2, 2]
    assert data["init_state"]["default_joint_angles"]["FL_hip_joint"] == 0.25
    assert data["control"]["stiffness"]["joint"] == 21.0


def test_upstream_reader(tmp_path, monkeypatch):
    # Load the pinned modules without creating hardware connections or bytecode in the submodule.
    monkeypatch.setitem(sys.modules, "lcm", SimpleNamespace(LCM=Mock()))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "go1_gym_deploy.lcm_types.pd_tau_targets_lcmt",
                        SimpleNamespace(pd_tau_targets_lcmt=Mock()))
    envs = ref.WTW_ROOT / "go1_gym_deploy/envs"
    agent_cls = runpy.run_path(str(envs / "lcm_agent.py"))["LCMAgent"]
    wrapper_cls = runpy.run_path(str(envs / "history_wrapper.py"))["HistoryWrapper"]
    se = SimpleNamespace(
        joint_idxs=np.arange(12),
        get_gravity_vector=lambda: np.array([0.0, 0.0, -1.0]),
        get_dof_pos=lambda: np.zeros(12),
        get_dof_vel=lambda: np.zeros(12),
        get_body_linear_vel=lambda: np.zeros(3),
        get_body_angular_vel=lambda: np.zeros(3),
        get_contact_state=lambda: np.ones(4),
        **{f"get_camera_{view}": lambda: None for view in ("front", "bottom", "rear", "left", "right")},
    )
    profile = SimpleNamespace(get_command=lambda t, probe: (np.zeros(15), False))
    with write_deploy_parameters(tmp_path, go1_cfg()).open("rb") as stream:
        agent = agent_cls(pickle.load(stream)["Cfg"], se, profile)
    obs = agent.get_obs()
    assert obs.shape == (1, 70)
    wrapped = wrapper_cls(agent)
    assert wrapped.get_obs()["obs_history"].shape == (1, 2100)
    torch.testing.assert_close(wrapped.obs_history[:, -70:], obs)
    wrapped.reset()
    # Exercise publish_action and gait-clock settings through the fake LCM connection.
    result, _, _, _ = wrapped.step(torch.zeros(1, 12))
    assert result["obs_history"].shape == (1, 2100)


def test_atomic_write_failure(tmp_path, monkeypatch):
    path = write_deploy_parameters(tmp_path, go1_cfg())
    original = path.read_bytes()

    def fail(params, stream, protocol):
        stream.write(b"incomplete")
        raise OSError("interrupted")

    monkeypatch.setattr(pickle, "dump", fail)
    with pytest.raises(OSError, match="interrupted"):
        write_deploy_parameters(tmp_path, go1_cfg())
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_backfill(tmp_path):
    def invoke(*args):
        return subprocess.run([sys.executable, "-m", "wtw_isaaclab.learn.deploy_export", str(tmp_path), *args],
                              text=True, capture_output=True)

    info = tmp_path / "run_info.json"
    info.write_text(json.dumps({"robot": "go1"}))
    cfg = go1_cfg()
    cfg.control.action_scale = 0.15
    (tmp_path / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    result = invoke()
    assert result.returncode == 0, result.stderr
    path = tmp_path / "parameters.pkl"
    assert pickle.loads(path.read_bytes()) == deploy_parameters(cfg)

    path.write_bytes(b"existing")
    result = invoke()
    assert result.returncode != 0 and "--force" in result.stderr
    assert path.read_bytes() == b"existing"
    result = invoke("--force")
    assert result.returncode == 0, result.stderr
    assert pickle.loads(path.read_bytes()) == deploy_parameters(cfg)

    path.unlink()
    info.write_text(json.dumps({"robot": "mini_cheetah"}))
    result = invoke("--force")
    assert result.returncode != 0 and "mini_cheetah" in result.stderr
    assert not path.exists()
