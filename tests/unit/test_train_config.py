"""Training CLI configuration without launching the simulator."""

import argparse
import hashlib
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from scripts import train
from scripts.train import training_config
from wtw_isaaclab.config.wtw_cfg import go1_cfg, go2_cfg, mini_cheetah_cfg
from wtw_isaaclab.eval.config import GO2_ROOT, RELEASE, evaluation_cfg, load_wtw_params, run_robot


@pytest.mark.parametrize("parent_env,options,expected,changed", [
    (None, [], False, []),
    (None, ["--reset_history_on_episode_reset"], True, []),
    ({}, [], False, []),
    ({}, ["--reset_history_on_episode_reset"], True, ["env.reset_history_on_episode_reset"]),
    ({"reset_history_on_episode_reset": True}, [], True, []),
    ({"reset_history_on_episode_reset": True}, ["--no-reset_history_on_episode_reset"],
     False, ["env.reset_history_on_episode_reset"]),
])
def test_history_reset_config(tmp_path, monkeypatch, capsys, parent_env, options, expected, changed):
    argv = options
    if parent_env is not None:
        parent = tmp_path / "parent"
        parent.mkdir()
        (parent / "run_info.json").write_text(json.dumps({"robot": "go1"}))
        (parent / "wtw_cfg.yaml").write_text(yaml.safe_dump({"env": parent_env}))
        argv = ["--resume", str(parent), *options]
    args = train.training_parser().parse_args(argv)
    resolved = training_config(args)
    cfg, ignored, changed_keys = resolved
    assert cfg.env.reset_history_on_episode_reset is expected
    assert not ignored and changed_keys == changed
    lines = capsys.readouterr().out.splitlines()
    notice = ("DEVIATION from WTW: observation history is cleared at episode resets "
              "(env.reset_history_on_episode_reset)")
    assert lines.count(notice) == int(expected)
    if changed:
        assert f"Changed resume keys: {changed}" in lines

    monkeypatch.setattr(train, "code_identity_and_diff", lambda root: ({"git_commit": "abc"}, None))
    train._write_run_metadata(tmp_path, args, "WTW-Go1-v0", ["train.py", *argv], resolved)
    saved = yaml.safe_load((tmp_path / "wtw_cfg.yaml").read_text())
    assert saved["env"]["reset_history_on_episode_reset"] is expected
    assert json.loads((tmp_path / "run_info.json").read_text())["changed_keys"] == changed


def test_history_reset_option_overrides_wtw_params(tmp_path):
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump({"Cfg": {"env": {"reset_history_on_episode_reset": True}}}))
    parser = train.training_parser()
    argv = ["--wtw_params", str(params)]
    assert training_config(parser.parse_args(argv))[0].env.reset_history_on_episode_reset is True
    args = parser.parse_args([*argv, "--no-reset_history_on_episode_reset"])
    assert training_config(args)[0].env.reset_history_on_episode_reset is False


@pytest.mark.parametrize("robot,factory", [("go1", go1_cfg), ("mini_cheetah", mini_cheetah_cfg), ("go2", go2_cfg)])
def test_resume_config(tmp_path, capsys, robot, factory):
    parent = factory()
    parent.domain_rand.gravity_range = [-2., 2.]
    parent.env.num_envs = 512
    (tmp_path / "run_info.json").write_text(json.dumps({"robot": robot}))
    (tmp_path / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(parent)))
    args = argparse.Namespace(robot=None, resume=str(tmp_path), num_envs=None, wtw_params=None)
    cfg, ignored, changed = training_config(args)
    assert cfg == parent and args.robot == robot and args.num_envs == 512
    assert not ignored and not changed

    args.resume = str(tmp_path / "checkpoints/ac_weights_000400.pt")
    args.wtw_params = str(tmp_path / "parameters.pkl")
    params = {"Cfg": {"rewards": {"tracking_sigma": 1.}, "env": {"num_envs": 512}}}
    (tmp_path / "parameters.pkl").write_bytes(pickle.dumps(params))
    if robot == "mini_cheetah":
        with pytest.raises(ValueError, match="--wtw_params"):
            training_config(args)
        args.wtw_params = None
        args.num_envs = 256
        cfg, ignored, changed = training_config(args)
        assert changed == ["env.num_envs"] and changed[0] in capsys.readouterr().out
        assert cfg.env.num_envs == 256 and cfg.domain_rand.gravity_range == [-2., 2.]
    else:
        cfg, ignored, changed = training_config(args)
        assert changed == ["rewards.tracking_sigma"] and changed[0] in capsys.readouterr().out
        assert cfg.rewards.tracking_sigma == 1 and cfg.domain_rand.gravity_range == [-2., 2.]
    args.robot = "go1" if robot == "mini_cheetah" else "mini_cheetah"
    with pytest.raises(ValueError, match="parent robot"):
        training_config(args)


def test_legacy_resume(tmp_path, capsys):
    args = argparse.Namespace(robot=None, resume=str(RELEASE), num_envs=None, wtw_params=None)
    cfg, ignored, changed = training_config(args)
    assert args.robot == "go1" and cfg.domain_rand.gravity_range == [-2., 2.]
    assert ignored and not changed
    notice = capsys.readouterr().out.splitlines()
    assert len(notice) == 1 and str(RELEASE / "parameters.pkl") in notice[0]

    override = tmp_path / "override.pkl"
    override.write_bytes(pickle.dumps({"Cfg": {"rewards": {"tracking_sigma": 1.0}}}))
    args.resume = str(RELEASE / "checkpoints/ac_weights_last.pt")
    args.wtw_params = str(override)
    cfg, _, changed = training_config(args)
    assert cfg.domain_rand.gravity_range == [-2., 2.]
    assert cfg.rewards.tracking_sigma == 1.0 and changed == ["rewards.tracking_sigma"]


def test_legacy_resume_missing_parameters(tmp_path):
    args = argparse.Namespace(robot=None, resume=str(tmp_path), num_envs=None, wtw_params=None)
    with pytest.raises(ValueError, match="--wtw_params"):
        training_config(args)
    args.wtw_params = str(RELEASE / "parameters.pkl")
    cfg, _, _ = training_config(args)
    assert cfg.domain_rand.gravity_range == [-2., 2.]


def test_mini_cheetah_rejects_go1_settings(tmp_path):
    args = argparse.Namespace(robot="mini_cheetah", resume=None, num_envs=None,
                              wtw_params=str(RELEASE / "parameters.pkl"))
    with pytest.raises(ValueError, match="--wtw_params"):
        training_config(args)
    args.resume, args.wtw_params = str(RELEASE), None
    with pytest.raises(ValueError, match="mini_cheetah.*Go1"):
        training_config(args)

    # Even a local YAML can request the wrong controller. Infer the robot from the parent.
    (tmp_path / "run_info.json").write_text(json.dumps({"robot": "mini_cheetah"}))
    (tmp_path / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(go1_cfg())))
    args.resume, args.robot = str(tmp_path), None
    with pytest.raises(ValueError, match="mini_cheetah.*actuator_net"):
        training_config(args)


def test_go2_training_and_playback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "code_identity_and_diff", lambda root: ({"git_commit": "abc"}, None))
    argv = ["--robot", "go2"]
    args = train.training_parser().parse_args(argv)
    resolved = training_config(args)
    assert resolved == (go2_cfg(), [], [])
    assert args.num_envs == 4096
    task, run_dir = train.training_run(args)
    assert task == "WTW-Go2-v0"
    assert run_dir.is_relative_to(Path("runs/go2")) and run_dir.parent.name == "train"
    run_dir.mkdir(parents=True)
    train._write_run_metadata(run_dir, args, task, ["train.py", *argv], resolved)
    info = json.loads((run_dir / "run_info.json").read_text())
    assert info["robot"] == "go2" and info["task"] == task and info["num_envs"] == 4096
    assert not (run_dir / "parameters.pkl").exists()
    cfg, _ = evaluation_cfg(run_dir, run_robot(run_dir), 1, pretrained=False)
    assert cfg.env.num_envs == 1 and cfg.control == go2_cfg().control
    assert not cfg.domain_rand.randomize_gravity
    assert cfg.commands.resampling_time > cfg.env.episode_length_s


def test_go2_trusted_params(tmp_path):
    params = tmp_path / "override.pkl"
    params.write_bytes(pickle.dumps({"Cfg": {"rewards": {"tracking_sigma": 1.0}}}))
    args = train.training_parser().parse_args(["--robot", "go2", "--wtw_params", str(params), "--num_envs", "64"])
    cfg, ignored, changed = training_config(args)
    assert cfg.env.num_envs == 64 and cfg.rewards.tracking_sigma == 1.0
    assert cfg.control == go2_cfg().control
    assert not ignored and not changed


def test_go2_yaml_params(tmp_path):
    params = tmp_path / "release_params.yaml"
    params.write_text(yaml.safe_dump({
        "Cfg": {"init_state": {"pos": [0, 0, 0.42]}, "reward_scales": {"torques": -0.0002},
                "env": {"num_envs": 6800, "unused": 42}},
        "RunnerArgs": {"num_steps_per_env": 24},
    }))
    args = train.training_parser().parse_args(["--robot", "go2", "--wtw_params", str(params), "--num_envs", "64"])
    cfg, ignored, changed = training_config(args)
    assert cfg.init_state.pos == [0., 0., 0.42] and cfg.reward_scales.torques == -0.0002
    assert cfg.env.num_envs == 64 and cfg.control == go2_cfg().control
    assert ignored == ["env.unused"] and not changed


@pytest.mark.parametrize("value", [None, {"env": {}}, {"Cfg": []}])
def test_yaml_params_require_cfg(tmp_path, value):
    params = tmp_path / "params.yaml"
    params.write_text(yaml.safe_dump(value))
    args = train.training_parser().parse_args(["--wtw_params", str(params)])
    with pytest.raises(ValueError, match="top-level Cfg mapping"):
        training_config(args)


def test_refuse_raw_go2_params(tmp_path):
    # The target need not exist. Reject both names before opening any file.
    raw = GO2_ROOT / "untrusted.pkl"
    link = tmp_path / "linked.pkl"
    link.symlink_to(raw)
    for path in (raw, link):
        args = train.training_parser().parse_args(["--robot", "go2", "--wtw_params", str(path)])
        with pytest.raises(ValueError, match="scripts/import_go2_reference.py"):
            training_config(args)


@pytest.mark.parametrize("robot,diff", [("go1", b"binary diff\x00"), ("mini_cheetah", None), ("go2", None)])
def test_run_metadata(tmp_path, monkeypatch, robot, diff):
    args = argparse.Namespace(robot=robot, resume=None, num_envs=64, wtw_params=None, seed=1)
    resolved = training_config(args)
    code = dict(git_commit="abc", git_dirty=diff is not None, git_untracked={},
                git_diff_sha256=hashlib.sha256(diff).hexdigest() if diff is not None else None)
    monkeypatch.setattr(train, "code_identity_and_diff", lambda root: (code, diff))
    train._write_run_metadata(tmp_path, args, "task", ["train.py"], resolved)
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["git_commit"] == "abc" and info["code"] == code
    assert info["versions"] == train.package_versions()
    patch = tmp_path / "source.diff"
    if diff is not None:
        assert patch.read_bytes() == diff
    else:
        assert not patch.exists()
    assert yaml.safe_load((tmp_path / "wtw_cfg.yaml").read_text()) == asdict(resolved[0])
    params = tmp_path / "parameters.pkl"
    if robot == "go1":
        assert load_wtw_params(params)["env"]["num_envs"] == 64
    else:
        assert not params.exists()
