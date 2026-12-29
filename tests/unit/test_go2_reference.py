"""Import synthetic and real Go2 releases without running any upstream code."""

import hashlib
import json
import pickle
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts import check_curves
from scripts import import_go2_reference as importer
from scripts.train import training_config, training_parser
from wtw_isaaclab.config.wtw_cfg import go2_cfg
from wtw_isaaclab.eval.config import GO2_ROOT, evaluation_cfg, run_robot
from wtw_isaaclab.eval.curves import load_jsonl
from wtw_isaaclab.eval.final_policy import load_distribution, validate_distribution
from wtw_isaaclab.eval.policy import checkpoint_iteration, jit_matches_weights
from wtw_isaaclab.eval.static_pickle import UnsafePickleError
from wtw_isaaclab.learn.actor_critic import ActorCritic
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg
from wtw_isaaclab.learn.logger import load_pkl_stream

OUTPUTS = {
    "release_params.yaml", "wtw_cfg.yaml", "parameters.yaml", "metrics.jsonl", "curriculum/distribution.pkl",
    "checkpoints/ac_weights_019999.pt", "checkpoints/ac_weights_last.pt",
    "checkpoints/ac_weights_019999.json", "checkpoints/ac_weights_last.json",
    "checkpoints/body_latest.jit", "checkpoints/adaptation_module_latest.jit",
}


def _hashes(root, names):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def _dump(path, records):
    with path.open("wb") as stream:
        for record in records:
            pickle.dump(record, stream, protocol=4)


@pytest.fixture
def release(tmp_path):
    source = tmp_path / "release"
    (source / "checkpoints").mkdir(parents=True)
    (source / "curriculum").mkdir()
    ac = ACCfg(actor_hidden_dims=[4], critic_hidden_dims=[4], adaptation_module_branch_hidden_dims=[2])
    learner = dict(AC_Args=asdict(ac), PPO_Args=asdict(PPOCfg(gamma=0.98)), RunnerArgs=asdict(RunnerCfg()))
    cfg = dict(env=dict(num_envs=32), init_state=dict(pos=np.array([0., 0., 0.4])),
               terrain=dict(terrain_origins=torch.zeros(2, 3), level=1))
    _dump(source / "parameters.pkl", [dict(Cfg=cfg, **learner), {"job": "irrelevant"}])
    rows = [dict(iterations=i, loss=np.float32(0.5)) for i in (0, 100, 19_990)]
    _dump(source / "metrics.pkl", rows)
    grids = [dict(iteration=i, distribution=dict(weights_trot=np.array([0., i / 500.]),
                                                grid_trot=np.arange(4., dtype=np.float64).reshape(2, 2)))
             for i in (0, 500)]
    _dump(source / "curriculum/distribution.pkl", grids)
    state = ActorCritic(70, 2, 2100, 12, ac).state_dict()
    torch.save(state, source / "checkpoints/ac_weights_last.pt")
    # JIT files from the source are neither inputs nor usable checkpoints.
    for name in ("body", "adaptation_module"):
        (source / f"checkpoints/{name}_latest.jit").write_bytes(b"unused")
    return source, learner, rows, grids, state


def test_convert_release(tmp_path, release, capsys):
    source, learner, rows, grids, state = release
    run = tmp_path / "converted"
    importer.convert(source, run)
    assert set(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file()) == OUTPUTS | {"run_info.json"}
    info = json.loads((run / "run_info.json").read_text())
    assert run_robot(run) == "go2" and info["task"] == "WTW-Go2-v0"
    assert info["seed"] is None and info["num_envs"] == 32
    assert "git_commit" in info["code"] and info["versions"]["python"]
    assert info["ignored_keys"] == ["terrain.level"]
    assert info["changed_keys"] == ["env.num_envs", "init_state.pos"]
    assert ", ".join(info["changed_keys"]) in capsys.readouterr().out
    ref = info["reference"]
    assert ref["repo"] == "walk-these-ways-go2" and ref["run"] == source.name
    assert ref["final_iteration"] == 19_999 and ref["dropped"] == ["Cfg.terrain.terrain_origins"]
    inputs = ["parameters.pkl", "metrics.pkl", "curriculum/distribution.pkl", "checkpoints/ac_weights_last.pt"]
    assert ref["inputs"] == _hashes(source, inputs)
    assert ref["outputs"] == _hashes(run, OUTPUTS)

    cfg = go2_cfg()
    cfg.env.num_envs = 32
    cfg.init_state.pos[2] = 0.4
    raw = dict(env=dict(num_envs=32), init_state=dict(pos=[0., 0., 0.4]), terrain=dict(level=1))
    assert yaml.safe_load((run / "release_params.yaml").read_text()) == dict(Cfg=raw, **learner)
    assert yaml.safe_load((run / "wtw_cfg.yaml").read_text()) == asdict(cfg)
    assert yaml.safe_load((run / "parameters.yaml").read_text()) == learner
    assert load_jsonl(run / "metrics.jsonl") == rows
    records = load_pkl_stream(run / "curriculum/distribution.pkl")
    for actual, expected in zip(records, grids, strict=True):
        assert type(actual) is dict and actual["iteration"] == expected["iteration"]
        assert actual["distribution"].keys() == expected["distribution"].keys()
        for key, array in actual["distribution"].items():
            np.testing.assert_array_equal(array, expected["distribution"][key], strict=True)
    assert load_distribution(run)["iteration"] == 500
    folder = run / "checkpoints"
    assert checkpoint_iteration(folder) == 19_999
    assert jit_matches_weights(run, folder)
    assert (folder / "ac_weights_last.pt").read_bytes() == (folder / "ac_weights_019999.pt").read_bytes()
    for suffix in ("last", "019999"):
        counters = json.loads((folder / f"ac_weights_{suffix}.json").read_text())
        assert counters == dict(iteration=19_999, timesteps=20_000 * 32 * 24)
    copied = torch.load(folder / "ac_weights_last.pt", map_location="cpu", weights_only=True)
    assert copied.keys() == state.keys() and all(torch.equal(copied[k], v) for k, v in state.items())

    with pytest.raises(FileExistsError, match="--force"):
        importer.convert(source, run)
    (run / "stale").touch()
    importer.convert(source, run, force=True)
    assert not (run / "stale").exists()


def test_bad_parameters_do_not_publish(tmp_path, release):
    source = release[0]
    (source / "parameters.pkl").write_bytes(b"cbuiltins\neval\n.")
    run = tmp_path / "converted"
    with pytest.raises(UnsafePickleError, match="builtins.eval"):
        importer.convert(source, run)
    assert list(tmp_path.iterdir()) == [source]
    run.mkdir()
    (run / "original").touch()
    with pytest.raises(UnsafePickleError):
        importer.convert(source, run, force=True)
    assert (run / "original").exists()


def test_force_restores_previous_run_if_rename_fails(tmp_path, release, monkeypatch):
    run = tmp_path / "converted"
    run.mkdir()
    (run / "original").touch()
    rename = Path.rename

    def fail_publish(path, target):
        if target == run and (path / "run_info.json").exists():
            raise OSError("publication failed")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="publication failed"):
        importer.convert(release[0], run, force=True)
    assert list(run.iterdir()) == [run / "original"]
    assert set(tmp_path.iterdir()) == {run, release[0]}


@pytest.mark.parametrize("last,loss", [(19_980, 0.5), (19_990, float("nan")), (19_990, float("inf"))])
def test_bad_log_does_not_publish(tmp_path, release, last, loss):
    source = release[0]
    _dump(source / "metrics.pkl", [dict(iterations=last, loss=loss)])
    with pytest.raises(ValueError):
        importer.convert(source, tmp_path / "converted")
    assert list(tmp_path.iterdir()) == [source]


def test_incompatible_model_does_not_publish(tmp_path, release):
    source, _, _, _, state = release
    del state["std"]
    torch.save(state, source / "checkpoints/ac_weights_last.pt")
    with pytest.raises(RuntimeError, match="std"):
        importer.convert(source, tmp_path / "converted")
    assert list(tmp_path.iterdir()) == [source]


def test_real_release(tmp_path, monkeypatch):
    if not all((importer.RELEASE / name).is_file() for name in importer.INPUTS):
        pytest.skip("Go2 release files are absent")
    # Even under ordinary pytest, only the isolated subprocess reads upstream data.
    run = tmp_path / "converted"
    result = subprocess.run([sys.executable, "-I", importer.__file__, "--dest", run],
                            check=True, text=True, stdout=subprocess.PIPE)
    print(result.stdout, end="")
    info = json.loads((run / "run_info.json").read_text())
    expected = ["control.damping", "control.stiffness", "env.num_envs", "init_state.pos", "reward_scales.torques"]
    assert info["changed_keys"] == expected and ", ".join(expected) in result.stdout
    ref = info["reference"]
    assert ref["commit"].startswith("d003207") and ref["run"] == str(importer.RELEASE.relative_to(GO2_ROOT))
    assert ref["dropped"] == ["Cfg.terrain.terrain_origins"]
    assert set(ref["inputs"]) == set(importer.INPUTS) and ref["outputs"] == _hashes(run, OUTPUTS)
    assert info["num_envs"] == 6_800 and run_robot(run) == "go2"
    cfg, _ = evaluation_cfg(run, "go2", 256, pretrained=False)
    assert cfg.env.num_envs == 256 and cfg.init_state.pos[2] == 0.42 and cfg.reward_scales.torques == -0.0002
    args = training_parser().parse_args(["--robot", "go2", "--num_envs", "6800",
                                         "--wtw_params", str(run / "release_params.yaml")])
    training, ignored, _ = training_config(args)
    assert asdict(training) == yaml.safe_load((run / "wtw_cfg.yaml").read_text())
    assert ignored == info["ignored_keys"]
    records = load_pkl_stream(run / "curriculum/distribution.pkl")
    assert len(records) == 40 and records[-1]["iteration"] == 19_500
    validate_distribution(training, load_distribution(run))
    checkpoints = run / "checkpoints"
    iteration = checkpoint_iteration(checkpoints)
    assert iteration == 19_999 and jit_matches_weights(run, checkpoints)
    assert json.loads((checkpoints / "ac_weights_last.json").read_text()) == {
        "iteration": 19_999, "timesteps": 3_264_000_000,
    }
    rows = load_jsonl(run / "metrics.jsonl")
    assert len(rows) == 2_000 and rows[-1]["iterations"] == 19_990
    report = tmp_path / "curves.json"
    monkeypatch.setattr(sys, "argv", ["check_curves.py", "--robot", "go2", "--run_dir", str(run),
                                      "--reference", str(run / "metrics.jsonl"), "--out", str(report), "--strict"])
    check_curves.main()
    scored = json.loads(report.read_text())
    assert scored["overall_status"] == "pass" and len(scored["checks"]) == 16
