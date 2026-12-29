"""CPU checks for WTW evaluation and first-episode masking."""

import hashlib
import json
import math
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import yaml

from test_vec_env import FakeEnv
from wtw_isaaclab.config.scene import apply_scene_settings
from wtw_isaaclab.config.wtw_cfg import go1_cfg, go2_cfg, mini_cheetah_cfg
from wtw_isaaclab.envs import rewards
from wtw_isaaclab.envs.commands import _DIMENSIONS
from wtw_isaaclab.eval.acceptance import CHECKS, SUITES, evaluate_checks, overall_pass
from wtw_isaaclab.eval.commands import INDEX, standard_command
from wtw_isaaclab.eval.config import (
    GO2_ROOT, RELEASE, check_checkpoint_source, evaluation_cfg, parse_seeds, run_robot, validate_eval_args,
    validate_eval_cfg,
)
from wtw_isaaclab.eval.disturbance import gravity_trace, unique_draws
from wtw_isaaclab.eval.metrics import EpisodeMetrics
from wtw_isaaclab.eval.policy import (
    CheckpointPolicy, available_iterations, checkpoint_iteration, checkpoint_path, jit_matches_weights, load_jit_policy,
)
from wtw_isaaclab.eval.report import CRITERIA_VERSION, provenance
from wtw_isaaclab.eval.rollout import _rollout, run_fixed_command, run_gait
from wtw_isaaclab.learn.actor_critic import ActorCritic
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg
from wtw_isaaclab.learn.runner import Runner
from wtw_isaaclab.learn.vec_env import WtwVecEnv


def test_released():
    cfg, meta = evaluation_cfg(RELEASE, "go1", 8)
    assert cfg.env.num_envs == 8 and not cfg.domain_rand.randomize_gravity
    assert meta["ignored_keys"] and cfg.resampling_steps > cfg.max_episode_length
    assert "sim.physx" not in meta["overrides"]
    policy = load_jit_policy(RELEASE / "checkpoints", "cpu")
    info = {}
    actions = policy({"obs_history": torch.randn(8, 2100)}, info)
    assert actions.shape == (8, 12) and actions.isfinite().all()
    assert info["latent"] is policy.latent
    assert policy.latent.shape == (8, 2) and policy.latent.isfinite().all()


def test_export(tmp_path):
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    ppo = PPOCfg(num_learning_epochs=1, num_mini_batches=1)
    runner = Runner(WtwVecEnv(FakeEnv()), tmp_path, ac, ppo, RunnerCfg(num_steps_per_env=3, log_freq=1))
    try:
        runner.learn(1)
        obs = {"obs_history": torch.randn(4, 2100)}
        policy = load_jit_policy(tmp_path / "checkpoints", "cpu")
        torch.testing.assert_close(policy(obs), runner.get_inference_policy()(obs))
    finally:
        runner.logger.close()


def test_yaml_play(tmp_path):
    original = mini_cheetah_cfg()
    original.env.send_timeouts = False
    original.commands.aux_reward_coef_range = [0., 0.2]
    (tmp_path / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(original)))
    cfg, meta = evaluation_cfg(tmp_path, "mini_cheetah", 5, pretrained=False)
    assert not meta["ignored_keys"] and cfg.control.control_type == "P"
    assert cfg.env.send_timeouts
    assert meta["overrides"]["env.send_timeouts"] == {"from": False, "to": True}
    assert json.loads(json.dumps(meta)) == meta
    assert standard_command("trot", 1, cfg=cfg)[-1].item() == pytest.approx(0.1)


def test_go2_reference_eval(tmp_path):
    (tmp_path / "run_info.json").write_text(json.dumps({"robot": "go2", "reference": {"run": "converted"}}))
    path = tmp_path / "wtw_cfg.yaml"
    path.write_text(yaml.safe_dump({"env": {"num_envs": 6800}, "init_state": {"pos": [0., 0., 0.42]}}))
    robot = run_robot(tmp_path)
    cfg, meta = evaluation_cfg(tmp_path, robot, 256, pretrained=False)
    assert cfg.control == go2_cfg().control and cfg.init_state.pos[2] == 0.42
    assert meta["config_path"] == str(path) and meta["overrides"]["env.num_envs"] == {"from": 6800, "to": 256}
    assert not cfg.domain_rand.randomize_gravity and cfg.resampling_steps > cfg.max_episode_length
    args = SimpleNamespace(final=False, dr="off", episode_s=20., num_envs=256, suites=None,
                           distribution=None, distribution_iteration=None)
    assert validate_eval_args(args, robot, cfg, pretrained=False) == list(SUITES["go1"])
    args.final = True
    assert validate_eval_args(args, robot, cfg, pretrained=False) == []
    final_cfg, _ = evaluation_cfg(tmp_path, robot, 256, 12., pretrained=False, final=True)
    assert final_cfg.env.episode_length_s == 12. and final_cfg.control == go2_cfg().control
    with pytest.raises(ValueError, match="Go1-only"):
        evaluation_cfg(tmp_path, robot, 256, pretrained=True)


def _evaluate_cli(monkeypatch, *options):
    from scripts import evaluate

    monkeypatch.setattr(evaluate, "simulation", lambda *args: pytest.fail("Unexpected simulator launch"))
    monkeypatch.setattr(sys, "argv", ["evaluate.py", *map(str, options)])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    return exc.value.code


def test_evaluate_help(monkeypatch, capsys):
    assert _evaluate_cli(monkeypatch, "--help") == 0
    help_text = capsys.readouterr().out
    assert "--reference_report" in help_text and "--checkpoint ITERATION" in help_text


@pytest.mark.parametrize("info,options,error", [
    ({"robot": "go2"}, ["--reference_report"], "--reference_report"),
    ({"robot": "go1"}, ["--final", "--reference_report"], "--reference_report"),
    ({"robot": "go2", "reference": {"run": "converted"}}, ["--final", "--reference_report"], "--reference_report"),
    ({"robot": "mini_cheetah"}, ["--final"], "--final"),
])
def test_invalid_final_options(tmp_path, monkeypatch, capsys, info, options, error):
    (tmp_path / "run_info.json").write_text(json.dumps(info))
    (tmp_path / "wtw_cfg.yaml").write_text("{}")
    if "--reference_report" in options:
        path = tmp_path / "reference.json"
        path.write_text("{}")
        options = [*options, path]
    assert _evaluate_cli(monkeypatch, "--run_dir", tmp_path, *options) == 2
    assert error in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize("alias", ["same", "parent", "symlink", "hardlink"])
def test_reference_report_protected(tmp_path, monkeypatch, capsys, alias):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_info.json").write_text(json.dumps({"robot": "go2"}))
    (run / "wtw_cfg.yaml").write_text("{}")
    source = tmp_path / "reference.json"
    source.write_text("{}")
    out = tmp_path / "out.json"
    if alias == "same":
        out = source
    elif alias == "parent":
        out = tmp_path / "missing" / ".." / source.name
    elif alias == "symlink":
        out.symlink_to(source)
    else:
        out.hardlink_to(source)
    assert _evaluate_cli(monkeypatch, "--run_dir", run, "--final", "--reference_report", source, "--out", out) == 2
    assert "--out" in capsys.readouterr().err.splitlines()[-1]
    assert source.read_text() == "{}"


@pytest.mark.parametrize("content", [
    [], {"protocol": None}, {"checks": None}, {"checks": [{"value": 1}]},
    {"checks": [{"suite": "table4_trot", "metric": "survival", "value": "n/a"}]},
])
def test_malformed_reference_before_launch(tmp_path, monkeypatch, capsys, content):
    (tmp_path / "run_info.json").write_text(json.dumps({"robot": "go2"}))
    (tmp_path / "wtw_cfg.yaml").write_text("{}")
    source = tmp_path / "reference.json"
    source.write_text(json.dumps(content))
    assert _evaluate_cli(monkeypatch, "--run_dir", tmp_path, "--final", "--reference_report", source) == 2
    assert "--reference_report" in capsys.readouterr().err.splitlines()[-1]


def test_refuse_fork_policy_sources(tmp_path):
    for name in ("parameters.pkl", "body_latest.jit"):
        (tmp_path / name).symlink_to(GO2_ROOT / name)
    with pytest.raises(ValueError, match="scripts/import_go2_reference.py"):
        evaluation_cfg(tmp_path, "go1", 1)
    with pytest.raises(ValueError, match="scripts/import_go2_reference.py"):
        check_checkpoint_source(tmp_path)


@pytest.mark.parametrize("gait,theta", [
    ("pronking", [0, 0, 0]), ("trotting", [0.5, 0, 0]),
    ("bounding", [0, 0.5, 0]), ("pacing", [0, 0, 0.5]),
])
def test_commands(gait, theta):
    assert INDEX == {dim[0]: i for i, dim in enumerate(_DIMENSIONS)}
    assert standard_command(gait, 1).tolist() == pytest.approx(
        [1, 0, 0, 0, 3, *theta, 0.5, 0.08, 0, 0, 0.25, 0.4, 0.005])


def state():
    return SimpleNamespace(num_envs=2, wtw=go1_cfg(), dt=1., commands=torch.zeros(2, 15),
                           base_lin_vel=torch.zeros(2, 3), base_ang_vel=torch.zeros(2, 3),
                           contact_forces=torch.zeros(2, 5, 3), feet_indices=[1, 2, 3, 4],
                           foot_velocities=torch.zeros(2, 4, 3), desired_contact_states=torch.zeros(2, 4))


@pytest.mark.parametrize("sigma,yaw", [(0.25, 0.25), (1., 0.5)])
def test_tracking(sigma, yaw):
    env = state()
    env.wtw.rewards.tracking_sigma = sigma
    env.wtw.rewards.tracking_sigma_yaw = yaw
    mask = torch.zeros(2, dtype=torch.bool)
    metrics = EpisodeMetrics(2, 1, settle_s=0)
    metrics.update(env, mask, mask)
    result = metrics.summary()
    assert all(result[k] == 1 for k in ("r_vxy", "r_wz", "r_cf", "r_cv", "contact_agreement", "survival"))
    env.base_lin_vel[:, 0] = 0.5
    env.base_ang_vel[:, 2] = -1
    env.contact_forces[:, 1:, 2] = torch.tensor([1., 2., 0., 4.])
    env.desired_contact_states[:] = torch.tensor([0.5, 1., 1., 0.])
    env.foot_velocities.fill_(1)
    metrics = EpisodeMetrics(2, 1, settle_s=0)
    metrics.update(env, mask, mask)
    result = metrics.summary()
    assert result["r_vxy"] == pytest.approx(math.exp(-1))
    assert result["r_wz"] == pytest.approx(math.exp(-4))
    assert result["contact_agreement"] == 0.5
    assert result["vx_err"] == 0.5
    for name, fn in (("r_cf", rewards._reward_tracking_contacts_shaped_force),
                     ("r_cv", rewards._reward_tracking_contacts_shaped_vel)):
        assert result[name] == pytest.approx(1 + fn(env, env.wtw).mean().item())


def test_endings_and_settle():
    env = state()
    metrics = EpisodeMetrics(2, 1, settle_s=2)
    none = torch.tensor([False, False])
    metrics.update(env, none, none)
    assert metrics.summary()["mean_vx"] is None
    env.base_lin_vel[:, 0] = torch.tensor([float("nan"), 2.])
    metrics.update(env, torch.tensor([True, False]), none)
    metrics.update(env, none, none)
    env.base_lin_vel.fill_(99.)
    timeout = torch.tensor([False, True])
    metrics.update(env, timeout, timeout)
    metrics.update(env, ~none, none)
    result = metrics.summary()
    assert result["counted_envs"] == 2 and result["settled_envs"] == 1
    assert result["survival"] == 0.5 and result["steps"] == 5
    assert result["mean_vx"] == result["vx_err"] == 2
    assert result["r_vxy"] == pytest.approx((1 + (1 + 2 * math.exp(-16)) / 3) / 2)


@pytest.mark.parametrize("robot,total", [("go1", 23), ("mini_cheetah", 10), ("go2", 23)])
def test_checks(robot, total):
    results = {suite: {} for suite in SUITES[robot]}
    for suite, key, _, threshold, _ in CHECKS[robot]:
        results[suite][key] = threshold
    rows = evaluate_checks(results, robot)
    assert len(rows) == total and overall_pass(rows)
    for row in rows:
        results[row["suite"]][row["metric"]] += 1e-6 if row["op"] == "<=" else -1e-6
    assert not any(row["pass"] for row in evaluate_checks(results, robot))


def test_fixed_command():
    env = state()
    command = standard_command("trot", 1)
    seen = []
    env.reset = lambda: {}

    def policy(obs):
        assert torch.is_inference_mode_enabled()
        return torch.zeros(2, 12)

    def step(actions):
        seen.append(env.commands.clone())
        env.commands.zero_()
        done = torch.zeros(2, dtype=torch.bool)
        done[0] = True
        return {}, None, done, {"time_outs_live": done, "time_outs": ~done}

    env.step = step
    result = run_fixed_command(env, policy, command, 4, 0)
    assert result["steps"] == 4 and result["survival"] == 1
    torch.testing.assert_close(torch.stack(seen), command.expand(4, 2, 15))


def test_empty_windows_fail_checks():
    metrics = EpisodeMetrics(2, 1)
    metrics.update(state(), torch.ones(2, dtype=torch.bool), torch.tensor([True, False]))
    result = metrics.summary()
    assert result["survival"] == 0.5 and result["counted_envs"] == 0
    assert all(result[name] is None for name in EpisodeMetrics.names)
    assert not overall_pass(evaluate_checks({"trot_2": result}))


def test_speed_sweep(monkeypatch):
    from wtw_isaaclab.eval import rollout

    def measured(env, policy, command, steps, settle_s):
        speed = command[INDEX["x_vel"]].item()
        assert command[INDEX["gait_frequency"]] == 4
        return dict(survival=0.95 if speed <= 3 else 0.94, mean_vx=0.8 * speed if speed != 3 else 0.)

    monkeypatch.setattr(rollout, "run_fixed_command", measured)
    result = rollout.max_trot_speed(state(), None)
    assert len(result["sweep"]) == 6 and result["max_trot_speed"] == 2.5
    assert rollout.max_trot_speed(state(), None, speeds=(3., 3.5))["max_trot_speed"] is None


def test_policy_hashes_survive_replacement(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("adaptation_module_latest.jit", "body_latest.jit")]
    expected = {}
    for path in paths:
        data = (RELEASE / "checkpoints" / path.name).read_bytes()
        path.write_bytes(data)
        expected[path.name] = hashlib.sha256(data).hexdigest()
    read = type(tmp_path).read_bytes

    def replace_after_read(path):
        data = read(path)
        if path in paths:
            path.write_bytes(b"replacement")
        return data

    monkeypatch.setattr(type(tmp_path), "read_bytes", replace_after_read)
    policy = load_jit_policy(tmp_path, "cpu")
    assert policy({"obs_history": torch.zeros(1, 2100)}).isfinite().all()
    assert provenance(tmp_path, tmp_path, [], 0.02, 1, {}, policy)["sha256"] == expected


@pytest.mark.parametrize("code", [
    dict(git_commit="abc", git_dirty=True, git_diff_sha256="def", git_untracked={}),
    dict(git_commit=None, git_dirty=None, git_diff_sha256=None, git_untracked=None),
])
def test_report_code_identity(tmp_path, monkeypatch, code):
    from wtw_isaaclab.eval import report

    monkeypatch.setattr(report, "code_identity", lambda root: code)
    meta = provenance(tmp_path, tmp_path / "checkpoints", [], 0.02, 1, {}, SimpleNamespace(sha256={}))
    assert meta["code"] == code
    assert meta["git_commit"] == code["git_commit"]
    assert meta["versions"] == report.package_versions()


def test_acceptance_spec():
    # ACCEPTANCE_METRICS §§2, 5 and 7.2, with the default auxiliary command midpoint.
    phases = {"pronk": (0, 0, 0), "trot": (.5, 0, 0), "bound": (0, .5, 0), "pace": (0, 0, .5)}

    def vector(gait, speed, yaw=0):
        return torch.tensor([speed, 0, yaw, 0, 3, *phases[gait], .5, .08, 0, 0, .25, .4, .005])

    go1 = {"trot_2": vector("trot", 2), "trot_yaw": vector("trot", .5, 1)}
    mini = {"trot_1": vector("trot", 1)}
    go1_checks = {("trot_1", "vx_err", "<=", .15), ("trot_2", "vx_err", "<=", .30),
                  ("trot_yaw", "r_wz", ">=", .60)}
    mini_checks = {("trot_1", "r_vxy", ">=", .80), ("trot_1", "survival", ">=", .95)}
    for gait in phases:
        go1[gait + "_1"] = vector(gait, 1)
        mini[gait + "_0.5"] = vector(gait, .5)
        for metric, limit in (("survival", .98), ("r_vxy", .85 if gait == "trot" else .75),
                              ("r_cf", .92), ("r_cv", .90), ("contact_agreement", .85)):
            go1_checks.add((gait + "_1", metric, ">=", limit))
        mini_checks.add((gait + "_0.5", "r_cf", ">=", .90))
        mini_checks.add((gait + "_0.5", "r_cv", ">=", .88))

    for robot, cfg, commands, checks in (("go1", go1_cfg(), go1, go1_checks),
                                         ("go2", go2_cfg(), go1, go1_checks),
                                         ("mini_cheetah", mini_cheetah_cfg(), mini, mini_checks)):
        assert SUITES[robot].keys() == commands.keys()
        for name, expected in commands.items():
            assert torch.equal(standard_command(**SUITES[robot][name], cfg=cfg), expected)
        assert {row[:4] for row in CHECKS[robot]} == checks
    assert SUITES["go2"] == SUITES["go1"]
    assert CHECKS["go2"] == [(*row[:-1], "§7.2 (= §2)") for row in CHECKS["go1"]]


def test_checkpoint_iteration(tmp_path):
    last = tmp_path / "ac_weights_last.pt"
    assert checkpoint_iteration(tmp_path) is None
    last.write_bytes(b"trained")
    (tmp_path / "ac_weights_025000.pt").write_bytes(b"another")  # Same size, different bytes.
    (tmp_path / "ac_weights_026000.pt").write_bytes(b"larger file")
    assert checkpoint_iteration(tmp_path) is None
    (tmp_path / "ac_weights_024999.pt").write_bytes(last.read_bytes())
    assert checkpoint_iteration(tmp_path) == 24999

    sidecar = last.with_suffix(".json")
    sidecar.write_text(json.dumps({"iteration": 24999, "timesteps": 500000}))
    assert checkpoint_iteration(tmp_path) == 24999
    sidecar.write_text(json.dumps({"iteration": 25000}))
    assert checkpoint_iteration(tmp_path) is None
    sidecar.write_text("{}")
    assert checkpoint_iteration(tmp_path) is None


def test_numbered_checkpoint_selection(tmp_path):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for name in ("000400.pt", "000000.pt", "last.pt", "000800.json", "000800.pt-tmp"):
        (folder / f"ac_weights_{name}").touch()
    assert available_iterations(tmp_path) == [0, 400]
    assert checkpoint_path(tmp_path, 0) == folder / "ac_weights_000000.pt"
    with pytest.raises(FileNotFoundError, match="ac_weights_000800.pt.*Available iterations: 0, 400"):
        CheckpointPolicy(tmp_path, 800)


def _export(folder, model):
    torch.jit.script(model.adaptation_module).save(str(folder / "adaptation_module_latest.jit"))
    torch.jit.script(model.actor_body).save(str(folder / "body_latest.jit"))


@pytest.fixture
def tiny_run(tmp_path):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[5], adaptation_module_branch_hidden_dims=[6],
               activation="tanh")
    env = dict(num_observations=4, num_observation_history=3, num_privileged_obs=2, num_actions=3)
    params, config = tmp_path / "parameters.yaml", tmp_path / "wtw_cfg.yaml"
    params.write_text(yaml.safe_dump({"AC_Args": asdict(ac)}))
    config.write_text(yaml.safe_dump({"env": env}))

    model = ActorCritic(4, 2, 12, 3, ac)
    with torch.no_grad():
        model.std.copy_(torch.tensor([0.125, 0.25, 0.5]))
    torch.save(model.state_dict(), folder / "ac_weights_last.pt")
    _export(folder, model)
    return model, ac


def test_jit_matches_weights(tmp_path, tiny_run):
    model, ac = tiny_run
    folder = tmp_path / "checkpoints"
    rng = torch.get_rng_state()
    assert jit_matches_weights(tmp_path, folder)
    assert torch.equal(torch.get_rng_state(), rng)
    for path in [tmp_path / "parameters.yaml", tmp_path / "wtw_cfg.yaml", *folder.iterdir()]:
        missing = path.rename(path.with_suffix(".missing"))
        assert not jit_matches_weights(tmp_path, folder)
        missing.rename(path)

    verified = load_jit_policy(folder, "cpu")
    assert jit_matches_weights(tmp_path, folder, policy=verified)
    _export(folder, ActorCritic(4, 2, 12, 3, ac))
    assert not jit_matches_weights(tmp_path, folder)
    history = torch.randn(3, 12)
    torch.testing.assert_close(verified.to("cpu")({"obs_history": history}), model.act_student(history))


def test_checkpoint_policy(tmp_path, tiny_run):
    model, _ = tiny_run
    folder = tmp_path / "checkpoints"
    data = (folder / "ac_weights_last.pt").read_bytes()
    path = folder / "ac_weights_000400.pt"
    path.write_bytes(data)
    assert checkpoint_iteration(folder) == 400
    obs = {"obs_history": torch.randn(16, 12, generator=torch.Generator().manual_seed(1))}
    rng = torch.get_rng_state()
    jit = load_jit_policy(folder, "cpu")
    policy = CheckpointPolicy(tmp_path, 400)
    original = policy.model_sha256(), jit.model_sha256()
    info = {}
    means = policy.to("cpu")(obs, info)
    torch.testing.assert_close(means, jit(obs))
    torch.testing.assert_close(info["latent"], jit.latent)
    assert info["latent"] is policy.latent
    assert policy.sha256 == {path.name: hashlib.sha256(data).hexdigest()}

    sampled = CheckpointPolicy(tmp_path, 400, generator=torch.Generator().manual_seed(9))
    replay = CheckpointPolicy(tmp_path, 400, generator=torch.Generator().manual_seed(9))
    noise_rng = torch.Generator().manual_seed(9)
    for _ in range(2):
        actions = sampled(obs)
        assert not torch.equal(actions, means)
        assert torch.equal(actions, replay(obs))
        torch.testing.assert_close(sampled.action_mean, means)
        torch.testing.assert_close(actions, means + model.std * torch.randn(means.shape, generator=noise_rng))
    assert torch.equal(torch.get_rng_state(), rng)
    assert original == (sampled.model_sha256(), jit.model_sha256())
    sampled.model.std.zero_()
    assert sampled.model_sha256() != original[0]


def test_eval_gait_requirements():
    cfg = go1_cfg()
    validate_eval_cfg(cfg, final=True)
    cfg.commands.pacing_offset = True
    for final in (False, True):
        with pytest.raises(ValueError, match="commands.pacing_offset"):
            validate_eval_cfg(cfg, final=final)
    cfg.commands.pacing_offset = False
    cfg.commands.gaitwise_curricula = False
    validate_eval_cfg(cfg, final=False)
    with pytest.raises(ValueError, match="commands.gaitwise_curricula"):
        validate_eval_cfg(cfg, final=True)


def test_episode_duration_guard():
    cfg = go1_cfg()
    cfg.env.episode_length_s = 10.
    args = SimpleNamespace(final=False, dr="off", episode_s=10., num_envs=2, suites="trot_1",
                           distribution=None, distribution_iteration=None)
    assert validate_eval_args(args, "go1", cfg, pretrained=False) == ["trot_1"]
    args.episode_s = 10.01
    with pytest.raises(ValueError, match="env.episode_length_s"):
        validate_eval_args(args, "go1", cfg, pretrained=False)
    args.final, args.suites = True, None
    assert validate_eval_args(args, "go1", cfg, pretrained=False) == []
    args.episode_s = 0.
    with pytest.raises(ValueError, match="policy step"):
        validate_eval_args(args, "go1", cfg, pretrained=False)


def test_seeds():
    assert parse_seeds(None, final=False, dr="off") == [1]
    assert parse_seeds(None, final=True, dr="off") == [1]
    assert parse_seeds(None, final=True, dr="train") == [1, 2, 3]
    assert parse_seeds("3, 42", final=True, dr="train") == [3, 42]
    for spec in ("", "1,", "-1", "0", "1,1", "1.2", "a"):
        with pytest.raises(ValueError, match="--seeds"):
            parse_seeds(spec, final=True, dr="train")


def test_gravity_trace():
    cfg = go1_cfg()
    cfg.domain_rand.gravity_range = [-2.0, 1.5]
    before = torch.get_rng_state()
    trace = gravity_trace(cfg, 1000, 7)
    assert trace.shape == (1000, 3) and trace.device.type == "cpu"
    assert torch.equal(trace, gravity_trace(cfg, 1000, 7))
    assert not torch.equal(trace, gravity_trace(cfg, 1000, 8))
    assert torch.equal(before, torch.get_rng_state())
    assert ((trace >= -2.) & (trace <= 1.5)).all()
    draws = unique_draws(trace)
    assert len(draws) == 3 and draws == trace[[0, 401, 802]].tolist()
    for start in (0, 401, 802):
        assert (trace[start:start + 397] == trace[start]).all()
        assert not trace[start + 397:start + 401].any()
    assert unique_draws(trace[[0, 397, 401, 0, 802, 401]]) == draws
    cfg.domain_rand.randomize_gravity = False
    disabled = gravity_trace(cfg, 1000, 7)
    assert not disabled.any() and not unique_draws(disabled)
    assert torch.equal(before, torch.get_rng_state())


def test_gait_seeds_pair_commands_and_gravity():
    from wtw_isaaclab.envs.commands import CommandManager

    env = state()
    env.dt = env.wtw.dt
    manager = CommandManager(env.wtw, 1)
    record = {"distribution": {f"weights_{k}": c.weights
                               for k, c in zip(manager.category_names, manager.curricula, strict=True)}}
    traces = []
    env.set_gravity_trace = traces.append
    env.reset = lambda: {}
    done = torch.zeros(2, dtype=torch.bool)
    env.step = lambda actions: ({}, None, done, {"time_outs_live": done})
    first = run_gait(env, lambda obs: torch.rand(2, 12), record, "pace", 1, 2)
    commands = env.commands.clone()
    assert first["command_seed"] == 4
    assert first["gravity_draws"] == unique_draws(gravity_trace(env.wtw, 2, 4))
    second = run_gait(env, lambda obs: torch.rand(2, 12), record, "pace", 2, 2)
    assert second["command_seed"] == 104
    assert second["gravity_draws"] != first["gravity_draws"]
    assert not torch.equal(commands, env.commands)
    assert run_gait(env, lambda obs: torch.zeros(2, 12), record, "pace", 1, 2) == first
    assert torch.equal(commands, env.commands)
    assert torch.equal(traces[0], traces[4]) and traces[1::2] == [None, None, None]
    env.wtw.domain_rand.randomize_gravity = False
    off = run_gait(env, lambda obs: torch.zeros(2, 12), record, "pace", 1, 2)
    assert off["gravity_draws"] == [] and len(traces) == 6


@pytest.mark.parametrize("raises", [False, True])
def test_rollout_installs_and_clears_trace(raises):
    env = state()
    events = []
    trace = torch.tensor([[1., 2., 3.]])
    env.reset = lambda: events.append("reset")
    env.set_gravity_trace = lambda value: events.append(value)
    done = torch.zeros(2, dtype=torch.bool)
    env.step = lambda actions: ({}, None, done, {"time_outs_live": done})

    def policy(obs):
        events.append("policy")
        if raises:
            raise RuntimeError("policy failed")
        return torch.zeros(2, 12)

    def measure():
        return _rollout(env, policy, standard_command("trot", 1), 1, 0, EpisodeMetrics, gravity_trace=trace)

    if raises:
        with pytest.raises(RuntimeError, match="policy failed"):
            measure()
    else:
        assert measure()["steps"] == 1
    assert events == ["reset", trace, "policy", None]


def test_config_provenance(tmp_path):
    path = tmp_path / "wtw_cfg.yaml"
    path.write_text(yaml.safe_dump(asdict(go1_cfg())))
    for run, filename in [(tmp_path, "wtw_cfg.yaml"), (RELEASE, "parameters.pkl")]:
        cfg, settings = evaluation_cfg(run, "go1", 8, 2, pretrained=run == RELEASE, final=True)
        assert cfg.env.episode_length_s == 2.
        assert settings["overrides"]["env.episode_length_s"] == {"from": 20., "to": 2.}
        meta = provenance(run, run / "checkpoints", [], cfg.dt, 100, settings, SimpleNamespace(sha256={}))
        assert meta["criteria_version"] == CRITERIA_VERSION == "v4 (2026-12-23)"
        assert meta["config_path"] == str((run / filename).resolve())
        assert meta["config_sha256"] == hashlib.sha256((run / filename).read_bytes()).hexdigest()


@pytest.mark.parametrize(("num_envs", "expected"), [(None, 17), (8, 8)])
def test_apply_scene_settings(num_envs, expected):
    cfg = SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace())
    wtw = go1_cfg()
    wtw.env.num_envs = 17
    wtw.sim.dt = 0.002
    wtw.control.decimation = 5
    wtw.env.episode_length_s = 7

    apply_scene_settings(cfg, wtw, device="cpu", seed=23, num_envs=num_envs)

    assert cfg.wtw is wtw and wtw.env.num_envs == 17
    assert cfg.scene.num_envs == expected
    assert cfg.sim.device == "cpu"
    assert cfg.sim.dt == 0.002
    assert cfg.decimation == cfg.sim.render_interval == 5
    assert cfg.episode_length_s == 7
    assert cfg.seed == 23
