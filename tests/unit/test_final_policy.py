"""CPU coverage for the final Go1 and Go2 protocols."""

import hashlib
import json
import math
import pickle
import shutil
import sys
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from wtw_isaaclab.config.wtw_cfg import go1_cfg, go2_cfg
from wtw_isaaclab.envs.commands import CommandManager
from wtw_isaaclab.envs.math_utils import quat_from_angle_axis, quat_mul, quat_rotate_inverse
from wtw_isaaclab.envs.rewards import _reward_orientation_control
from wtw_isaaclab.eval import report
from wtw_isaaclab.eval.commands import ALIASES, GAITS
from wtw_isaaclab.eval.config import evaluation_cfg
from wtw_isaaclab.eval.eligibility import eligibility_reasons, score_final, strict_pass
from wtw_isaaclab.eval.final_policy import (
    PHYSICAL_GAITS, ControlResponse, command_pitch, control_summary, evaluate_final, load_distribution,
    load_final_distribution, pooled_suite, sample_in_distribution, select_distribution, validate_distribution,
)
from wtw_isaaclab.eval.metrics import EpisodeMetrics
from wtw_isaaclab.learn.actor_critic import ActorCritic
from wtw_isaaclab.learn.config import ACCfg


@pytest.mark.parametrize("gait,category", [("pronk", "pronk"), ("trot", "trot"), ("pace", "bound"), ("bound", "pace")])
def test_sampling(gait, category):
    cfg = go1_cfg()
    manager = CommandManager(cfg, 512)
    grid = manager.curricula[manager.category_names.index(category)]
    weights = {f"weights_{name}": c.weights.copy() for name, c in zip(manager.category_names, manager.curricula)}
    record = {"distribution": weights}
    commands = sample_in_distribution(cfg, record, gait, 512, 42)
    assert commands.shape == (512, 15) and commands.dtype == torch.float32
    assert torch.equal(commands, sample_in_distribution(cfg, record, gait, 512, 42))
    assert not torch.equal(commands, sample_in_distribution(cfg, record, gait, 512, 43))
    assert (commands[:, 5:8] == torch.tensor(GAITS[ALIASES[gait]])).all()
    grid.rng.seed(42)
    raw, _ = grid.sample(512)
    velocity = torch.tensor(raw[:, :2], dtype=torch.float32)
    velocity[velocity.norm(dim=1) <= 0.2] = 0
    torch.testing.assert_close(commands[:, :2], velocity, rtol=0, atol=0)
    speed = commands[:, :2].norm(dim=1)
    assert (speed == 0).any() and ((speed == 0) | (speed > 0.2)).all()
    half = np.array(list(grid.bin_sizes.values())) / 2
    centers = grid.grid.T[grid.weights > 0]
    assert (np.abs(commands.numpy()[:, None] - centers) <= half + 1e-6).all(2).any(1).all()

    weights[f"weights_{category}"][:] = 0
    weights[f"weights_{category}"][0] = 1
    single = sample_in_distribution(cfg, record, gait, 64, 42)
    assert (np.abs(single.numpy() - grid.grid[:, 0]) <= half + 1e-6).all()


def test_pitch_matches_orientation_reward():
    p = torch.linspace(-0.4, 0.4, 9)
    commands = torch.zeros(len(p), 15)
    commands[:, 10] = p
    gravity = torch.tensor([0., 0., -1.]).expand(len(p), 3)
    roll = quat_from_angle_axis(-commands[:, 11], torch.tensor([1., 0., 0.]))
    pitch = quat_from_angle_axis(-p, torch.tensor([0., 1., 0.]))
    projected = quat_rotate_inverse(quat_mul(roll, pitch), gravity)
    state = SimpleNamespace(commands=commands, projected_gravity=projected, gravity_vec=gravity)
    torch.testing.assert_close(_reward_orientation_control(state, go1_cfg()), torch.zeros_like(p))
    torch.testing.assert_close(command_pitch(projected), p)


@pytest.mark.parametrize("accumulator,field", [(EpisodeMetrics, "mean_vx"), (ControlResponse, "body_height")])
def test_first_episode_coverage_and_five_second_boundary(accumulator, field):
    metrics = accumulator(2, dt=1)
    state = SimpleNamespace(
        wtw=go1_cfg(), commands=torch.zeros(2, 15),
        base_pos=torch.zeros(2, 3), base_lin_vel=torch.zeros(2, 3), base_ang_vel=torch.zeros(2, 3),
        base_quat=torch.tensor([[0., 0., 0., 1.]]).repeat(2, 1),
        projected_gravity=torch.tensor([[0., 0., -1.]]).repeat(2, 1),
        foot_positions=torch.zeros(2, 4, 3), foot_velocities=torch.zeros(2, 4, 3),
        contact_forces=torch.zeros(2, 4, 3), feet_indices=[0, 1, 2, 3], desired_contact_states=torch.zeros(2, 4),
    )
    for step in range(1, 9):
        # Robot 0 falls at 6 s. Robot 1 times out at 7 s, then falls in its next episode.
        done = torch.tensor([step == 6, step in (7, 8)])
        timeout = torch.tensor([False, step == 7])
        sample = {5: [1., 3.], 6: [99., 5.]}.get(step, [99., 99.])
        state.base_pos[:, 2] = state.base_lin_vel[:, 0] = torch.tensor(sample)
        metrics.update(state, done, timeout)
        if step == 4:
            assert metrics.summary()[field] is None
    result = metrics.summary()
    assert result["steps"] == 8 and result["settled_envs"] == 2
    assert result["survival"] == 0.5
    assert result["episode_fraction"] == (5 / 8 + 6 / 8) / 2
    assert result[field] == (1 + (3 + 5) / 2) / 2


def test_settled_first_episode():
    metrics = ControlResponse(3, dt=1, settle_s=2)
    state = SimpleNamespace(
        base_pos=torch.zeros(3, 3),
        base_quat=quat_from_angle_axis(torch.full((3,), torch.pi / 2), torch.tensor([0., 0., 1.])),
        projected_gravity=torch.tensor([[0., 0., -1.]]).repeat(3, 1),
        foot_positions=torch.zeros(3, 4, 3),
    )
    # At 90 degrees of yaw world x is minus body y. Pair widths are 0.2 and 0.4 m.
    state.foot_positions[..., 0] = torch.tensor([-0.1, 0.1, 0.2, -0.2])
    live = torch.zeros(3, dtype=torch.bool)
    for step in range(5):
        state.base_pos[:, 2] = 9 if step == 0 else 0.3
        state.foot_positions[..., 2] = 9 if step == 0 else torch.arange(4) * 0.01 + step * 0.1
        if step >= 2:
            state.base_pos[:2, 2] = state.foot_positions[:2, :, 2] = 99
        done = torch.tensor([True, True, False]) if step >= 2 else live
        timeout = torch.tensor([False, True, False]) if step == 2 else live
        metrics.update(state, done, timeout)
        if step == 0:
            assert metrics.summary()["footswing"] is None
    result = metrics.summary()
    assert result["survival"] == pytest.approx(2 / 3)
    assert result["body_height"] == pytest.approx(0.3)
    assert result["stance_width"] == pytest.approx(0.3)
    assert result["footswing"] == pytest.approx((0.1 + 0.1 + 0.385) / 3 + 0.015)


def test_distribution_stream(tmp_path):
    path = tmp_path / "curriculum/distribution.pkl"
    with pytest.raises(FileNotFoundError, match="distribution.pkl"):
        load_final_distribution(tmp_path)
    path.parent.mkdir()
    path.touch()
    with pytest.raises(FileNotFoundError, match="curriculum"):
        load_final_distribution(tmp_path)
    with path.open("wb") as stream:
        for iteration in (500, 1000):
            pickle.dump({"iteration": iteration}, stream)
    assert load_final_distribution(tmp_path) == {"iteration": 1000}


def test_training_dr(tmp_path):
    cfg = go1_cfg()
    cfg.domain_rand.push_robots = True
    cfg.domain_rand.lag_timesteps = 3
    (tmp_path / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    off, _ = evaluation_cfg(tmp_path, "go1", 8, pretrained=False)
    train, meta = evaluation_cfg(tmp_path, "go1", 8, pretrained=False, domain_rand=True)
    assert not off.domain_rand.push_robots and not off.domain_rand.randomize_gravity
    assert off.domain_rand.lag_timesteps == 6
    assert train.domain_rand == cfg.domain_rand
    assert meta["overrides"]["domain_rand.push_robots"] == {"from": False, "to": True}
    assert meta["overrides"]["domain_rand.lag_timesteps"] == {"from": 6, "to": 3}


def test_final_checks():
    suites = {}
    for gait, target in dict(trot=.85, pronk=.78, pace=.77, bound=.80).items():
        suites[f"table4_{gait}"] = dict(summary=dict(r_vxy=target, r_wz=.58, r_cf=.94, r_cv=.92, survival=.98))
    for field, values in dict(body_height=[-.02, 0., .02], footswing=[0., .03],
                              stance_width=[0., .10], pitch=[-.15, .15]).items():
        trials = [{"summary": {field: v}} for v in values]
        suites[field] = dict(summary=control_summary(field, trials))
    report = dict(provenance=dict(dr="off"), suites=suites, max_trot_speed=2.5)
    rows = evaluate_final(report)
    assert len(rows) == 27
    assert all(r["pass"] and r["value"] == r["threshold"] and r["op"] == ">=" for r in rows)
    suites["table4_pace"]["summary"]["r_vxy"] = .769
    report["max_trot_speed"] = None
    suites["pitch"]["summary"] = control_summary("pitch", [{"summary": {"pitch": v}} for v in (None, -.3)])
    assert [r["suite"] for r in evaluate_final(report) if not r["pass"]] == [
        "table4_pace", "max_trot_speed", "pitch", "pitch"]
    report["provenance"]["dr"] = "train"
    suites["table4_bound"]["summary"]["survival"] = .95
    rows = evaluate_final(report)
    assert len(rows) == 4
    assert all(r["pass"] and r["metric"] == "survival" and r["threshold"] == .95 for r in rows)


def _distribution(cfg):
    manager = CommandManager(cfg, 1)
    distribution = {}
    for name, grid in zip(manager.category_names, manager.curricula, strict=True):
        distribution[f"weights_{name}"] = grid.weights
        distribution[f"grid_{name}"] = grid.grid
    return distribution


def test_select_distribution(tmp_path):
    cfg = go1_cfg()
    path = tmp_path / "curriculum/distribution.pkl"
    path.parent.mkdir()
    distribution = _distribution(cfg)
    with path.open("wb") as stream:
        for iteration in (0, 1000, 500, 1500):
            pickle.dump(dict(iteration=iteration, distribution=distribution), stream)
    assert load_distribution(tmp_path)["iteration"] == 1500
    assert load_distribution(tmp_path, at_most=1000)["iteration"] == 1000
    assert load_distribution(tmp_path, at_most=999)["iteration"] == 500
    assert load_distribution(tmp_path, iteration=0)["iteration"] == 0
    assert load_distribution(tmp_path, iteration=500, at_most=0)["iteration"] == 500
    with pytest.raises(ValueError, match="501"):
        load_distribution(tmp_path, iteration=501)
    with pytest.raises(ValueError, match="-1"):
        load_distribution(tmp_path, at_most=-1)
    record, source = select_distribution(cfg, tmp_path, 1499)
    assert record["iteration"] == 1000
    assert source == dict(path=str(tmp_path.resolve()), role="own", iteration=1000)
    assert select_distribution(cfg, tmp_path, None)[0]["iteration"] == 1500
    assert select_distribution(cfg, tmp_path, 0, iteration=1000)[0]["iteration"] == 1000
    _, source = select_distribution(cfg, tmp_path / "other", 750, source=tmp_path)
    assert source == dict(path=str(tmp_path.resolve()), role="external", iteration=1500)


def test_distribution_grid_validation():
    cfg = go1_cfg()
    for key in ("weights_pronk", "grid_trot", "weights_pace", "grid_bound"):
        distribution = _distribution(cfg)
        record = {"distribution": distribution}
        validate_distribution(cfg, record)
        if key == "weights_pronk":
            distribution[key] = distribution[key][None, :]
        elif key == "grid_trot":
            distribution[key][0, 0] += 1e-12
        else:
            del distribution[key]
        with pytest.raises(ValueError, match=key.split("_")[1]):
            validate_distribution(cfg, record)


def test_pool_and_reversals():
    def seed(survival, vx):
        return dict(summary=dict(num_envs=1000, steps=1000, survival=survival, episode_fraction=.98,
                                 mean_vx=vx, vx_err=None))

    seeds = {"1": seed(.97, 1.)}
    assert pooled_suite(seeds)["summary"] == dict(seeds["1"]["summary"], survival_min=.97, survival_max=.97)
    seeds.update({"2": seed(.93, None), "3": seed(.98, 2.)})
    suite = pooled_suite(seeds)
    assert suite["seeds"] == seeds
    assert suite["summary"] == dict(num_envs=3000, steps=3000, survival=.96, survival_min=.93, survival_max=.98,
                                    episode_fraction=.98, mean_vx=1.5, vx_err=None)
    report = dict(provenance=dict(dr="train"), suites={
        "table4_trot": suite,
        "table4_pace": pooled_suite({"1": seed(.95, None), "2": seed(.92, None)}),
        "table4_bound": pooled_suite({"1": seed(.95, None)}),
    })
    rows = {r["suite"]: r for r in evaluate_final(report)}
    assert rows["table4_trot"]["per_seed"] == {"1": .97, "2": .93, "3": .98}
    assert rows["table4_trot"]["pass"] and rows["table4_trot"]["reversal"]
    assert not rows["table4_pace"]["pass"] and rows["table4_pace"]["reversal"]
    assert rows["table4_bound"]["pass"] and not rows["table4_bound"]["reversal"]
    assert "per_seed" not in rows["table4_pronk"]


def _passing_report(**overrides):
    meta = dict(num_envs=1000, episode_s=20., steps=1000, run_dir="/run", checkpoint_dir="/run/checkpoints",
                checkpoint_iteration=24999, jit_matches_weights=True, dr="train", seeds=[1, 2, 3],
                distribution=dict(path="/run", role="own", iteration=24500))
    meta.update(overrides)
    suites = {}
    for gait in PHYSICAL_GAITS:
        summary = dict(survival=1., num_envs=meta["num_envs"], steps=meta["steps"])
        suites[f"table4_{gait}"] = pooled_suite({str(s): dict(summary=summary) for s in meta["seeds"]})
    return dict(provenance=meta, suites=suites)


@pytest.fixture
def checkpoint_run(tmp_path):
    run = tmp_path / "run"
    folder = run / "checkpoints"
    folder.mkdir(parents=True)
    (run / "run_info.json").write_text(json.dumps({"robot": "go1"}))
    cfg = go1_cfg()
    ac = ACCfg(actor_hidden_dims=[4], critic_hidden_dims=[4], adaptation_module_branch_hidden_dims=[4])
    (run / "parameters.yaml").write_text(yaml.safe_dump({"AC_Args": asdict(ac)}))
    (run / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    # Both iterations clear the minimum for acceptance. Give them distinguishable constant actions.
    model = ActorCritic(70, 2, 2100, 12, ac)
    with torch.no_grad():
        model.actor_body[-1].weight.zero_()
        for iteration, action in ((25200, 1.), (25600, 2.)):
            model.actor_body[-1].bias.fill_(action)
            torch.save(model.state_dict(), folder / f"ac_weights_{iteration:06d}.pt")
    (folder / "ac_weights_last.pt").write_bytes((folder / "ac_weights_025600.pt").read_bytes())
    torch.jit.script(model.adaptation_module).save(str(folder / "adaptation_module_latest.jit"))
    torch.jit.script(model.actor_body).save(str(folder / "body_latest.jit"))
    (run / "curriculum").mkdir()
    distribution = _distribution(cfg)
    with (run / "curriculum/distribution.pkl").open("wb") as stream:
        for iteration in (25000, 25500, 25600):
            pickle.dump(dict(iteration=iteration, distribution=distribution), stream)
    return run


def _evaluate(monkeypatch, run, *options):
    from scripts import evaluate

    def measure(args, cfg, policy, result, names, record):
        actions = policy({"obs_history": torch.zeros(1, 2100)})
        assert (actions == (1. if args.checkpoint == 25200 else 2.)).all()
        assert record["iteration"] == result["provenance"]["distribution_iteration"]
        result["suites"] = _passing_report()["suites"]

    path = run.parent / "report.json"
    argv = ["evaluate.py", "--run_dir", str(run), "--final", "--dr", "train", "--out", str(path), *options]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(report, "code_identity", lambda root: {"git_commit": "abc"})
    monkeypatch.setattr(evaluate, "simulation", lambda *args: nullcontext())
    monkeypatch.setattr(evaluate, "measure_suites", measure)
    evaluate.main()
    return json.loads(path.read_text())


def test_evaluate_numbered_checkpoint(checkpoint_run, monkeypatch, capsys):
    run = checkpoint_run
    with pytest.raises(SystemExit, match="2"):
        _evaluate(monkeypatch, run, "--checkpoint", "25300")
    assert "Available iterations: 25200, 25600" in capsys.readouterr().err

    early = _evaluate(monkeypatch, run, "--checkpoint", "25200")
    meta = early["provenance"]
    assert meta["checkpoint_iteration"] == 25200 and meta["distribution_iteration"] == 25000
    weights = run / "checkpoints/ac_weights_025200.pt"
    assert meta["sha256"] == {weights.name: hashlib.sha256(weights.read_bytes()).hexdigest()}
    assert early["checks_pass"] and not early["overall_pass"]
    assert early["protocol"]["role"] == "diagnostic"
    assert len(early["protocol"]["reasons"]) == 1 and "last checkpoint" in early["protocol"]["reasons"][0]

    override = _evaluate(monkeypatch, run, "--checkpoint", "25200", "--distribution_iteration", "25500")
    assert override["provenance"]["distribution_iteration"] == 25500
    assert any("newer" in reason for reason in override["protocol"]["reasons"])
    last = _evaluate(monkeypatch, run, "--checkpoint", "25600")
    assert last["provenance"]["distribution_iteration"] == 25600
    assert last["protocol"] == dict(role="acceptance", reasons=[]) and last["overall_pass"]


def test_evaluate_default_export_report_unchanged(checkpoint_run, monkeypatch):
    run = checkpoint_run
    result = _evaluate(monkeypatch, run)
    cfg, settings = evaluation_cfg(run, "go1", 1000, pretrained=False, domain_rand=True, final=True)
    folder = run / "checkpoints"
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.glob("*.jit")}
    grid_hash = hashlib.sha256((run / "curriculum/distribution.pkl").read_bytes()).hexdigest()
    expected = _passing_report(run_dir=str(run), checkpoint_dir=str(folder), checkpoint_iteration=25600,
                               distribution=dict(path=str(run), role="own", iteration=25600, sha256=grid_hash),
                               distribution_iteration=25600, sha256=hashes, seed=1, dt=cfg.dt, settle_s=5.,
                               git_commit="abc", code={"git_commit": "abc"}, versions=report.package_versions(),
                               argv=sys.argv, criteria_version=report.CRITERIA_VERSION, **settings)
    expected.update(robot="go1", protocol=dict(role="acceptance", reasons=[]), checks=evaluate_final(expected),
                    checks_pass=True, overall_pass=True)
    assert result == expected


def test_diagnostic_selection_and_shared_grid(checkpoint_run, monkeypatch):
    from scripts import diagnose_checkpoints as driver
    from wtw_isaaclab.eval.config import RELEASE

    monkeypatch.setattr(driver, "code_identity", lambda root: {"git_commit": "abc"})
    argv = ["--policy", str(checkpoint_run), "--policy", f"{checkpoint_run}:25200", "--policy", f"{RELEASE}:last"]
    args = driver.parser().parse_args(argv)
    cfg, record, policies, result = driver.prepare(args, argv)
    assert cfg == go1_cfg()
    assert [p.iteration for p in policies] == [25600, 25200, None]
    assert [p.arms for p in policies] == [("sampled", "mean"), ("sampled", "mean"), ("mean",)]
    meta = result["provenance"]
    assert args.history == "keep" and meta["history_modes"] == ["keep"]
    assert record["iteration"] == 25000
    assert meta["distribution"] == dict(path=str(checkpoint_run), iteration=25000)
    assert meta["config_sha256"] == hashlib.sha256((checkpoint_run / "wtw_cfg.yaml").read_bytes()).hexdigest()
    assert meta["steps"] == 3000 and meta["num_envs"] == 4000 and meta["seed"] == 1
    assert all(p["sha256"] for p in meta["policies"])
    assert any("first reset" in limit for limit in meta["limits"])
    assert any("sampled arm" in limit for limit in meta["limits"])
    args.distribution_iteration = 25500
    assert driver.prepare(args, argv)[1]["iteration"] == 25500
    args.seed = -1
    with pytest.raises(ValueError, match="--seed"):
        driver.prepare(args, argv)


@pytest.mark.parametrize("history,modes", [("keep", ["keep"]), ("clear", ["clear"]), ("both", ["keep", "clear"])])
def test_diagnostic_history_modes(checkpoint_run, monkeypatch, history, modes):
    from scripts import diagnose_checkpoints as driver

    # Make single-mode rollouts override the opposite setting in the run.
    saved = go1_cfg()
    saved.env.reset_history_on_episode_reset = history == "keep"
    (checkpoint_run / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(saved)))
    scenes = []

    def training_env(robot, cfg, device, seed):
        scenes.append(cfg)
        return nullcontext(SimpleNamespace(device=device))

    monkeypatch.setattr(driver, "code_identity", lambda root: {"git_commit": "abc"})
    monkeypatch.setattr(driver, "training_env", training_env)
    monkeypatch.setattr(driver, "rollout", lambda *args: {})
    argv = ["--policy", str(checkpoint_run), "--history", history]
    args = driver.parser().parse_args(argv)
    assert args.history == history
    cfg, record, policies, report = driver.prepare(args, argv)
    assert report["provenance"]["history_modes"] == modes
    assert report["provenance"]["history_clear"] == "env.reset_history_on_episode_reset"
    assert cfg == saved
    driver.diagnose(cfg, record, policies, report, "cpu")
    assert cfg == saved
    # Both sampled and mean actions get fresh scenes, including clear -> keep.
    assert [scene.env.reset_history_on_episode_reset for scene in scenes] == [mode == "clear" for mode in modes] * 2
    assert len({id(scene.env) for scene in scenes}) == len(scenes)


def test_diagnostic_rejects_unknown_history():
    from scripts import diagnose_checkpoints as driver

    with pytest.raises(SystemExit) as exc:
        driver.parser().parse_args(["--policy", "run", "--history", "unknown"])
    assert exc.value.code == 2


def test_final_roles_and_strict():
    report = _passing_report()
    assert not eligibility_reasons(report["provenance"])
    score = score_final(report)
    assert score["protocol"] == dict(role="acceptance", reasons=[])
    assert score["checks_pass"] and score["overall_pass"] and strict_pass(score)
    reference = score_final(report, reference=True)
    assert reference["protocol"]["role"] == "reference"
    assert reference["checks_pass"] and not reference["overall_pass"] and strict_pass(reference)
    del report["suites"]["table4_pronk"]
    score = score_final(report)
    assert not score["checks_pass"] and not score["overall_pass"] and not strict_pass(score)
    assert not strict_pass(score_final(report, reference=True))
    assert strict_pass({"overall_pass": True})  # Fixed-command mode.


@pytest.mark.parametrize("change,reason", [
    (dict(num_envs=999), "1000"),
    (dict(episode_s=19.99), "20 s"),
    (dict(checkpoint_dir="/other/checkpoints"), "checkpoint_dir"),
    (dict(checkpoint_iteration=None), "unknown"),
    (dict(checkpoint_iteration=24998), "24999"),
    (dict(checkpoint_iteration=0, distribution=dict(role="own", iteration=0)), "24999"),
    (dict(jit_matches_weights=False), "ac_weights_last.pt"),
    (dict(distribution=dict(role="external", iteration=24999)), "external"),
    (dict(distribution=dict(role="own", iteration=25000)), "newer"),
    (dict(distribution=dict(role="own", iteration=24499)), "500"),
    (dict(seeds=[1, 2]), "3 distinct seeds"),
])
def test_each_diagnostic_reason_prevents_acceptance(change, reason):
    score = score_final(_passing_report(**change))
    assert score["protocol"]["role"] == "diagnostic"
    reasons = score["protocol"]["reasons"]
    assert len(reasons) == 1 and reason in reasons[0]
    assert score["checks_pass"] and not score["overall_pass"] and not strict_pass(score)


@pytest.mark.parametrize("iteration,own_reasons", [
    (24499, ["Distribution is 500 iterations older than the checkpoint (limit < 500)"]),
    (24999, []),
    (49500, ["Distribution is newer than the checkpoint"]),
])
def test_distribution_age_only_applies_to_own_run(iteration, own_reasons):
    external = _passing_report(distribution=dict(role="external", iteration=iteration))
    assert score_final(external)["protocol"] == dict(
        role="diagnostic", reasons=["Distribution is external to the evaluated run"])
    own = _passing_report(distribution=dict(role="own", iteration=iteration))
    assert eligibility_reasons(own["provenance"]) == own_reasons


def test_one_env_one_step_iteration_zero_cannot_pass():
    report = _passing_report(num_envs=1, episode_s=.02, steps=1, checkpoint_iteration=0,
                             distribution=dict(role="own", iteration=0), seeds=[1])
    score = score_final(report)
    assert score["checks_pass"] and not score["overall_pass"]
    assert score["protocol"]["role"] == "diagnostic"
    reasons = score["protocol"]["reasons"]
    assert len(reasons) == 4
    assert all(any(limit in reason for reason in reasons) for limit in ("1000", "20 s", "24999", "3 distinct seeds"))


def _go2_pair(dr="off"):
    """Build a measured release and an unscored policy on the release's grid."""
    grid = dict(path="/released", role="own", iteration=19500, sha256="a" * 64)
    released = _passing_report(run_dir="/released", checkpoint_dir="/released/checkpoints",
                               checkpoint_iteration=19999, distribution=grid, dr=dr, settle_s=5.,
                               seeds=[1, 2, 3] if dr == "train" else [1], criteria_version=report.CRITERIA_VERSION)
    released["robot"] = "go2"
    if dr == "off":
        suites = released["suites"]
        for i, gait in enumerate(PHYSICAL_GAITS):
            suites[f"table4_{gait}"] = dict(summary=dict(r_vxy=.813456789 + i / 100, r_wz=.65, r_cf=.97,
                                                        r_cv=.94, survival=.99))
        for field, values in dict(body_height=[.26, .29, .33], footswing=[.08, .13],
                                  stance_width=[.21, .35], pitch=[-.215, .221]).items():
            suites[field] = dict(summary=control_summary(field, [{"summary": {field: v}} for v in values]))
        released["max_trot_speed"] = 3.5
    ours = deepcopy(released)
    ours["provenance"].update(run_dir="/run", checkpoint_dir="/run/checkpoints",
                              distribution=dict(grid, role="external"))
    released.update(score_final(released, reference=True))
    return released, ours


def test_go2_measurements_without_comparison():
    released, ours = _go2_pair()
    assert released["protocol"] == dict(role="reference", complete=True, reasons=[])
    assert released["checks_pass"] and strict_pass(released) and not released["overall_pass"]
    ours["provenance"]["distribution"].update(path="/run", role="own", iteration=19999)
    diagnostic = score_final(ours)
    assert diagnostic["protocol"] == dict(role="diagnostic", reasons=["No reference report"])
    assert not diagnostic["checks_pass"] and not diagnostic["overall_pass"] and not strict_pass(diagnostic)
    for result in (released, diagnostic):
        assert len(result["checks"]) == 27
        assert all(r["value"] is not None and r["threshold"] is None and r["pass"] is None for r in result["checks"])
    released["max_trot_speed"] = None
    incomplete = score_final(released, reference=True)
    assert incomplete["protocol"]["complete"] and not incomplete["checks_pass"] and not strict_pass(incomplete)


@pytest.mark.parametrize("below", [False, True])
def test_go2_flat_margins(below, capsys):
    from scripts.evaluate import display

    released, ours = _go2_pair()
    margins = {"r_vxy": .07, "r_wz": .05, "r_cf": .02, "r_cv": .02, "survival": .02, "m/s": .5}
    expected = {}
    released["checks"].reverse()  # Match both names, independent of row order.
    for row in released["checks"]:
        suite, metric, target = row["suite"], row["metric"], row["value"]
        threshold = target - margins[metric] if metric in margins else target * .7
        expected[suite, metric] = target, threshold
        value = math.nextafter(threshold, -math.inf) if below else threshold
        if suite == "max_trot_speed":
            ours[suite] = value
        else:
            ours["suites"][suite]["summary"][metric] = value
    score = score_final(ours, reference_report=released)
    assert score["protocol"] == dict(role="acceptance", reasons=[])
    assert score["checks_pass"] == score["overall_pass"] == strict_pass(score) == (not below)
    assert len(score["checks"]) == len(expected) == 27
    for row in score["checks"]:
        metric = row["metric"]
        assert (row["reference_value"], row["threshold"]) == expected[row["suite"], metric]
        assert row["reference"] == "§7.4(b)" and row["op"] == ">=" and row["checked"]
        assert row["pass"] is (not below)
        if metric in margins:
            assert row["margin"] == margins[metric]
        else:
            assert row["factor"] == .7
    display(score)
    assert "0.813457" in capsys.readouterr().out


@pytest.mark.parametrize("response", [0., -.01, None])
def test_go2_unchecked_control(response, capsys):
    from scripts.evaluate import display

    released, ours = _go2_pair()
    released["suites"]["pitch"]["summary"]["-p(-0.3)"] = response
    released.update(score_final(released, reference=True))
    assert released["checks_pass"] == (response is not None)
    ours["suites"]["pitch"]["summary"]["-p(-0.3)"] = None
    score = score_final(ours, reference_report=released)
    assert score["checks_pass"] and score["overall_pass"]
    unchecked, = [r for r in score["checks"] if not r["checked"]]
    assert unchecked["metric"] == "-p(-0.3)" and unchecked["reference_value"] == response
    assert unchecked["threshold"] is None and unchecked["pass"] is None
    display(score)
    assert "n/a" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["row", "value", "control_row"])
def test_go2_missing_reference_measurement(missing):
    released, ours = _go2_pair()
    if missing == "control_row":
        released["checks"].pop()  # An absent row gives no evidence of a null control response.
    elif missing == "row":
        released["checks"].pop(0)
    else:
        released["checks"][0]["value"] = None
    score = score_final(ours, reference_report=released)
    failed, = [r for r in score["checks"] if not r["pass"]]
    assert failed["checked"] and failed["pass"] is False and failed["threshold"] is None
    assert failed["reference_value"] is None and "reference" in failed["note"]
    assert not score["checks_pass"] and not score["overall_pass"]


def test_go2_pooled_dr_and_reversal():
    released, ours = _go2_pair("train")
    ours["suites"]["table4_trot"] = pooled_suite({
        str(i): dict(summary=dict(survival=v)) for i, v in enumerate((.97, .93, .98), 1)})
    score = score_final(ours, reference_report=released)
    assert len(score["checks"]) == 4 and score["overall_pass"]
    for row in score["checks"]:
        assert row["metric"] == "survival" and row["margin"] == .04
        assert row["threshold"] == row["reference_value"] - .04 == .96
        assert row["reversal"] == (row["suite"] == "table4_trot")
    trot, = [r for r in score["checks"] if r["reversal"]]
    assert trot["per_seed"] == {"1": .97, "2": .93, "3": .98}
    assert trot["pass"] and trot["value"] == trot["threshold"]
    ours["suites"]["table4_trot"]["summary"]["survival"] = math.nextafter(.96, 0.)
    assert not score_final(ours, reference_report=released)["checks_pass"]


@pytest.mark.parametrize("field,value,reason", [
    ("num_envs", 999, "1000"),
    ("episode_s", 19.99, "20 s"),
    ("checkpoint_dir", "/other/checkpoints", "checkpoint_dir"),
    ("jit_matches_weights", False, "ac_weights_last.pt"),
    ("last_checkpoint_iteration", 20000, "last checkpoint"),
    ("seeds", [1, 2], "3 distinct seeds"),
    ("seeds", [1, 2, 2], "3 distinct seeds"),
    ("seeds", [1, 2, 3, 4], "3 distinct seeds"),
])
def test_go2_protocol_requirements(field, value, reason):
    released, ours = _go2_pair("train")
    ours["provenance"][field] = value
    score = score_final(ours, reference_report=released)
    assert score["protocol"]["role"] == "diagnostic"
    assert any(reason in text for text in score["protocol"]["reasons"])
    assert score["checks_pass"] and not score["overall_pass"] and not strict_pass(score)

    released["provenance"][field] = value
    reference = score_final(released, reference=True)
    protocol = reference["protocol"]
    assert protocol["role"] == "reference" and not protocol["complete"]
    assert len(protocol["reasons"]) == 1 and reason in protocol["reasons"][0]
    assert strict_pass(reference) and not reference["overall_pass"]


@pytest.mark.parametrize("iteration,reason", [(None, "unknown"), (19998, "19999"), (19999, None), (25000, None)])
def test_go2_checkpoint_minimum_and_external_grid_age(iteration, reason):
    released, ours = _go2_pair()
    ours["provenance"]["checkpoint_iteration"] = iteration
    score = score_final(ours, reference_report=released)
    if reason:
        assert score["protocol"]["role"] == "diagnostic" and not score["overall_pass"]
        assert reason in score["protocol"]["reasons"][0]
    else:
        assert score["protocol"]["role"] == "acceptance" and score["overall_pass"]


@pytest.mark.parametrize("section,field,value,reason", [
    ("report", "robot", "go1", "robot"),
    ("protocol", "role", "diagnostic", "role"),
    ("protocol", "complete", False, "incomplete"),
    ("provenance", "dr", "off", "dr"),
    ("provenance", "seeds", [3, 2, 1], "seeds"),
    ("provenance", "num_envs", 1001, "num_envs"),
    ("provenance", "episode_s", 21., "episode_s"),
    ("provenance", "settle_s", 4., "settle_s"),
    ("provenance", "criteria_version", "v3", "criteria_version"),
    ("grid", "path", "/run", "path"),
    ("grid", "iteration", 19000, "iteration"),
    ("grid", "sha256", "b" * 64, "sha256"),
    ("reference_grid", "iteration", 19000, "iteration"),
    ("reference_grid", "sha256", None, "sha256"),
])
def test_go2_comparison_requirements(section, field, value, reason):
    released, ours = _go2_pair("train")
    sections = dict(report=released, protocol=released["protocol"], provenance=released["provenance"],
                    grid=ours["provenance"]["distribution"], reference_grid=released["provenance"]["distribution"])
    sections[section][field] = value
    score = score_final(ours, reference_report=released)
    assert score["protocol"]["role"] == "diagnostic"
    reasons = score["protocol"]["reasons"]
    assert len(reasons) == 1 and reason in reasons[0]
    assert score["checks_pass"] and not score["overall_pass"] and not strict_pass(score)


def test_go2_reference_grid_and_multiple_violations():
    released, ours = _go2_pair()
    released["provenance"]["distribution"].update(path="/other", role="external", iteration=19000)
    released.update(score_final(released, reference=True))
    assert not released["protocol"]["complete"]
    assert len(released["protocol"]["reasons"]) == 2
    ours["provenance"]["distribution"]["iteration"] = 19000  # Matching grids must still be the final grid.
    ours["provenance"].update(checkpoint_iteration=19998, jit_matches_weights=False)
    score = score_final(ours, reference_report=released)
    reasons = score["protocol"]["reasons"]
    for reason in ("19999", "ac_weights_last.pt", "incomplete", "19500"):
        assert any(reason in text for text in reasons)
    assert not score["overall_pass"]


def test_go2_final_report_pair_cli(checkpoint_run, monkeypatch):
    run = checkpoint_run
    (run / "run_info.json").write_text(json.dumps({"robot": "go2"}))
    cfg = go2_cfg()
    (run / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    released = shutil.copytree(run, run.parent / "released")
    (released / "run_info.json").write_text(json.dumps({"robot": "go2", "reference": {}}))
    curriculum = released / "curriculum/distribution.pkl"
    curriculum.write_bytes(pickle.dumps(dict(iteration=19500, distribution=_distribution(cfg))))

    reference = _evaluate(monkeypatch, released, "--strict")
    assert reference["protocol"] == dict(role="reference", complete=True, reasons=[])
    path = run.parent / "reference.json"
    path.write_text(json.dumps(reference))
    diagnostic = _evaluate(monkeypatch, run)
    assert diagnostic["protocol"] == dict(role="diagnostic", reasons=["No reference report"])
    comparison = _evaluate(monkeypatch, run, "--distribution", str(released),
                           "--reference_report", str(path), "--strict")
    assert comparison["protocol"] == dict(role="acceptance", reasons=[]) and comparison["overall_pass"]
    digest = hashlib.sha256(curriculum.read_bytes()).hexdigest()
    assert comparison["provenance"]["distribution"] == dict(path=str(released), iteration=19500,
                                                            role="external", sha256=digest)
    assert all(r["threshold"] == .96 for r in comparison["checks"])


def test_go2_final_controls_use_report_robot(monkeypatch):
    from scripts import evaluate

    scenes = []

    def play_env(robot, cfg, device, seed):
        scenes.append((robot, cfg.env.num_envs, device, seed))
        return nullcontext()

    monkeypatch.setattr(evaluate, "play_env", play_env)
    monkeypatch.setattr(evaluate, "run_control_response", lambda *args: dict.fromkeys(evaluate.CONTROL_SETTINGS, 0.))
    monkeypatch.setattr(evaluate, "max_trot_speed", lambda *args, **kwargs: dict(max_trot_speed=3.))
    result = dict(robot="go2", provenance=dict(seeds=[7], settle_s=5.), suites={})
    evaluate.final_controls(go2_cfg(), "cpu", None, 1000, result)
    assert scenes == [("go2", 256, "cpu", 7)]
    assert result["suites"].keys() == evaluate.CONTROL_SETTINGS.keys() and result["max_trot_speed"] == 3.
