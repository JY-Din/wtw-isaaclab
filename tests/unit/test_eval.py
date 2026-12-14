"""CPU checks for WTW evaluation and first-episode masking."""

import json
import math
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import yaml

from test_vec_env import FakeEnv
from wtw_isaaclab.config.wtw_cfg import go1_cfg, mini_cheetah_cfg
from wtw_isaaclab.envs import rewards
from wtw_isaaclab.envs.commands import _DIMENSIONS
from wtw_isaaclab.eval.acceptance import CHECKS, SUITES, evaluate_checks, overall_pass
from wtw_isaaclab.eval.commands import INDEX, standard_command
from wtw_isaaclab.eval.config import RELEASE, evaluation_cfg
from wtw_isaaclab.eval.metrics import EpisodeMetrics
from wtw_isaaclab.eval.policy import load_jit_policy
from wtw_isaaclab.eval.rollout import run_fixed_command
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
    original.commands.aux_reward_coef_range = [0., 0.2]
    (tmp_path / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(original)))
    cfg, meta = evaluation_cfg(tmp_path, "mini_cheetah", 5, pretrained=False)
    assert not meta["ignored_keys"] and cfg.control.control_type == "P"
    assert json.loads(json.dumps(meta)) == meta
    assert standard_command("trot", 1, cfg=cfg)[-1].item() == pytest.approx(0.1)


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


def test_tracking():
    env = state()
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


@pytest.mark.parametrize("robot,total", [("go1", 23), ("mini_cheetah", 10)])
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
        return {}, None, done, {"time_outs": done}

    env.step = step
    assert run_fixed_command(env, policy, command, 4, 0)["steps"] == 4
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
