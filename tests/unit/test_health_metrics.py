"""Training diagnostics on scripted CPU rollouts and optimizer steps."""

import json
import math
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.rewards import RewardManager
from wtw_isaaclab.envs.state import WtwState
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg
from wtw_isaaclab.learn.health import HealthMetrics
from wtw_isaaclab.learn.runner import Runner


def test_training_rows_and_stale_bootstraps():
    health = HealthMetrics(clip_actions=2.)
    # The last mask entry is an evaluation environment. Two training timeouts
    # are published again on the second step, after the live mask clears.
    published = torch.tensor([False, True, True, True])
    infos = {
        "time_outs": published, "time_outs_live": published,
        "train/health_reset": {"count": 3, "length_sum": torch.tensor(15), "rew_total": torch.tensor(21.)},
        "train/health_step": {"rew_total": torch.tensor(2.)},
    }
    health.step(torch.tensor([[2., -3.], [1., 0.], [-1., 1.]]),
                torch.tensor([[-2., 3.], [1., 0.], [0., 1.]]),
                torch.tensor([[-1., 0.], [1., 2.], [-2., 3.]]),
                torch.tensor([1., 2., 3.]), torch.ones(3, dtype=torch.bool), infos)
    del infos["train/health_reset"]
    infos["time_outs_live"] = torch.tensor([False, False, False, True])
    infos["train/health_step"] = {"rew_total": torch.tensor(5.)}
    health.step(torch.tensor([[-2., 0.], [1., 3.], [0., 1.]]),
                torch.tensor([[1., 0.], [0., 0.], [-4., 1.]]),
                torch.tensor([[0., 0.], [0., 1.], [-5., 0.]]),
                torch.tensor([4., 5., 6.]), torch.zeros(3, dtype=torch.bool), infos)
    assert health.summary() == pytest.approx({
        "clipped_action_share": 4 / 12, "clipped_mean_share": 3 / 12, "saturated_env_share": 3 / 6,
        "action_mean_abs_max": 4, "latent_abs_max": 5, "latent_abs_mean": 15 / 12,
        "step_reward": 3.5, "falls": 1, "timeouts": 2, "episode_length": 5,
        "reset_steps": 1, "stale_timeout_bootstraps": 2, "step/rew_total": 3.5, "episode/rew_total": 7,
    })


def test_minibatches():
    health = HealthMetrics(clip_actions=10.)
    for rate, norm, samples in ((.01, 2., [0., 8.]), (.001, 5., [5., 5.]), (.003, 2., [0., 0.])):
        kl = torch.tensor(samples)
        health.kl(kl, kl.mean())
        health.minibatch(rate, torch.tensor(norm))
    assert health.summary(torch.tensor([1., 2.])) == {
        "learning_rate": .003, "learning_rate_min": .001, "learning_rate_max": .01,
        "kl_mean": 3., "kl_max": 5., "kl_sample_max": 8.,
        "grad_norm": 3., "grad_norm_max": 5., "action_std": 1.5,
    }


def test_empty_or_missing_samples():
    health = HealthMetrics(clip_actions=10.)
    assert health.summary() == {}
    actions = torch.zeros(3, 2)
    infos = {"train/episode": {"rew_total": 123.}, "train/health_step": {"rew_bad": torch.tensor(math.nan)}}
    health.step(actions, actions, actions, torch.ones(3), torch.zeros(3, dtype=torch.bool), infos)
    row = health.summary()
    assert all(math.isfinite(value) for value in row.values())
    assert row["falls"] == row["timeouts"] == row["reset_steps"] == row["stale_timeout_bootstraps"] == 0
    assert "episode_length" not in row and "episode/rew_total" not in row and "step/rew_bad" not in row
    assert "kl_mean" not in row and "grad_norm" not in row and "action_std" not in row


def test_only_evaluation_rows_reset():
    health = HealthMetrics(clip_actions=10.)
    actions = torch.zeros(2, 2)
    infos = {
        "time_outs_live": torch.tensor([False, False, True]),
        "train/health_reset": {"count": torch.tensor(0), "length_sum": torch.tensor(0), "rew_total": torch.tensor(0.)},
    }
    health.step(actions, actions, actions, torch.ones(2), torch.tensor([False, False]), infos)
    row = health.summary()
    assert row["reset_steps"] == row["timeouts"] == 0
    assert "episode_length" not in row and "episode/rew_total" not in row
    # Live timeouts are counted even when publishing bootstraps is disabled.
    infos["time_outs_live"] = torch.tensor([True, False, False])
    infos["train/health_reset"] = {
        "count": torch.tensor(1), "length_sum": torch.tensor(2), "rew_total": torch.tensor(2.),
    }
    health.step(actions, actions, actions, torch.ones(2), torch.tensor([True, False]), infos)
    row = health.summary()
    assert row["reset_steps"] == row["timeouts"] == 1
    assert row["episode_length"] == row["episode/rew_total"] == 2
    assert row["stale_timeout_bootstraps"] == 0


def test_fresh_episode_weighting_and_persistent_legacy_summary(tmp_path):
    """One early fall, two reset-free steps, then four simultaneous timeouts."""
    obs = {key: torch.zeros(5, 2) for key in ("obs", "privileged_obs", "obs_history")}
    infos = {}
    steps = iter(range(1, 9))

    def step(actions):
        i = next(steps)
        timeout = torch.tensor([False] + [i == 4] * 4)
        done = timeout.clone()
        done[0] = i == 1
        rewards = torch.tensor([2. if i == 1 else 0.] + [i] * 4)
        infos["time_outs_live"] = infos["time_outs"] = timeout
        infos["train/health_step"] = {"rew_total": rewards.mean()}
        infos.pop("train/health_reset", None)
        if i in (1, 4):
            count, total = (1, 2.) if i == 1 else (4, 10.)
            infos["train/episode"] = {"rew_total": total}
            infos["train/health_reset"] = {
                "count": count, "length_sum": torch.tensor(i * count), "rew_total": torch.tensor(total * count),
            }
        return obs, rewards, done, infos

    env = SimpleNamespace(num_envs=5, num_train_envs=5, num_obs=2, num_obs_history=2, num_privileged_obs=2,
                          num_actions=2, step=step, reset=lambda: obs, get_observations=lambda: obs)
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    ppo = PPOCfg(num_mini_batches=1, num_learning_epochs=1)
    runner = Runner(env, tmp_path, ac, ppo, RunnerCfg(num_steps_per_env=4, log_freq=1))
    try:
        runner.learn(2)
    finally:
        runner.logger.close()
    row, following = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert row["train/episode/rew_total/mean"] == (2 + 2 + 2 + 10) / 4
    assert row["train/health/episode/rew_total/mean"] == pytest.approx((2 + 4 * 10) / 5)
    assert row["train/health/episode_length/mean"] == pytest.approx((1 + 4 * 4) / 5)
    assert row["train/health/step/rew_total/mean"] == pytest.approx(42 / 20)
    assert row["train/health/step_reward/mean"] == pytest.approx(42 / 20)
    assert row["train/health/falls/mean"] == 1
    assert row["train/health/timeouts/mean"] == 4
    assert row["train/health/reset_steps/mean"] == 2
    assert following["train/episode/rew_total/mean"] == 10
    assert following["train/health/reset_steps/mean"] == 0
    assert "train/health/episode/rew_total/mean" not in following
    assert "train/health/episode_length/mean" not in following
    assert all(math.isfinite(value) for value in following.values())


def test_reward_means_match_training_increments_without_changing_rewards():
    cfg = go1_cfg()
    cfg.reward_scales.termination = -2.
    state = WtwState(**ref.random_inputs(ref.fake_env(6)))
    baseline = deepcopy(state)
    enabled, disabled = RewardManager(cfg, 6), RewardManager(cfg, 6)
    done = torch.tensor([True, False, False, True, True, True])
    for _ in range(2):
        # Read the same pre-step contact history as feet_slip, starting sums from zero.
        increments = RewardManager(cfg, 6)
        increments.compute_reward(deepcopy(state), done)
        means = {}
        reward = enabled.compute_reward(state, done, step_means=means, num_train_envs=4)
        assert torch.equal(reward, disabled.compute_reward(baseline, done))
        assert torch.equal(state.last_contacts, baseline.last_contacts)
        for key, total in enabled.episode_sums.items():
            assert torch.equal(total, disabled.episode_sums[key])
        for key, total in enabled.command_sums.items():
            assert torch.equal(total, disabled.command_sums[key])
        # The combined episode total excludes the separately accumulated termination penalty.
        expected = {f"rew_{key}": value[:4].mean() for key, value in increments.episode_sums.items()}
        torch.testing.assert_close(means, expected, rtol=0, atol=0)
