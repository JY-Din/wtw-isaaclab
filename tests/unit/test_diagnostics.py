"""Frozen rollout reductions on small, scripted training batches."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts import diagnose_checkpoints as driver
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.commands import CommandManager
from wtw_isaaclab.envs.history import ObservationHistory
from wtw_isaaclab.eval.config import RELEASE
from wtw_isaaclab.eval.diagnostics import Diagnostics, legacy_blocks


class Schedule:
    """Feed the per-step, fresh reset and persistent training dictionaries together."""

    def __init__(self, n):
        self.metrics = Diagnostics(n, ["pronk", "trot", "pace", "bound"], clip_actions=2, log_freq=1)
        self.lengths = torch.zeros(n, dtype=torch.long)
        self.sums = {}
        self.infos = {}
        self.step = 0

    def advance(self, values, *, fall=(), timeout=(), category=None, vx=None):
        self.step += 1
        reward = torch.tensor(values, dtype=torch.float32)
        n = len(reward)
        terms = dict(total=reward, dof_pos_limits=-reward, collision=-2 * reward, tracking_lin_vel=3 * reward)
        self.lengths += 1
        for k, v in terms.items():
            self.sums.setdefault(k, torch.zeros_like(v)).add_(v)
        self.infos["train/health_step"] = {f"rew_{k}": v.mean() for k, v in terms.items()}
        self.infos.setdefault("train/episode", {f"rew_{k}": 0. for k in terms})
        live = torch.tensor([i in timeout for i in range(n)])
        self.infos["time_outs_live"] = live
        done = live | torch.tensor([i in fall for i in range(n)])
        self.infos.pop("train/health_reset", None)
        if done.any():
            self.infos["time_outs"] = live
            self.infos["train/episode"] = {f"rew_{k}": v[done].mean() for k, v in self.sums.items()}
            self.infos["train/health_reset"] = dict(
                count=int(done.sum()), length_sum=self.lengths[done].sum(),
                **{f"rew_{k}": v[done].sum() for k, v in self.sums.items()})
        actions = torch.zeros(n, 2)
        actions[0, 0] = -2  # Exactly at clip counts.
        if n > 1 and self.step <= 2:
            actions[1] = 3
        self.metrics.step(actions, 2 * actions, torch.full_like(actions, -self.step), reward, done, self.infos,
                          category=torch.tensor(category or [0] * n), vx=torch.tensor(vx or [0.] * n),
                          lengths=self.lengths, episode_sums=self.sums, terms=terms)
        self.lengths[done] = 0
        for v in self.sums.values():
            v[done] = 0


def test_three_reductions_and_cohorts():
    # The first fall contributes 2. The next five episodes each contribute 10.
    # The logger repeats 2 on both reset-free steps before it sees the group of five.
    batch = Schedule(5)
    batch.advance([2, 1, 1, 1, 1], fall=[0])
    batch.advance([4, 2, 2, 2, 2])
    batch.advance([3, 3, 3, 3, 3])
    batch.advance([3, 4, 4, 4, 4], timeout=range(5))
    row = batch.metrics.summary()
    rates, episodes = row["all_steps"], row["episodes"]
    assert rates["rew_total"] == pytest.approx(52 / 20)
    assert episodes["rew_total"] == pytest.approx(52 / 6)
    assert row["legacy"][0]["train/episode/rew_total/mean"] == (2 + 2 + 2 + 10) / 4
    assert rates["rew_collision"] == pytest.approx(-104 / 20)
    assert episodes["rew_collision"] == pytest.approx(-104 / 6)
    assert row["legacy"][0]["train/episode/rew_collision/mean"] == -8
    assert rates["clipped_action_share"] == pytest.approx(8 / 40)
    assert rates["saturated_env_share"] == pytest.approx(6 / 20)
    assert rates["majority_saturated_env_share"] == 1 / 5  # Exactly half does not qualify.
    assert rates["action_mean_abs_max"] == 6 and rates["latent_abs_max"] == 4
    assert episodes["falls"] == 1 and episodes["timeouts"] == 5
    assert episodes["falls_per_1000_episodes"] == 1000 / 6
    assert episodes["episode_length"] == 20 / 6
    first, later = row["cohorts"]["first"], row["cohorts"]["later"]
    assert first["falls"] == 1 and first["timeouts"] == 4 and first["episode_length"] == 17 / 5
    assert first["rew_total"] == 42 / 5 and first["falls_per_1000_episodes"] == 200
    assert later["falls"] == 0 and later["timeouts"] == 1 and later["episode_length"] == 3
    assert later["rew_total"] == 10 and later["falls_per_1000_episodes"] == 0
    json.dumps(row, allow_nan=False)


def test_previous_outcome():
    # Env 0 times out, falls three times, then times out. Env 1 falls and
    # times out twice. Env 2 times out then falls. Steps 2 and 5 have stale timeouts.
    batch = Schedule(3)
    batch.advance([1] * 3, fall=[1], timeout=[0])
    batch.advance([1] * 3)
    batch.advance([1] * 3, fall=[0], timeout=[2])
    batch.advance([1] * 3, fall=[0], timeout=[1])
    batch.advance([1] * 3)
    batch.advance([1] * 3, fall=[0, 2], timeout=[1])
    batch.advance([1] * 3, timeout=[0])
    assert batch.metrics.summary()["previous_outcome"] == {
        "after_fall": dict(episodes=4, falls=2, timeouts=2, falls_per_1000_episodes=500, episode_length=7 / 4),
        "after_timeout": dict(episodes=3, falls=2, timeouts=1, falls_per_1000_episodes=2000 / 3, episode_length=7 / 3),
    }


def test_fall_length_hist():
    # Absolute fall steps per environment. The last four time out at step 1.
    # Together these cover both sides of every length boundary.
    fall_steps = ([10, 21, 82], [10, 31, 152], [20, 51], [30, 76], [300, 301], [301], [46], [61], [121], [302])
    batch = Schedule(10)
    for step in range(1, 303):
        batch.advance([1] * 10, fall=[i for i, steps in enumerate(fall_steps) if step in steps],
                      timeout=range(6, 10) if step == 1 else ())
    bins = ("1-10", "11-20", "21-30", "31-45", "46-60", "61-120", "121-300", "301+")
    assert batch.metrics.summary()["fall_length_hist"] == {
        "first": dict(zip(bins, (2, 1, 1, 0, 0, 0, 1, 1), strict=True)),
        "after_fall": dict(zip(bins, (1, 1, 1, 1, 1, 1, 1, 0), strict=True)),
        "after_timeout": dict(zip(bins, (0, 0, 0, 1, 1, 1, 0, 1), strict=True)),
    }


def test_falls_per_env():
    batch = Schedule(21)
    for step in range(1, 51):
        batch.advance([1] * 21, fall=[i for i, n in enumerate((50, 49, 20, 19, 5, 4, 2, 1)) if step <= n])
        if step in (4, 8, 12, 16):
            batch.advance([1] * 21, timeout=[2])  # 20 falls, but never five in a row.
        if step == 25:
            batch.advance([1] * 21, timeout=[0])  # The runner-up has the longest streak.
    batch.advance([1] * 21, timeout=range(21))
    assert batch.metrics.summary()["falls_per_env"] == {
        "counts": {"0": 13, "1": 1, "2-4": 2, "5-19": 2, "20-49": 2, "50+": 1},
        "top_1pct_share": 50 / 150, "top_5pct_share": 99 / 150,
        "longest_run": 49, "envs_with_run_ge_5": 4,
    }


def test_by_episode_step():
    # Env 0 clips one action every step, env 1 clips both on two of its four
    # first-episode steps (not a majority), and env 2 never clips.
    batch = Schedule(3)
    for step in range(1, 69):
        batch.advance([1] * 3, fall={5: [0], 7: [0], 30: [2]}.get(step, ()), timeout=[1] if step == 4 else ())
    empty = dict(clipped_action_share=None, majority_saturated_env_share=None,
                 null_reasons=dict(clipped_action_share="no steps", majority_saturated_env_share="no steps"))
    zero = dict(clipped_action_share=0, majority_saturated_env_share=0)
    assert batch.metrics.summary()["by_episode_step"] == {
        "first": {
            "1-5": dict(clipped_action_share=9 / 28, majority_saturated_env_share=1 / 3),
            "6-30": zero, "31-60": empty, "61+": empty,
        },
        # Env 0 contributes 2 + 61 steps and env 2 contributes 38, including unfinished episodes.
        "after_fall": {
            "1-5": dict(clipped_action_share=7 / 24, majority_saturated_env_share=1 / 2),
            "6-30": dict(clipped_action_share=25 / 100, majority_saturated_env_share=1 / 2),
            "31-60": dict(clipped_action_share=30 / 76, majority_saturated_env_share=1 / 2),
            "61+": dict(clipped_action_share=1 / 2, majority_saturated_env_share=1),
        },
        "after_timeout": {"1-5": zero, "6-30": zero, "31-60": zero, "61+": zero},
    }


def test_existing_sections_unchanged():
    batch = Schedule(4)
    batch.advance([1] * 4, fall=range(4), category=range(4), vx=[0, 1, 2, 3])
    batch.advance([3] * 4, timeout=range(4), category=range(4), vx=[0, 1, 2, 3])
    row = batch.metrics.summary()
    terms = dict(rew_dof_pos_limits=-2, rew_collision=-4, rew_tracking_lin_vel=6)
    stratum = dict(falls=1, timeouts=1, falls_per_1000_episodes=500, episode_length=1, env_steps=2, **terms)
    expected = dict(
        all_steps=dict(clipped_action_share=3 / 8, saturated_env_share=1 / 2, majority_saturated_env_share=1 / 2,
                       action_mean_abs_max=6, latent_abs_max=2, rew_total=2, **terms),
        episodes=dict(falls=4, timeouts=4, falls_per_1000_episodes=500, episode_length=1, rew_total=2, **terms),
        cohorts=dict(
            first=dict(falls=4, timeouts=0, falls_per_1000_episodes=1000, episode_length=1, rew_total=1,
                       rew_dof_pos_limits=-1, rew_collision=-2, rew_tracking_lin_vel=3),
            later=dict(falls=0, timeouts=4, falls_per_1000_episodes=0, episode_length=1, rew_total=3,
                       rew_dof_pos_limits=-3, rew_collision=-6, rew_tracking_lin_vel=9),
        ),
        strata=dict(category=dict.fromkeys(("pronk", "trot", "pace", "bound"), stratum),
                    abs_vx_m_s={"below_1": stratum, "1_to_2": stratum,
                                "2_and_above": dict(stratum, falls=2, timeouts=2, env_steps=4)}),
        legacy=[{"train/episode/rew_total/mean": 2, "train/episode/rew_dof_pos_limits/mean": -2,
                 "train/episode/rew_collision/mean": -4, "train/episode/rew_tracking_lin_vel/mean": 6,
                 "start_step": 1, "steps": 2, "partial": True}],
    )
    assert {key: row[key] for key in expected} == expected


def test_legacy_windows_and_partial_tail():
    rows = legacy_blocks([{"rew_total": x} for x in [2.] * 12 + [6.] * 36 + [7.] * 48 + [8.]], log_freq=2)
    assert [r["steps"] for r in rows] == [48, 48, 1]
    assert [r["partial"] for r in rows] == [False, False, True]
    assert [r["train/episode/rew_total/mean"] for r in rows] == [5., 7., 8.]


def test_command_change_and_empty_strata():
    batch = Schedule(2)
    batch.advance([2, 4], category=[0, 1], vx=[.25, 1.])
    batch.advance([6, 8], category=[1, 1], vx=[-2., -1.99], fall=[0], timeout=[1])
    row = batch.metrics.summary()
    gait, speed = row["strata"]["category"], row["strata"]["abs_vx_m_s"]
    assert gait["pronk"]["env_steps"] == 1 and gait["pronk"]["rew_tracking_lin_vel"] == 6
    assert gait["pronk"]["falls_per_1000_episodes"] is None
    assert gait["trot"]["rew_dof_pos_limits"] == -(4 + 6 + 8) / 3
    assert gait["trot"]["rew_collision"] == -2 * (4 + 6 + 8) / 3
    assert gait["trot"]["falls_per_1000_episodes"] == 500 and gait["trot"]["episode_length"] == 2
    assert speed["below_1"]["rew_dof_pos_limits"] == -2
    assert speed["1_to_2"]["rew_dof_pos_limits"] == -6 and speed["1_to_2"]["timeouts"] == 1
    assert speed["2_and_above"]["falls_per_1000_episodes"] == 1000
    assert speed["2_and_above"]["episode_length"] == 2
    assert gait["pace"]["rew_collision"] is None and gait["pace"]["episode_length"] is None
    assert gait["pace"]["null_reasons"]["rew_collision"] == "no steps"
    assert row["cohorts"]["later"]["rew_total"] is None
    assert row["cohorts"]["later"]["null_reasons"]["rew_total"] == "no completed episodes"


def test_no_resets_and_nonfinite_measurements():
    batch = Schedule(1)
    batch.advance([float("inf")])
    row = batch.metrics.summary()
    assert row["episodes"]["episode_length"] is None and row["episodes"]["falls"] == 0
    assert row["all_steps"]["rew_total"] is None
    assert row["all_steps"]["null_reasons"]["rew_total"] == "non-finite measurement"
    assert row["strata"]["category"]["pronk"]["rew_tracking_lin_vel"] is None
    for group in row["previous_outcome"].values():
        assert group["episodes"] == group["falls"] == group["timeouts"] == 0
        assert group["episode_length"] is group["falls_per_1000_episodes"] is None
        assert group["null_reasons"] == dict(episode_length="no completed episodes",
                                             falls_per_1000_episodes="no completed episodes")
    falls = row["falls_per_env"]
    assert falls["counts"]["0"] == 1 and falls["longest_run"] == falls["envs_with_run_ge_5"] == 0
    assert falls["top_1pct_share"] is falls["top_5pct_share"] is None
    assert falls["null_reasons"] == dict(top_1pct_share="no falls", top_5pct_share="no falls")
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("frozen", [False, True])
def test_freeze_curriculum_only_suppresses_weight_updates(frozen):
    manager = CommandManager(go1_cfg(), 1)
    assert not manager.freeze_curriculum
    manager.freeze_curriculum = frozen
    # Success adds 0.2 for the cell and 0.2 for its neighborhood, including itself.
    grid = manager.curricula[0]
    grid.weights[0] = 0.5
    before = grid.weights.copy()
    sums = {"tracking_lin_vel": torch.tensor([10.0])}
    manager.resample(torch.tensor([0]), sums)
    if frozen:
        assert (grid.weights == before).all()
    else:
        assert grid.weights[0] == pytest.approx(0.9)
    assert manager.commands[0, 4] > 0
    assert sums["tracking_lin_vel"].item() == 0


def test_snapshot_is_after_resampling_and_before_reset():
    def compute(state):
        manager.episode_sums["total"] += 2
        return torch.tensor([2.])

    manager = SimpleNamespace(compute_reward=compute, episode_sums={"total": torch.tensor([3.])},
                              reward_functions={"collision": lambda state, cfg: torch.tensor([2.])},
                              reward_scales={"collision": -.1}, cfg=None)
    env = SimpleNamespace(reward_manager=manager, commands=torch.zeros(1, 15), env_command_categories=[0],
                          device="cpu", episode_length_buf=torch.tensor([500]))
    with driver.reward_snapshot(env) as data:
        env.commands[:, 0] = -2.
        env.env_command_categories[0] = 3
        manager.compute_reward(env)
        env.commands.zero_()
        env.env_command_categories[0] = 1
        env.episode_length_buf.zero_()
        manager.episode_sums["total"].zero_()
    assert manager.compute_reward is compute
    assert data["vx"].item() == -2 and data["category"].item() == 3 and data["lengths"].item() == 500
    assert data["terms"]["collision"].item() == pytest.approx(-.2)
    assert data["episode_sums"]["total"].item() == 5


@pytest.mark.parametrize("history", ["keep", "clear"])
def test_rollout_next_policy_input(history):
    # A fall, a timeout and one continuing row. Check both the next policy
    # input and the live history after the final step.
    buffer = ObservationHistory(3, num_obs=1, num_observation_history=2)
    zeros = torch.zeros(3)
    actions = torch.zeros(3, 2)
    env = Mock(num_envs=3, category_names=[], curricula=[], wtw=go1_cfg(), device="cpu", history=buffer,
               episode_length_buf=torch.ones(3, dtype=torch.long), max_episode_length=100,
               env_command_categories=[0] * 3, commands=torch.zeros(3, 15))
    env.wtw.env.reset_history_on_episode_reset = history == "clear"
    env.reward_manager = SimpleNamespace(compute_reward=lambda state: zeros, reward_functions={},
                                         episode_sums={"total": zeros})

    def observe():
        return {"obs_history": buffer.update(torch.ones(3, 1))}

    def step(actions):
        reward = env.reward_manager.compute_reward(env)
        infos = {"train/episode": {}, "time_outs_live": torch.tensor([False, True, False]),
                 "train/health_reset": dict(count=2, length_sum=torch.tensor(2))}
        dones = torch.tensor([True, True, False])
        if env.wtw.env.reset_history_on_episode_reset:
            buffer.reset_idx(dones.nonzero().flatten())
        return observe(), reward, dones, infos

    env.get_observations.side_effect = observe
    env.step.side_effect = step
    policy = Mock(return_value=actions, action_mean=actions, latent=actions)
    driver.rollout(env, policy, {"distribution": {}}, 2, 1)
    initial, following = [call.args[0]["obs_history"].tolist() for call in policy.call_args_list]
    assert initial == [[0, 1]] * 3
    assert following == ([[0, 1], [0, 1], [1, 1]] if history == "clear" else [[1, 1]] * 3)
    assert buffer.obs_history.tolist() == following


def test_release_has_only_mean_arm():
    policy = driver.load_policy(f"{RELEASE}:last", "both")
    assert policy.iteration is None and policy.arms == ("mean",)
    with pytest.raises(FileNotFoundError, match="Available iterations: none"):
        driver.load_policy(f"{RELEASE}:400", "both")
