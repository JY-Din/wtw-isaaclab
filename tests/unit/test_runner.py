import json
import math
import os
import pickle
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.commands import CommandManager
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg
from wtw_isaaclab.learn.logger import load_pkl_stream
from wtw_isaaclab.learn.runner import Runner


class FakeEnv:
    num_envs = num_train_envs = 8
    num_obs, num_privileged_obs, num_obs_history, num_actions = 4, 2, 8, 3
    max_episode_length = 5
    dt = 0.02
    category_names = ("trot", "pronk", "bound", "pace")

    def __init__(self):
        self.curricula = [SimpleNamespace(weights=np.zeros(8), grid=np.arange(8)[None, :])
                          for _ in self.category_names]
        self.actions = []
        self.rng = torch.Generator().manual_seed(55)

    def reset(self):
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.episode_rewards = torch.zeros(self.num_envs)
        self.history = torch.randn(self.num_envs, self.num_obs_history, generator=self.rng)
        return self.get_observations()

    def get_observations(self):
        return {"obs_history": self.history, "privileged_obs": self.history[:, :2],
                "obs": self.history[:, -self.num_obs:]}

    def distribution(self):
        dist = {}
        for name, curriculum in zip(self.category_names, self.curricula, strict=True):
            dist[f"weights_{name}"] = curriculum.weights
            dist[f"grid_{name}"] = curriculum.grid
        return dist

    def step(self, actions):
        self.actions.append(actions.clone())
        self.episode_length_buf += 1
        timeout = self.episode_length_buf > self.max_episode_length
        done = timeout | (actions[:, 0] > 1.0)
        rewards = 1.0 - actions.square().mean(-1)
        self.episode_rewards += rewards
        train_done = done[:self.num_train_envs].nonzero().flatten()
        health = {"train/health_step": {"rew_total": rewards[:self.num_train_envs].mean()}}
        if len(train_done):
            health["train/health_reset"] = {
                "count": len(train_done), "length_sum": self.episode_length_buf[train_done].sum(),
                "rew_total": self.episode_rewards[train_done].sum(),
            }
        self.episode_rewards[done] = 0
        self.episode_length_buf[done] = 0
        self.history = torch.randn(self.history.shape, generator=self.rng) + rewards[:, None]
        for i, curriculum in enumerate(self.curricula):
            curriculum.weights = np.resize(rewards.numpy(), curriculum.weights.shape) + i
        infos = {**health, "time_outs": timeout, "time_outs_live": timeout, "env_bins": actions[:, 0].abs().long(),
                 "train/episode": {"rew_tracking_lin_vel": rewards.mean()},
                 "eval/episode": {"rew_total": rewards.max()}, "curriculum": True,
                 "curriculum/distribution": self.distribution()}
        return self.get_observations(), rewards, done, infos


def assert_restored(runner, state, distribution):
    torch.testing.assert_close(runner.alg.actor_critic.state_dict(), state)
    for name, curriculum in zip(runner.env.category_names, runner.env.curricula, strict=True):
        np.testing.assert_array_equal(curriculum.weights, distribution[f"weights_{name}"])


def test_runner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "run"
    with ref.learner(tiny=True) as wtw:
        wtw.RunnerArgs.num_steps_per_env = 3
        wtw.RunnerArgs.save_interval = wtw.RunnerArgs.log_freq = 2
        wtw.RunnerArgs.save_video_interval = 0
        wtw.PPO_Args.num_learning_epochs = wtw.PPO_Args.num_mini_batches = 2
        configs = (ACCfg(**ref.fields(wtw.AC_Args)), PPOCfg(**ref.fields(wtw.PPO_Args)),
                   RunnerCfg(**ref.fields(wtw.RunnerArgs), health_metrics=False))
        torch.manual_seed(15)
        gold = wtw.Runner(FakeEnv())
        torch.manual_seed(15)
        runner = Runner(FakeEnv(), run, *configs)
        runner.alg.actor_critic.load_state_dict(gold.alg.actor_critic.state_dict())
        logger = wtw.logger
        torch.manual_seed(31)
        gold.learn(3, init_at_random_ep_len=True, curriculum_dump_freq=2)

    stored, saved = [], []
    store, save = runner.logger.store_metrics, runner._save

    def record(prefix=None, **values):
        stored.append((prefix, {k: float(v) for k, v in values.items()}))
        store(prefix, **values)

    def checkpoint(it):
        saved.append(f"checkpoints/ac_weights_{it:06d}.pt")
        save(it)

    monkeypatch.setattr(runner.logger, "store_metrics", record)
    monkeypatch.setattr(runner, "_save", checkpoint)
    torch.manual_seed(31)
    runner.learn(3, init_at_random_ep_len=True, curriculum_dump_freq=2)
    model = runner.alg.actor_critic
    torch.testing.assert_close(model.state_dict(), gold.alg.actor_critic.state_dict())
    torch.testing.assert_close(runner.env.actions, gold.env.actions)
    torch.testing.assert_close(runner.env.episode_length_buf, gold.env.episode_length_buf)
    for (prefix, actual), (key, expected) in zip(stored, logger.metrics, strict=True):
        assert prefix == key
        for timing in ("time_iter", "time_elapsed"):
            actual.pop(timing, None)
            expected.pop(timing, None)
        torch.testing.assert_close(actual, expected)

    assert saved == [path for path, _ in logger.checkpoints]
    for path, state in logger.checkpoints:
        torch.testing.assert_close(torch.load(run / path, weights_only=True), state)
    folder = run / "checkpoints"
    adapt = torch.jit.load(str(folder / "adaptation_module_latest.jit"))
    body = torch.jit.load(str(folder / "body_latest.jit"))
    ob = runner.env.get_observations()
    h = ob["obs_history"].clone()
    with torch.inference_mode():
        torch.testing.assert_close(model.act_student(h), body(torch.cat((h, adapt(h)), -1)))
        torch.testing.assert_close(runner.get_inference_policy()(ob), model.act_student(h))
        torch.testing.assert_close(runner.get_expert_policy()(ob), model.act_teacher(h, ob["privileged_obs"]))

    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["iterations"] for row in rows] == [0, 2]
    tb = EventAccumulator(str(run / "tb")).Reload()
    assert set(tb.Tags()["scalars"]) == set(rows[0])
    for key in rows[0]:
        events = tb.Scalars(key)
        assert [event.step for event in events] == [0, 2]
        torch.testing.assert_close(torch.tensor([event.value for event in events]),
                                   torch.tensor([row[key] for row in rows], dtype=torch.float32))
    assert yaml.safe_load((run / "parameters.yaml").read_text())["RunnerArgs"] == asdict(configs[2])
    start = 0
    for row, counters in zip(rows, logger.summaries, strict=True):
        assert counters.items() <= row.items()
        stop = (counters["iterations"] + 1) * (2 * runner.num_steps_per_env + 1)
        samples = {}
        for prefix, values in logger.metrics[start:stop]:
            for key, value in values.items():
                name = f"{prefix}/{key}" if prefix else key
                samples.setdefault(f"{name}/mean", []).append(value)
        for key, values in samples.items():
            torch.testing.assert_close(row[key], sum(values) / len(values))
        start = stop

    records = load_pkl_stream(run / "curriculum/distribution.pkl")
    torch.testing.assert_close(records, [obj for path, obj in logger.records if path.endswith("distribution.pkl")])
    assert [r["iteration"] for r in records] == [0, 2]
    assert not (run / "curriculum/info.pkl").exists()
    resumed = Runner(FakeEnv(), tmp_path / "resumed", *configs)
    resumed.load(run)
    assert_restored(resumed, model.state_dict(), records[-1]["distribution"])
    assert resumed.current_learning_iteration == 3
    resumed.learn(1)
    assert resumed.current_learning_iteration == 4
    resumed.load(folder / "ac_weights_000000.pt", load_curriculum=False)
    assert resumed.current_learning_iteration == 1
    torch.testing.assert_close(resumed.alg.actor_critic.state_dict(), logger.checkpoints[0][1])
    resumed.logger.close()
    runner.learn(1)
    assert runner.current_learning_iteration == 4
    assert runner.tot_timesteps == 96
    assert (folder / "ac_weights_000003.pt").exists()
    runner.logger.close()


def test_health_metrics_bit_identity(tmp_path, monkeypatch):
    """Even timing keys must match when the runner reads the same clock."""
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    ppo = PPOCfg(num_mini_batches=2, num_learning_epochs=2)

    def train(enabled):
        torch.manual_seed(91)
        clock = iter([0., 1.25, 3., 4.5])
        monkeypatch.setattr("wtw_isaaclab.learn.runner.time", SimpleNamespace(perf_counter=clock.__next__))
        cfg = RunnerCfg(num_steps_per_env=6, log_freq=1, health_metrics=enabled)
        run = tmp_path / str(enabled)
        runner = Runner(FakeEnv(), run, ac, ppo, cfg)
        try:
            runner.learn(3, init_at_random_ep_len=True)
        finally:
            runner.logger.close()
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        alg = runner.alg
        assert alg.learning_rate == alg.optimizer.param_groups[0]["lr"]
        return alg.actor_critic.state_dict(), alg.learning_rate, torch.get_rng_state(), rows

    model, rate, rng, rows = train(True)
    baseline, base_rate, base_rng, base_rows = train(False)
    assert model.keys() == baseline.keys()
    for name, value in model.items():
        assert torch.equal(value.view(torch.uint8), baseline[name].view(torch.uint8)), name
    assert rate.hex() == base_rate.hex()
    assert torch.equal(rng, base_rng)
    assert len(rows) == len(base_rows) == 3
    keys = {
        "learning_rate", "learning_rate_min", "learning_rate_max", "kl_mean", "kl_max", "kl_sample_max",
        "grad_norm", "grad_norm_max", "action_std", "clipped_action_share", "clipped_mean_share",
        "saturated_env_share", "action_mean_abs_max", "latent_abs_max", "latent_abs_mean", "step_reward",
        "falls", "timeouts", "episode_length", "reset_steps", "stale_timeout_bootstraps",
        "step/rew_total", "episode/rew_total",
    }
    for row, original in zip(rows, base_rows, strict=True):
        assert not any(key.startswith("train/health/") for key in original)
        health = {key: value for key, value in row.items() if key.startswith("train/health/")}
        assert health.keys() == {f"train/health/{key}/mean" for key in keys}
        assert all(math.isfinite(value) for value in health.values())
        assert health["train/health/step_reward/mean"] == health["train/health/step/rew_total/mean"]
        legacy = {key: value for key, value in row.items() if key not in health}
        assert json.dumps(legacy) == json.dumps(original)
    assert rows[-1]["train/health/learning_rate/mean"] == rate
    assert rows[-1]["train/health/action_std/mean"] == model["std"].mean().item()


def test_reference_resume(tmp_path, capsys):
    env = FakeEnv()
    env.num_obs, env.num_obs_history, env.num_actions = 70, 2100, 12
    commands = CommandManager(go1_cfg(), env.num_envs)
    env.curricula, env.category_names = commands.curricula, commands.category_names
    runner = Runner(env, tmp_path, ACCfg(), PPOCfg(), RunnerCfg())
    runner.load(ref.WTW_RUN)
    assert "estimated cumulative timesteps" in capsys.readouterr().out
    state = torch.load(ref.WTW_RUN / "checkpoints/ac_weights_last.pt", map_location="cpu", weights_only=True)
    last = load_pkl_stream(ref.WTW_RUN / "curriculum/distribution.pkl")[-1]
    assert_restored(runner, state, last["distribution"])
    assert runner.current_learning_iteration == last["iteration"] + 1
    runner.logger.close()


@pytest.fixture
def tiny_runner(tmp_path):
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    ppo = PPOCfg(num_mini_batches=1, num_learning_epochs=1)
    runner = Runner(FakeEnv(), tmp_path, ac, ppo, RunnerCfg(num_steps_per_env=3))
    try:
        yield runner
    finally:
        runner.logger.close()


@pytest.mark.parametrize("iterations,expected", [(4, [0, 2, 3]), (5, [0, 2, 4])])
def test_final_curriculum(tiny_runner, iterations, expected):
    tiny_runner.learn(iterations, curriculum_dump_freq=2)
    records = load_pkl_stream(tiny_runner.run_dir / "curriculum/distribution.pkl")
    assert [r["iteration"] for r in records] == expected
    torch.testing.assert_close(records[-1]["distribution"], tiny_runner.env.distribution())


def test_checkpoint_publication_order(tiny_runner, monkeypatch):
    folder = tiny_runner.run_dir / "checkpoints"
    published = []
    replace = os.replace

    def publish(temp, destination):
        assert temp.parent == destination.parent == folder
        assert temp.stem == destination.stem  # Torch uses this name inside the archive.
        assert not temp.match("ac_weights_*.pt")
        published.append(destination.name)
        replace(temp, destination)

    monkeypatch.setattr(os, "replace", publish)
    tiny_runner._save(400)
    assert published == [
        "ac_weights_000400.pt", "ac_weights_000400.json", "adaptation_module_latest.jit",
        "body_latest.jit", "ac_weights_last.pt", "ac_weights_last.json",
    ]


def test_interrupted_checkpoint(tiny_runner, monkeypatch):
    runner = tiny_runner
    runner._save(0)
    folder = runner.run_dir / "checkpoints"
    original = {path.name: path.read_bytes() for path in folder.iterdir()}
    with torch.no_grad():
        for parameter in runner.alg.actor_critic.parameters():
            parameter.add_(1)
    script = torch.jit.script
    calls = 0

    def interrupted(module):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("body export interrupted")
        return script(module)

    monkeypatch.setattr(torch.jit, "script", interrupted)
    with pytest.raises(OSError, match="body export interrupted"):
        runner._save(400)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == original
    runner.load(runner.run_dir, load_curriculum=False)
    assert runner.current_learning_iteration == 1
    adapt = torch.jit.load(str(folder / "adaptation_module_latest.jit"))
    body = torch.jit.load(str(folder / "body_latest.jit"))
    history = runner.env.history
    torch.testing.assert_close(body(torch.cat((history, adapt(history)), -1)),
                               runner.alg.actor_critic.act_student(history))


def test_latest_curriculum_cutoff(tiny_runner):
    runner = tiny_runner
    runner._save(400)
    for it in (0, 500):
        for curriculum in runner.env.curricula:
            curriculum.weights.fill(it / 500)
        runner.logger.append_pkl("curriculum/distribution.pkl",
                                 {"iteration": it, "distribution": runner.env.distribution()})
    latest = runner.run_dir / "checkpoints/ac_weights_last.pt"
    for path in (runner.run_dir, latest):
        runner.load(path)
        assert runner.current_learning_iteration == 401
        assert runner.restored_distribution_iteration == 0
        for curriculum in runner.env.curricula:
            np.testing.assert_array_equal(curriculum.weights, np.zeros(8))
    latest.with_suffix(".json").unlink()
    runner.load(runner.run_dir)
    assert runner.current_learning_iteration == 401
    assert runner.restored_distribution_iteration == 500
    for curriculum in runner.env.curricula:
        np.testing.assert_array_equal(curriculum.weights, np.ones(8))


@pytest.mark.parametrize("error", ["grid", "shape", "missing_grid", "missing_weights", "missing_category"])
def test_incompatible_curriculum(tiny_runner, error):
    distribution = tiny_runner.env.distribution()
    distribution["weights_trot"] = np.ones(8)
    if error == "grid":
        distribution["grid_pace"] = distribution["grid_pace"] * 2
    if error == "shape":
        distribution["weights_pace"] = np.ones((1, 8))
    if error in ("missing_grid", "missing_category"):
        del distribution["grid_pace"]
    if error in ("missing_weights", "missing_category"):
        del distribution["weights_pace"]
    with pytest.raises(ValueError, match="pace"):
        tiny_runner._restore_curriculum([{"iteration": 0, "distribution": distribution}], cutoff=0)
    assert tiny_runner.restored_distribution_iteration is None
    for curriculum in tiny_runner.env.curricula:
        np.testing.assert_array_equal(curriculum.weights, np.zeros(8))


def test_eval_rows_and_optional_infos(tmp_path):
    class MixedEnv(FakeEnv):
        num_train_envs = 6

        def step(self, actions):
            data, rewards, dones, infos = super().step(actions)
            return data, rewards, dones, infos if len(self.actions) == 1 else {}

    torch.manual_seed(72)
    env = MixedEnv()
    runner = Runner(env, tmp_path, ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8],
                                        adaptation_module_branch_hidden_dims=[8]),
                    PPOCfg(num_mini_batches=1, num_learning_epochs=1), RunnerCfg(num_steps_per_env=2))
    expected = runner.alg.actor_critic.act_student(env.history[6:])
    runner.learn(1)
    torch.testing.assert_close(env.actions[0][6:], expected)
    assert runner.alg.storage.rewards.shape == (2, 6, 1)
    assert runner.alg.storage.env_bins[1].count_nonzero() == 0
    assert not (tmp_path / "curriculum/distribution.pkl").exists()
    runner.logger.close()


def test_historical_resume_and_sample_counts(tmp_path, capsys):
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    ppo = PPOCfg(num_mini_batches=1, num_learning_epochs=1)
    run = tmp_path / "parent"
    parent = Runner(FakeEnv(), run, ac, ppo, RunnerCfg(num_steps_per_env=3, save_interval=1))
    parent.learn(3, curriculum_dump_freq=2)
    parent.logger.close()
    records = load_pkl_stream(run / "curriculum/distribution.pkl")
    env = FakeEnv()
    env.num_envs = env.num_train_envs = 6
    for curriculum in env.curricula:
        curriculum.weights = np.ones(8)
    child = Runner(env, tmp_path / "child", ac, ppo, RunnerCfg(num_steps_per_env=2))
    try:
        folder = run / "checkpoints"
        for checkpoint in (run, folder / "ac_weights_last.pt"):
            child.load(checkpoint)
            assert (child.current_learning_iteration, child.tot_timesteps) == (3, 72)
            assert child.restored_distribution_iteration == 2
        path = folder / "ac_weights_000001.pt"
        child.load(path)
        assert_restored(child, torch.load(path, weights_only=True), records[0]["distribution"])
        assert child.restored_distribution_iteration == 0
        assert (child.current_learning_iteration, child.tot_timesteps) == (2, 48)
        child.learn(1)
        assert child.tot_timesteps == 60
        (run / "curriculum/distribution.pkl").write_bytes(pickle.dumps(records[1]))
        path.with_suffix(".json").unlink()
        with pytest.warns(UserWarning, match="initial weights"):
            child.load(path)
        assert "estimated cumulative timesteps 24" in capsys.readouterr().out
        assert child.restored_distribution_iteration is None
        for curriculum in env.curricula:
            np.testing.assert_array_equal(curriculum.weights, np.ones(8))
    finally:
        child.logger.close()


def test_load_resets_both_optimizers(tmp_path):
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    ppo = PPOCfg(num_mini_batches=1, num_learning_epochs=1, adaptation_module_learning_rate=.002)
    used = Runner(FakeEnv(), tmp_path / "used", ac, ppo, RunnerCfg(num_steps_per_env=3))
    used.learn(2)
    assert used.alg.learning_rate != ppo.learning_rate
    path = used.run_dir / "checkpoints/ac_weights_000000.pt"
    used.load(path)
    fresh = Runner(FakeEnv(), tmp_path / "fresh", ac, ppo,
                   RunnerCfg(num_steps_per_env=3, resume=True, resume_path=str(path)))
    try:
        assert used.alg.learning_rate == fresh.alg.learning_rate == ppo.learning_rate
        for name in ("optimizer", "adaptation_module_optimizer"):
            optimizer = getattr(used.alg, name)
            assert not optimizer.state
            assert optimizer.state_dict() == getattr(fresh.alg, name).state_dict()
        used.env.rng.manual_seed(55)
        used.env.reset()
        for runner in (used, fresh):
            torch.manual_seed(37)
            runner.learn(1)
        torch.testing.assert_close(used.alg.storage.rewards, fresh.alg.storage.rewards, atol=0, rtol=0)
        torch.testing.assert_close(used.alg.actor_critic.state_dict(), fresh.alg.actor_critic.state_dict(),
                                   atol=0, rtol=0)
    finally:
        used.logger.close()
        fresh.logger.close()
