import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import wtw_ref as ref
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
        self.curricula = [SimpleNamespace(weights=None) for _ in self.category_names]
        self.actions = []
        self.rng = torch.Generator().manual_seed(55)

    def reset(self):
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.history = torch.randn(self.num_envs, self.num_obs_history, generator=self.rng)
        return self.get_observations()

    def get_observations(self):
        return {"obs_history": self.history, "privileged_obs": self.history[:, :2],
                "obs": self.history[:, -self.num_obs:]}

    def step(self, actions):
        self.actions.append(actions.clone())
        self.episode_length_buf += 1
        timeout = self.episode_length_buf > self.max_episode_length
        done = timeout | (actions[:, 0] > 1.0)
        rewards = 1.0 - actions.square().mean(-1)
        self.episode_length_buf[done] = 0
        self.history = torch.randn(self.history.shape, generator=self.rng) + rewards[:, None]
        dist = {}
        for i, name in enumerate(self.category_names):
            dist[f"weights_{name}"] = rewards.numpy() + i
            dist[f"grid_{name}"] = self.history.numpy()
        infos = {"time_outs": timeout, "env_bins": actions[:, 0].abs().long(),
                 "train/episode": {"rew_tracking_lin_vel": rewards.mean()},
                 "eval/episode": {"rew_total": rewards.max()}, "curriculum": True,
                 "curriculum/distribution": dist}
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
                   RunnerCfg(**ref.fields(wtw.RunnerArgs)))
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


def test_reference_resume(tmp_path):
    env = FakeEnv()
    env.num_obs, env.num_obs_history, env.num_actions = 70, 2100, 12
    runner = Runner(env, tmp_path, ACCfg(), PPOCfg(), RunnerCfg())
    runner.load(ref.WTW_RUN)
    state = torch.load(ref.WTW_RUN / "checkpoints/ac_weights_last.pt", map_location="cpu", weights_only=True)
    last = load_pkl_stream(ref.WTW_RUN / "curriculum/distribution.pkl")[-1]
    assert_restored(runner, state, last["distribution"])
    assert runner.current_learning_iteration == last["iteration"] + 1
    runner.logger.close()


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
