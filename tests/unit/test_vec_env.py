"""CPU checks for the simulator-to-runner boundary."""

import json

import torch

from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg
from wtw_isaaclab.learn.runner import Runner
from wtw_isaaclab.learn.vec_env import WtwVecEnv


class FakeEnv:
    num_envs = num_train_envs = 4
    device = "cpu"

    def __init__(self):
        self.wtw = go1_cfg()
        self.dt = self.wtw.dt
        self.max_episode_length = self.wtw.max_episode_length
        self.episode_length_buf = torch.zeros(4, dtype=torch.int32)
        self.commands = torch.zeros(4, 15)
        self.curricula = []
        self.category_names = []
        self.data = {"policy": torch.ones(4, 70), "critic": torch.ones(4, 2), "history": torch.ones(4, 2100)}
        self.extras = {"time_outs": torch.tensor([False, True, False, True])}

    def reset(self):
        self.data["history"].zero_()
        return self.data, self.extras

    def get_observations(self):
        self.data["history"][:, -70:] = self.data["policy"]
        return {"obs": self.data["policy"], "privileged_obs": self.data["critic"], "obs_history": self.data["history"]}

    def step(self, actions):
        self.get_observations()
        terminated = torch.tensor([True, True, False, False])
        return self.data, actions.sum(-1), terminated, self.extras["time_outs"], self.extras


def test_adapter():
    env = FakeEnv()
    vec = WtwVecEnv(env)
    assert (vec.num_obs, vec.num_privileged_obs, vec.num_obs_history, vec.num_actions) == (70, 2, 2100, 12)
    for name in ("curricula", "category_names", "commands", "dt", "device", "max_episode_length"):
        assert getattr(vec, name) is getattr(env, name)
    buf = env.episode_length_buf
    vec.episode_length_buf = torch.arange(4)
    assert vec.episode_length_buf is env.episode_length_buf is buf
    assert buf.dtype == torch.int32 and buf.tolist() == [0, 1, 2, 3]
    reset = vec.reset()
    assert not reset["obs_history"].any()
    assert vec.get_observations()["obs_history"].sum() == 280
    data, rewards, dones, infos = vec.step(torch.ones(4, 12))
    for obs in (reset, data):
        assert obs == {"obs": env.data["policy"], "privileged_obs": env.data["critic"],
                       "obs_history": env.data["history"]}
    assert rewards.tolist() == [12] * 4
    assert infos is env.extras
    assert dones.dtype == torch.bool and dones.tolist() == [True, True, False, True]


def test_cpu_training(tmp_path):
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    ppo = PPOCfg(num_learning_epochs=1, num_mini_batches=1)
    runner = Runner(WtwVecEnv(FakeEnv()), tmp_path, ac, ppo, RunnerCfg(num_steps_per_env=3, log_freq=1))
    summaries = []
    runner.logger.on_summary = summaries.append
    try:
        runner.learn(2, init_at_random_ep_len=True)
        assert runner.current_learning_iteration == 2
        assert [row["iterations"] for row in summaries] == [0, 1]
        assert summaries == [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    finally:
        runner.logger.close()
