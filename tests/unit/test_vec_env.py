"""CPU checks for the simulator-to-runner boundary."""

import json
import runpy
import sys
from types import ModuleType

import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.learn.actor_critic import ActorCritic
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg
from wtw_isaaclab.learn.ppo import PPO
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
    assert vec.episode_length_buf is buf
    assigned = torch.arange(4)
    vec.episode_length_buf = assigned
    assert vec.episode_length_buf is assigned
    assert env.episode_length_buf is buf
    assert buf.dtype == torch.int32 and buf.tolist() == [0] * 4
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
        assert runner.env.episode_length_buf is not runner.env.env.episode_length_buf
        assert not runner.env.env.episode_length_buf.any()
        assert runner.current_learning_iteration == 2
        assert [row["iterations"] for row in summaries] == [0, 1]
        assert summaries == [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    finally:
        runner.logger.close()


def test_history_wrapper_counters(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaacgym", ModuleType("isaacgym"))
    wrapper = runpy.run_path(str(ref.WTW_ROOT / "go1_gym/envs/wrappers/history_wrapper.py"))["HistoryWrapper"]
    original, port = FakeEnv(), FakeEnv()
    original.cfg = original.wtw
    original.num_obs, original.num_privileged_obs = 70, 2
    gold, vec = wrapper(original), WtwVecEnv(port)
    for env in (gold, vec):
        env.episode_length_buf = torch.tensor([7, 19, 200, 499])
    for step in range(1, 1003):
        original.episode_length_buf += 1
        port.episode_length_buf += 1
        if step in (201, 500, 1002):
            torch.testing.assert_close(port.episode_length_buf, original.episode_length_buf)
            torch.testing.assert_close(vec.episode_length_buf, gold.episode_length_buf)


@torch.inference_mode()
def test_published_timeouts_and_bootstrap():
    env = FakeEnv()
    vec = WtwVecEnv(env)
    live = env.extras["time_outs"]
    terminated = torch.zeros_like(live)
    env.step = lambda actions: (env.data, torch.ones(4), terminated, live, env.extras)
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    alg = PPO(ActorCritic(70, 2, 2100, 12, ac), PPOCfg())
    alg.init_storage(4, 4, [70], [2], [2100], [12])
    expected = {}
    for i, (timeout, fall) in enumerate([(False, False), (True, False), (False, False), (False, True)]):
        live.zero_()
        live[0], terminated[1] = timeout, fall
        # legged_robot.py:143,158-161,233-234 creates a new mask, then publishes on reset.
        time_out_buf = torch.tensor([timeout, False, False, False])
        if (terminated | time_out_buf).nonzero().numel():
            expected["time_outs"] = time_out_buf[:4]
        actions = alg.act(env.data["policy"], env.data["critic"], env.data["history"])
        alg.transition.values.fill_(2.)
        _, rewards, done, infos = vec.step(actions)
        torch.testing.assert_close(infos.get("time_outs"), expected.get("time_outs"))
        torch.testing.assert_close(infos["time_outs_live"], time_out_buf)
        alg.process_env_step(rewards, done, infos)
        if i == 2:
            assert not done.any()
            torch.testing.assert_close(alg.storage.rewards[i, :, 0], torch.tensor([1 + 2 * alg.cfg.gamma, 1, 1, 1]))
