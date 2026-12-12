import torch

import wtw_ref as ref
from wtw_isaaclab.learn.rollout_storage import RolloutStorage


def test_feedforward_rollout():
    with ref.learner() as wtw:
        args = (7, 5, [4], [2], [8], [3])
        gold, storage = wtw.RolloutStorage(*args), RolloutStorage(*args)
        torch.manual_seed(123)
        for step in range(5):
            data = dict(observations=torch.randn(7, 4), privileged_observations=torch.randn(7, 2),
                        observation_histories=torch.randn(7, 8), actions=torch.randn(7, 3),
                        rewards=torch.randn(7), dones=torch.arange(7) == step, values=torch.randn(7, 1),
                        actions_log_prob=torch.randn(7), action_mean=torch.randn(7, 3),
                        action_sigma=torch.rand(7, 3), env_bins=torch.arange(7))
            for buf in (gold, storage):
                transition = buf.Transition()
                vars(transition).update(data)
                buf.add_transitions(transition)
                transition.clear()
        last = torch.randn(7, 1)
        for buf in (gold, storage):
            buf.compute_returns(last, 0.99, 0.95)
        torch.testing.assert_close(storage.returns, gold.returns)
        torch.testing.assert_close(storage.advantages, gold.advantages)
        torch.manual_seed(33)
        expected = list(gold.mini_batch_generator(3, 4))
        torch.manual_seed(33)
        torch.testing.assert_close(list(storage.mini_batch_generator(3, 4)), expected)
        torch.testing.assert_close(storage.get_statistics(), gold.get_statistics())
        torch.testing.assert_close(storage.dones, gold.dones)
