import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.learn.actor_critic import ActorCritic
from wtw_isaaclab.learn.config import ACCfg, PPOCfg
from wtw_isaaclab.learn.ppo import PPO


def rollout(alg):
    torch.manual_seed(19)
    alg.init_storage(8, 3, [4], [2], [8], [3])
    with torch.inference_mode():
        for step in range(3):
            alg.act(torch.randn(8, 4), torch.randn(8, 2), torch.randn(8, 8))
            done = torch.arange(8) % 3 == step
            alg.process_env_step(torch.randn(8), done, {"time_outs": done, "env_bins": torch.arange(8)})
        alg.compute_returns(torch.randn(8, 8), torch.randn(8, 2))


@pytest.mark.parametrize("raise_lr", [True, False])
def test_ppo_update(raise_lr):
    with ref.learner(tiny=True) as wtw:
        args = wtw.PPO_Args
        args.num_learning_epochs = args.num_mini_batches = args.num_adaptation_module_substeps = 2
        args.desired_kl = 0.1 if raise_lr else 1e-6
        args.selective_adaptation_module_loss = not raise_lr
        args.use_clipped_value_loss = raise_lr
        dims = (4, 2, 8, 3)
        torch.manual_seed(1)
        gold = wtw.PPO(wtw.ActorCritic(*dims))
        torch.manual_seed(1)
        model = ActorCritic(*dims, ACCfg(**ref.fields(wtw.AC_Args)))
        model.load_state_dict(gold.actor_critic.state_dict())
        alg = PPO(model, PPOCfg(**ref.fields(args)))
        rollout(gold)
        rollout(alg)
        for field in ("rewards", "env_bins", "returns", "advantages"):
            torch.testing.assert_close(getattr(alg.storage, field), getattr(gold.storage, field))
        torch.manual_seed(11)
        expected = gold.update()
        torch.manual_seed(11)
        losses = alg.update()
        assert len(losses) == 8
        torch.testing.assert_close(losses, expected)
        torch.testing.assert_close(alg.learning_rate, gold.learning_rate)
        if raise_lr:
            assert alg.learning_rate > args.learning_rate
        else:
            assert alg.learning_rate < args.learning_rate
        for name in ("optimizer", "adaptation_module_optimizer"):
            groups = getattr(alg, name).param_groups
            target = getattr(gold, name).param_groups
            torch.testing.assert_close([g["lr"] for g in groups], [g["lr"] for g in target])
            assert len(groups[0]["params"]) == len(list(model.parameters()))
        torch.testing.assert_close(model.state_dict(), gold.actor_critic.state_dict())
        assert alg.storage.step == 0
