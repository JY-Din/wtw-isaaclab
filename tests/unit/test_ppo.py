import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.envs.history import ObservationHistory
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


@torch.inference_mode()
def test_episode_reset_preserves_ppo_inputs():
    class FakeEnv:
        def __init__(self):
            self.history = ObservationHistory(2, num_obs=4, num_observation_history=2)
            self.obs = torch.ones(2, 4)
            self.history.update(self.obs)
            self.steps = 0

        def step(self, actions):
            self.steps += 1
            dones = torch.tensor([self.steps == 2, False])
            self.history.reset_idx(dones.nonzero().flatten())
            self.obs = self.obs + 1
            self.history.update(self.obs)
            return actions.sum(dim=1), dones, {}

    env = FakeEnv()
    cfg = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    alg = PPO(ActorCritic(4, 2, 8, 3, cfg), PPOCfg())
    alg.init_storage(2, 3, [4], [2], [8], [3])
    privileged = torch.zeros(2, 2)
    for step in range(3):
        history = env.history.obs_history[:2]  # The runner passes a view to PPO.
        expected = history.clone()
        actions = alg.act(env.obs, privileged, history)
        rewards, dones, infos = env.step(actions)
        alg.process_env_step(rewards, dones, infos)
        torch.testing.assert_close(alg.storage.observation_histories[step], expected, rtol=0, atol=0)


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


def test_ppo_active_clipping():
    with ref.learner(tiny=True) as wtw:
        args = wtw.PPO_Args
        args.num_learning_epochs = args.num_mini_batches = 1
        args.use_clipped_value_loss = True
        dims = (4, 2, 8, 3)
        torch.manual_seed(73)
        gold = wtw.PPO(wtw.ActorCritic(*dims))
        model = ActorCritic(*dims, ACCfg(**ref.fields(wtw.AC_Args)))
        model.load_state_dict(gold.actor_critic.state_dict())
        alg = PPO(model, PPOCfg(**ref.fields(args)))
        with torch.inference_mode():
            for learner in (gold, alg):
                rollout(learner)
                batch = learner.storage
                adv = batch.advantages
                adv.fill_(1)
                adv[:, ::2] = -1
                current = batch.values.clone()
                logp = batch.actions_log_prob.clone()
                batch.actions_log_prob.sub_(adv * .7)
                batch.values.sub_(adv)
                batch.returns.copy_(current + .1 * adv)
                ratio = (logp - batch.actions_log_prob).exp()
                clip = args.clip_param
                surrogate = -adv * ratio
                bounded = -adv * ratio.clamp(1 - clip, 1 + clip)
                values = batch.values + (current - batch.values).clamp(-clip, clip)
                assert (bounded > surrogate).all()
                assert ((values - batch.returns).square() > (current - batch.returns).square()).all()
        torch.manual_seed(18)
        expected = gold.update()
        torch.manual_seed(18)
        losses = alg.update()
        torch.testing.assert_close(losses, expected)
        torch.testing.assert_close(model.state_dict(), gold.actor_critic.state_dict())
