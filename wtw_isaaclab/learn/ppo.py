"""WTW PPO with concurrent supervised adaptation."""

import torch
from torch import nn
from torch.nn import functional as F

from .actor_critic import ActorCritic
from .config import PPOCfg
from .health import HealthMetrics
from .rollout_storage import RolloutStorage


class PPO:
    """Collect batches of N training environments and update the shared policy."""

    def __init__(self, actor_critic: ActorCritic, cfg: PPOCfg, device="cpu"):
        self.device = device
        self.cfg = cfg
        self.actor_critic = actor_critic.to(device)
        self.storage = None
        self.transition = RolloutStorage.Transition()
        self.reset_optimizers()

    def reset_optimizers(self) -> None:
        """Start both Adam optimizers and the adaptive rate from the configured defaults."""
        self.learning_rate = self.cfg.learning_rate
        self.optimizer = torch.optim.Adam(self.actor_critic.parameters(), lr=self.learning_rate)
        # WTW-QUIRK: the second Adam owns all parameters too. Only the estimator gets MSE gradients.
        self.adaptation_module_optimizer = torch.optim.Adam(
            self.actor_critic.parameters(), lr=self.cfg.adaptation_module_learning_rate
        )

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, privileged_obs_shape,
                     obs_history_shape, action_shape):
        """Allocate (steps, environments, ...) buffers from per-environment shapes."""
        self.storage = RolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, privileged_obs_shape,
            obs_history_shape, action_shape, self.device,
        )

    def act(self, obs, privileged_obs, obs_history):
        """Sample (N, A) actions and retain the pre-step observations and predictions."""
        self.transition.actions = self.actor_critic.act(obs_history).detach()
        self.transition.values = self.actor_critic.evaluate(obs_history, privileged_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # Retain the same pre-step observation references as WTW.
        self.transition.observations = obs
        self.transition.critic_observations = obs
        self.transition.privileged_observations = privileged_obs
        self.transition.observation_histories = obs_history
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos, health: HealthMetrics | None = None):
        """Store (N,) rewards and dones, bootstrapping timeouts with pre-step values."""
        # DEVIATION: observe the training transition before WTW adds its timeout bootstrap.
        if health is not None:
            health.step(self.transition.actions, self.transition.action_mean, self.actor_critic.action_latent,
                        rewards, dones, infos)
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # DEVIATION: infos can include eval rows or omit env_bins in the vector env contract.
        n = len(rewards)
        self.transition.env_bins = infos["env_bins"][:n] if "env_bins" in infos else torch.zeros_like(rewards)
        if "time_outs" in infos:
            timeout = infos["time_outs"][:n].unsqueeze(1).to(self.device)
            self.transition.rewards += self.cfg.gamma * (self.transition.values * timeout).squeeze(1)

        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs, last_critic_privileged_obs):
        """Bootstrap GAE from final histories (N, H) and privileges (N, P)."""
        last_values = self.actor_critic.evaluate(last_critic_obs, last_critic_privileged_obs).detach()
        self.storage.compute_returns(last_values, self.cfg.gamma, self.cfg.lam)

    @torch.inference_mode()
    def _adjust_learning_rate(self, old_mu, old_sigma, health: HealthMetrics | None = None):
        # WTW-QUIRK: recompute KL per minibatch and adjust only the main optimizer.
        mu, sigma = self.actor_critic.action_mean, self.actor_critic.action_std
        samples = torch.sum(
            torch.log(sigma / old_sigma + 1e-5)
            + (old_sigma.square() + (old_mu - mu).square()) / (2.0 * sigma.square()) - 0.5,
            dim=-1,
        )
        kl = samples.mean()
        # DEVIATION: reuse both levels of the KL reduction for diagnostics.
        if health is not None:
            health.kl(samples, kl)
        if kl > self.cfg.desired_kl * 2.0:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif 0.0 < kl < self.cfg.desired_kl / 2.0:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def update(self, health: HealthMetrics | None = None):
        """Optimize one rollout and return eight WTW loss scalars in runner order."""
        cfg = self.cfg
        model = self.actor_critic
        value_sum = surrogate_sum = train_sum = test_sum = 0.0
        batches = self.storage.mini_batch_generator(cfg.num_mini_batches, cfg.num_learning_epochs)
        for _, _, privileged, history, actions, targets, advantages, returns, old_logp, mu, sigma, _, _ in batches:
            # WTW-QUIRK: sample even though only the updated distribution is used.
            model.act(history)
            logp = model.get_actions_log_prob(actions)
            values = model.evaluate(history, privileged)
            entropy = model.entropy
            if cfg.desired_kl is not None and cfg.schedule == "adaptive":
                self._adjust_learning_rate(mu, sigma, health)

            clip = cfg.clip_param
            ratio = torch.exp(logp - old_logp.squeeze())
            surrogate = -advantages.squeeze() * ratio
            clipped = -advantages.squeeze() * ratio.clamp(1.0 - clip, 1.0 + clip)
            surrogate_loss = torch.max(surrogate, clipped).mean()
            if cfg.use_clipped_value_loss:
                clipped_values = targets + (values - targets).clamp(-clip, clip)
                value_loss = torch.max((values - returns).square(), (clipped_values - returns).square()).mean()
            else:
                value_loss = (returns - values).square().mean()

            loss = surrogate_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy.mean()
            self.optimizer.zero_grad()
            loss.backward()
            # DEVIATION: retain the pre-clipping norm and rate used by this Adam step.
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            self.optimizer.step()
            if health is not None:
                health.minibatch(self.optimizer.param_groups[0]["lr"], grad_norm)
            value_sum += value_loss.item()
            surrogate_sum += surrogate_loss.item()

            # WTW-QUIRK: floor before multiplying by four, leaving all extra rows for testing.
            split = int(privileged.shape[0] // 5 * 4)
            for _ in range(cfg.num_adaptation_module_substeps):
                prediction = model.adaptation_module(history)
                # WTW-QUIRK: selective loss uses only column zero.
                columns = 0 if cfg.selective_adaptation_module_loss else slice(None)
                train_loss = F.mse_loss(prediction[:split, columns], privileged[:split, columns])
                test_loss = F.mse_loss(prediction[split:, columns], privileged[split:, columns])
                self.adaptation_module_optimizer.zero_grad()
                train_loss.backward()
                self.adaptation_module_optimizer.step()
                train_sum += train_loss.item()
                test_sum += test_loss.item()

        # WTW-QUIRK: average adaptation over substeps too and retain four zero decoder slots.
        updates = cfg.num_learning_epochs * cfg.num_mini_batches
        substeps = updates * cfg.num_adaptation_module_substeps
        self.storage.clear()
        return (value_sum / updates, surrogate_sum / updates, train_sum / substeps,
                0.0, 0.0, test_sum / substeps, 0.0, 0.0)
