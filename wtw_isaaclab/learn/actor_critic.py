"""WTW Gaussian actor, privileged critic and concurrent state estimator."""

import torch
from torch import nn
from torch.distributions import Normal

from .config import ACCfg


class ActorCritic(nn.Module):
    """Feed-forward policy for batches of N histories (N, H) and privileges (N, P)."""

    is_recurrent = False

    def __init__(self, num_obs, num_privileged_obs, num_obs_history, num_actions, cfg: ACCfg):
        super().__init__()
        if cfg.use_decoder:
            raise ValueError("use_decoder=True is unsupported")
        self.decoder = False
        self.num_obs_history = num_obs_history
        self.num_privileged_obs = num_privileged_obs
        activation = {
            "elu": nn.ELU, "selu": nn.SELU, "relu": nn.ReLU, "crelu": nn.ReLU,
            "lrelu": nn.LeakyReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid,
        }[cfg.activation]()

        def mlp(width, hidden, output):
            layers = []
            for size in hidden:
                layers.extend((nn.Linear(width, size), activation))
                width = size
            return nn.Sequential(*layers, nn.Linear(width, output))

        self.adaptation_module = mlp(
            num_obs_history, cfg.adaptation_module_branch_hidden_dims, num_privileged_obs
        )
        width = num_obs_history + num_privileged_obs
        self.actor_body = mlp(width, cfg.actor_hidden_dims, num_actions)
        self.critic_body = mlp(width, cfg.critic_hidden_dims, 1)
        self.std = nn.Parameter(cfg.init_noise_std * torch.ones(num_actions))
        # DEVIATION: ppo_cse/actor_critic.py:84-87 assigns False to Normal.set_default_validate_args.
        # That destroys a process-wide method without changing validation. Keep it callable.
        self.distribution = None

    def reset(self, dones=None):
        """Feed-forward policies have no episode state."""

    @property
    def action_mean(self):
        """Latest action means (N, A)."""
        return self.distribution.mean

    @property
    def action_std(self):
        """Latest action standard deviations (N, A)."""
        return self.distribution.stddev

    @property
    def entropy(self):
        """Summed action entropy (N,) in nats."""
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observation_history):
        """Build the Gaussian policy for (N, H) histories."""
        # WTW-QUIRK: PPO also trains the estimator through the attached latent.
        latent = self.adaptation_module(observation_history)
        mean = self.actor_body(torch.cat((observation_history, latent), dim=-1))
        self.distribution = Normal(mean, mean * 0.0 + self.std)
        # DEVIATION: expose the sampled policy's latent without retaining its graph or recomputing it.
        self.action_latent = latent.detach()

    def act(self, observation_history, **kwargs):
        """Sample actions (N, A) for histories (N, H)."""
        self.update_distribution(observation_history)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        """Return joint log probabilities (N,) for actions (N, A)."""
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_expert(self, ob, policy_info=None):
        """Return teacher means (N, A) from an observation dictionary."""
        # WTW-QUIRK: the expert wrapper does not forward policy_info.
        return self.act_teacher(ob["obs_history"], ob["privileged_obs"])

    def act_inference(self, ob, policy_info=None):
        """Return student means (N, A) from an observation dictionary."""
        return self.act_student(ob["obs_history"], policy_info)

    def act_student(self, observation_history, policy_info=None):
        """Return means (N, A) and optionally record NumPy latents (N, P)."""
        latent = self.adaptation_module(observation_history)
        means = self.actor_body(torch.cat((observation_history, latent), dim=-1))
        if policy_info is not None:
            policy_info["latents"] = latent.detach().cpu().numpy()
        return means

    def act_teacher(self, observation_history, privileged_info, policy_info=None):
        """Return means (N, A) using true privileges (N, P)."""
        if policy_info is not None:
            policy_info["latents"] = privileged_info
        return self.actor_body(torch.cat((observation_history, privileged_info), dim=-1))

    def evaluate(self, observation_history, privileged_observations, **kwargs):
        """Estimate values (N, 1) from histories and true privileges."""
        return self.critic_body(torch.cat((observation_history, privileged_observations), dim=-1))

    def get_student_latent(self, observation_history):
        """Predict privileged observations (N, P) from histories (N, H)."""
        return self.adaptation_module(observation_history)
