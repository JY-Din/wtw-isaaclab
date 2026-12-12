"""Feed-forward rollout storage from WTW ppo_cse."""

import torch


class RolloutStorage:
    """Store T policy steps across N environments in (T, N, ...) tensors."""

    class Transition:
        """One step for N environments, with scalar rewards and dones shaped (N,)."""

        def __init__(self):
            self.observations = None
            self.privileged_observations = None
            self.observation_histories = None
            self.critic_observations = None
            self.actions = None
            self.rewards = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.env_bins = None

        def clear(self):
            """Release references to the previous step."""
            self.__init__()

    def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape,
                 obs_history_shape, actions_shape, device="cpu"):
        self.device = device
        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.obs_history_shape = obs_history_shape
        self.actions_shape = actions_shape
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.step = 0

        def zeros(shape=(1,), dtype=None):
            return torch.zeros(num_transitions_per_env, num_envs, *shape, device=device, dtype=dtype)

        self.observations = zeros(obs_shape)
        self.privileged_observations = zeros(privileged_obs_shape)
        self.observation_histories = zeros(obs_history_shape)
        self.rewards = zeros()
        self.actions = zeros(actions_shape)
        self.dones = zeros(dtype=torch.uint8)
        self.actions_log_prob = zeros()
        self.values = zeros()
        self.returns = zeros()
        self.advantages = zeros()
        self.mu = zeros(actions_shape)
        self.sigma = zeros(actions_shape)
        self.env_bins = zeros()

    def add_transitions(self, transition: Transition):
        """Copy a batch of N transitions into the next time slot."""
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        self.observations[self.step].copy_(transition.observations)
        self.privileged_observations[self.step].copy_(transition.privileged_observations)
        self.observation_histories[self.step].copy_(transition.observation_histories)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        self.env_bins[self.step].copy_(transition.env_bins.view(-1, 1))
        self.step += 1

    def clear(self):
        """Rewind the buffer for a new rollout."""
        self.step = 0

    def compute_returns(self, last_values, gamma, lam):
        """Compute GAE from (N, 1) final values and normalize across T and N."""
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        # Compute and normalize the advantages
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def get_statistics(self):
        """Return mean trajectory length in steps and mean reward per step."""
        # WTW-QUIRK: marking the final step terminal mutates the buffer.
        done = self.dones
        done[-1] = 1
        flat_dones = done.permute(1, 0, 2).reshape(-1, 1)
        start = flat_dones.new_tensor([-1], dtype=torch.int64)
        done_indices = torch.cat((start, flat_dones.nonzero(as_tuple=False)[:, 0]))
        trajectory_lengths = (done_indices[1:] - done_indices[:-1])
        return trajectory_lengths.float().mean(), self.rewards.mean()

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        """Yield WTW tuples with floor(T*N/num_mini_batches) rows per tensor."""
        size = self.num_envs * self.num_transitions_per_env // num_mini_batches
        # WTW-QUIRK: discard the tail before shuffling and reuse one permutation across epochs.
        indices = torch.randperm(num_mini_batches * size, device=self.device)
        fields = (
            self.observations, self.observations, self.privileged_observations,
            self.observation_histories, self.actions, self.values, self.advantages,
            self.returns, self.actions_log_prob, self.mu, self.sigma,
        )
        flat = [tensor.flatten(0, 1) for tensor in fields]
        bins = self.env_bins.flatten(0, 1)
        for _ in range(num_epochs):
            for idx in indices.view(num_mini_batches, size):
                yield (*(tensor[idx] for tensor in flat), None, bins[idx])
