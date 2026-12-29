"""Rolling policy observations."""

import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg


class ObservationHistory:
    """Store policy observations in chronological order, newest last.

    Attributes:
        obs_history: Flattened observations of shape (N, H * D), where H is
            the history length and D is the number of features per step.
    """

    def __init__(self, num_envs: int, num_obs: int = 70, num_observation_history: int = 30,
                 device: str | torch.device = "cpu"):
        """Allocate a zero-filled history for every environment.

        Args:
            num_envs: Batch size N.
            num_obs: Number of features D in each observation.
            num_observation_history: Number of observations H to retain.
            device: Torch device for the history tensor.
        """
        self.num_obs = num_obs
        self.num_obs_history = num_obs * num_observation_history
        self.obs_history = torch.zeros(num_envs, self.num_obs_history, device=device)

    @classmethod
    def from_cfg(cls, cfg: WtwCfg, device: str | torch.device = "cpu") -> "ObservationHistory":
        """Allocate the policy history for a configured environment batch.

        Args:
            cfg: Environment batch size and observation dimensions.
            device: Torch device for the history tensor.

        Returns:
            A zero-filled history matching the configured dimensions.
        """
        env = cfg.env
        return cls(env.num_envs, env.num_observations, env.num_observation_history, device)

    def update(self, obs: Tensor) -> Tensor:
        """Drop the oldest observation and append the newest one.

        Args:
            obs: Actor features of shape (N, D) from a step or explicit
                get_observations call.

        Returns:
            Updated history of shape (N, H * D), or (N, 2100) for Go1.
        """
        self.obs_history = torch.cat((self.obs_history[:, self.num_obs:], obs), dim=1)
        return self.obs_history

    def reset_idx(self, env_ids: Tensor) -> None:
        """Clear selected rows without changing earlier update results or their views.

        Args:
            env_ids: Environment indices of shape (K,) to clear. Empty leaves the buffer unchanged.
        """
        # WTW-QUIRK: WTW training never clears rows. The port does so only
        # when reset_history_on_episode_reset is enabled.
        if not env_ids.numel():
            return
        # PPO still holds a view of the previous policy input until it stores the transition.
        history = self.obs_history.clone()
        history[env_ids] = 0
        self.obs_history = history

    def reset(self) -> None:
        """Zero the full (N, H * D) buffer in place on a full environment reset."""
        self.obs_history.zero_()
