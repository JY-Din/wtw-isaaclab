"""Adapt WtwLocomotionEnv to the WTW runner without importing the simulator."""

from torch import Tensor, inference_mode


def _rename(data: dict[str, Tensor]) -> dict[str, Tensor]:
    return {"obs": data["policy"], "privileged_obs": data["critic"], "obs_history": data["history"]}


class WtwVecEnv:
    """Expose WTW observation widths and forward reads of live environment state."""

    def __init__(self, env):
        self.env = env
        cfg = env.wtw.env
        self.num_obs = cfg.num_observations
        self.num_privileged_obs = cfg.num_privileged_obs
        self.num_obs_history = self.num_obs * cfg.num_observation_history
        self.num_actions = cfg.num_actions

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    @property
    def episode_length_buf(self) -> Tensor:
        """Return the simulator's episode counters in policy steps."""
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, values: Tensor) -> None:
        self.env.episode_length_buf.copy_(values)

    # Rollouts cache inference tensors that a later full reset updates in place.
    @inference_mode()
    def reset(self) -> dict[str, Tensor]:
        """Return the full reset's zero history without appending another observation."""
        data, _ = self.env.reset()
        return _rename(data)

    def get_observations(self) -> dict[str, Tensor]:
        """Read observations with WTW's history update."""
        # WTW-QUIRK: the explicit read appends the current observation again.
        return self.env.get_observations()

    @inference_mode()
    def step(self, actions: Tensor) -> tuple[dict[str, Tensor], Tensor, Tensor, dict]:
        """Combine episode endings while retaining the live timeout mask in extras."""
        data, rewards, terminated, time_outs, extras = self.env.step(actions)
        return _rename(data), rewards, terminated.bool() | time_outs.bool(), extras
