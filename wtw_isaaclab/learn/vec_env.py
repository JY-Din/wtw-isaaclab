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
        self._published_timeouts: Tensor | None = None

    # WTW-QUIRK: ppo_cse/__init__.py:114-116 assigns episode_length_buf on
    # HistoryWrapper. Normal attribute lookup forwards reads only until assignment.
    def __getattr__(self, name: str):
        return getattr(self.env, name)

    # DEVIATION: forward the runner's diagnostic switch past the wrapper.
    def set_health_metrics(self, enabled: bool) -> None:
        """Enable or disable per-term step and fresh reset summaries."""
        self.env.health_metrics = enabled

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
        """Return WTW's published time_outs for PPO and time_outs_live for evaluation."""
        data, rewards, terminated, time_outs, extras = self.env.step(actions)
        dones = terminated.bool() | time_outs.bool()
        extras["time_outs_live"] = time_outs
        # WTW-QUIRK: legged_robot.py:158-161,233-234,1161 publishes only on
        # resets. Snapshot Lab's reused buffer so ppo.py:83-86 repeats the bootstrap.
        if not self.env.wtw.env.send_timeouts:
            self._published_timeouts = None
        elif dones.any():
            self._published_timeouts = time_outs.clone()
        if self._published_timeouts is None:
            extras.pop("time_outs", None)
        else:
            extras["time_outs"] = self._published_timeouts
        return _rename(data), rewards, dones, extras
