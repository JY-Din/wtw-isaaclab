"""First-episode tracking and contact measurements."""

import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg
from wtw_isaaclab.envs import rewards

from .commands import INDEX


class FirstEpisode:
    """Track first-episode survival and live samples before and after settling."""

    def __init__(self, num_envs: int, dt: float, device: str | torch.device, settle_s: float):
        """Set the policy period and settling time in seconds."""
        self.dt, self.settle_s = dt, settle_s
        self.steps = 0
        self.live = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.terminated = torch.zeros_like(self.live)
        self.live_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.settled_steps = torch.zeros_like(self.live_steps)

    def update(self, dones: Tensor, time_outs: Tensor) -> Tensor | None:
        """Exclude the done step onward and return the live mask once settled."""
        self.steps += 1
        self.terminated |= self.live & dones.bool() & ~time_outs.bool()
        self.live &= ~dones.bool()
        self.live_steps += self.live
        if self.steps * self.dt < self.settle_s:
            return None
        self.settled_steps += self.live
        return self.live

    def summary(self) -> dict:
        """Report survival (timeouts count) and the fraction of rollout steps measured."""
        return dict(num_envs=self.live.numel(), steps=self.steps,
                    settled_envs=int((self.settled_steps > 0).sum()),
                    survival=(~self.terminated).double().mean().item(),
                    episode_fraction=self.live_steps.double().mean().item() / self.steps if self.steps else None)


class EpisodeMetrics:
    """Average within each environment before averaging across environments."""

    names = ("r_vxy", "r_wz", "r_cf", "r_cv", "contact_agreement", "vx_err", "mean_vx")

    def __init__(self, num_envs: int, dt: float, device: str | torch.device = "cpu", settle_s: float = 5):
        """Set policy period and velocity settling time in seconds."""
        self.episode = FirstEpisode(num_envs, dt, device, settle_s)
        # ACCEPTANCE_METRICS fixes both denominators independently of training.
        self.tracking_cfg = WtwCfg()
        self.tracking_cfg.rewards.tracking_sigma = self.tracking_cfg.rewards.tracking_sigma_yaw = 0.25
        self.sums = torch.zeros(len(self.names), num_envs, dtype=torch.float64, device=device)

    def update(self, state, dones: Tensor, time_outs: Tensor) -> None:
        """Accumulate post-step measurements, excluding done and subsequent steps."""
        settled = self.episode.update(dones, time_outs)

        cfg = state.wtw
        contact = state.contact_forces[:, state.feet_indices, 2] > 1
        agreement = (contact == (state.desired_contact_states > 0.5)).float().mean(1)
        # WTW-QUIRK: command sums add one to each raw shaped contact term.
        tracking = torch.stack((
            rewards._reward_tracking_lin_vel(state, self.tracking_cfg),
            rewards._reward_tracking_ang_vel(state, self.tracking_cfg),
            1 + rewards._reward_tracking_contacts_shaped_force(state, cfg),
            1 + rewards._reward_tracking_contacts_shaped_vel(state, cfg),
            agreement,
        ))
        self.sums[:-2] += torch.where(self.episode.live, tracking, 0)
        if settled is not None:
            vx = state.base_lin_vel[:, 0]
            velocity = torch.stack(((vx - state.commands[:, INDEX["x_vel"]]).abs(), vx))
            self.sums[-2:] += torch.where(settled, velocity, 0)

    def summary(self) -> dict:
        """Report m/s for velocity metrics and None for empty windows."""
        live = self.episode.live_steps.cpu()
        settled = self.episode.settled_steps.cpu()
        sums = self.sums.cpu()
        result = self.episode.summary()
        result["counted_envs"] = int((live > 0).sum())
        for i, name in enumerate(self.names):
            count = settled if name in ("vx_err", "mean_vx") else live
            valid = count > 0
            result[name] = (sums[i, valid] / count[valid]).mean().item() if valid.any() else None
        return result
