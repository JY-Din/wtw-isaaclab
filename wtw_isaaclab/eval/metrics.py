"""First-episode tracking and contact measurements."""

import torch
from torch import Tensor

from wtw_isaaclab.envs import rewards

from .commands import INDEX


class EpisodeMetrics:
    """Average within each environment before averaging across environments."""

    names = ("r_vxy", "r_wz", "r_cf", "r_cv", "contact_agreement", "vx_err", "mean_vx")

    def __init__(self, num_envs: int, dt: float, device: str | torch.device = "cpu", settle_s: float = 5):
        """Set policy period and velocity settling time in seconds."""
        self.dt, self.settle_s = dt, settle_s
        self.steps = 0
        self.live = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.terminated = torch.zeros_like(self.live)
        self.counts = torch.zeros(2, num_envs, dtype=torch.long, device=device)
        self.sums = torch.zeros(len(self.names), num_envs, dtype=torch.float64, device=device)

    def update(self, state, dones: Tensor, time_outs: Tensor) -> None:
        """Accumulate post-step measurements, excluding done and subsequent steps."""
        self.steps += 1
        self.terminated |= self.live & dones.bool() & ~time_outs.bool()
        self.live &= ~dones.bool()
        settled = self.live & (self.steps * self.dt >= self.settle_s)
        self.counts[0] += self.live
        self.counts[1] += settled

        cfg = state.wtw
        contact = state.contact_forces[:, state.feet_indices, 2] > 1
        agreement = (contact == (state.desired_contact_states > 0.5)).float().mean(1)
        vx = state.base_lin_vel[:, 0]
        # WTW-QUIRK: command sums add one to each raw shaped contact term.
        tracking = torch.stack((
            rewards._reward_tracking_lin_vel(state, cfg),
            rewards._reward_tracking_ang_vel(state, cfg),
            1 + rewards._reward_tracking_contacts_shaped_force(state, cfg),
            1 + rewards._reward_tracking_contacts_shaped_vel(state, cfg),
            agreement,
        ))
        velocity = torch.stack(((vx - state.commands[:, INDEX["x_vel"]]).abs(), vx))
        self.sums[:-2] += torch.where(self.live, tracking, 0)
        self.sums[-2:] += torch.where(settled, velocity, 0)

    def summary(self) -> dict:
        """Report m/s for velocity metrics and None for empty windows."""
        counts = self.counts.cpu()
        sums = self.sums.cpu()
        result = dict(num_envs=self.live.numel(), steps=self.steps,
                      counted_envs=int((counts[0] > 0).sum()), settled_envs=int((counts[1] > 0).sum()),
                      survival=(~self.terminated).double().mean().item())
        for i, name in enumerate(self.names):
            count = counts[1 if name in ("vx_err", "mean_vx") else 0]
            valid = count > 0
            result[name] = (sums[i, valid] / count[valid]).mean().item() if valid.any() else None
        return result
