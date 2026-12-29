"""Training diagnostics, stored once per iteration as train/health/<key>/mean.

PPO update keys:
    learning_rate, learning_rate_min, learning_rate_max, kl_mean, kl_max,
    kl_sample_max, grad_norm, grad_norm_max, action_std.

Rollout keys:
    clipped_action_share, clipped_mean_share, saturated_env_share,
    action_mean_abs_max, latent_abs_max, latent_abs_mean, step_reward,
    falls, timeouts, episode_length, reset_steps, stale_timeout_bootstraps,
    step/rew_<term>, episode/rew_<term> for each episode_sums entry (including total).

The default terms are tracking_lin_vel, tracking_ang_vel, lin_vel_z,
ang_vel_xy, torques, dof_vel, dof_acc, collision, action_rate,
tracking_contacts_shaped_force, tracking_contacts_shaped_vel, jump,
dof_pos_limits, feet_slip, feet_clearance_cmd_linear, action_smoothness_1,
action_smoothness_2, raibert_heuristic, orientation_control and total.

The logger averages these iteration samples over its summary window. Episode
statistics weight completed episodes equally within a rollout and are absent
for rollouts with no completed episodes. Lengths are in policy steps. KL
statistics are present only when the adaptive rule computes KL.
"""

import math
from collections import defaultdict

import torch
from torch import Tensor


# DEVIATION: observe a rollout and its PPO update independently of WTW's persistent summaries.
class HealthMetrics:
    """Keep scalar tensors on the training device until the end of one update."""

    def __init__(self, clip_actions: float):
        self.clip_actions = clip_actions
        self._means: dict[str, list[Tensor]] = defaultdict(list)
        self._maxima: dict[str, list[Tensor]] = defaultdict(list)
        self._counts: dict[str, list[Tensor]] = defaultdict(list)
        self._episode_sums: dict[str, list[Tensor]] = defaultdict(list)
        self._episodes: int | Tensor = 0
        self._rates: list[float] = []

    @torch.no_grad()
    def step(self, actions: Tensor, means: Tensor, latent: Tensor, rewards: Tensor,
             dones: Tensor, infos: dict) -> None:
        """Observe N training rows before bootstrapping. Infos can also contain evaluation rows."""
        clipped = actions.abs() >= self.clip_actions
        means = means.abs()
        latent = latent.abs()
        self._means["clipped_action_share"].append(clipped.mean(dtype=torch.float32))
        self._means["clipped_mean_share"].append((means >= self.clip_actions).mean(dtype=torch.float32))
        self._means["saturated_env_share"].append(clipped.any(dim=-1).mean(dtype=torch.float32))
        self._maxima["action_mean_abs_max"].append(means.amax())
        self._maxima["latent_abs_max"].append(latent.amax())
        self._means["latent_abs_mean"].append(latent.mean())
        self._means["step_reward"].append(rewards.mean())

        done = dones.bool()
        published = infos.get("time_outs")
        if published is None:
            published = torch.zeros_like(done)
        else:
            published = published[:len(done)].to(device=done.device, dtype=torch.bool)
        live = infos.get("time_outs_live", published)[:len(done)].to(device=done.device, dtype=torch.bool)
        self._counts["falls"].append((done & ~live).sum())
        self._counts["timeouts"].append((done & live).sum())
        self._counts["reset_steps"].append(done.any())
        self._counts["stale_timeout_bootstraps"].append((published & ~done).sum())

        for key, value in infos.get("train/health_step", {}).items():
            self._means[f"step/{key}"].append(value)
        reset = infos.get("train/health_reset")
        if reset is not None:
            self._episodes += reset["count"]
            self._episode_sums["episode_length"].append(reset["length_sum"])
            for key, value in reset.items():
                if key.startswith("rew_"):
                    self._episode_sums[f"episode/{key}"].append(value)

    def kl(self, samples: Tensor, mean: Tensor) -> None:
        """Record the adaptive rule's minibatch mean and the largest individual KL."""
        self._means["kl_mean"].append(mean)
        self._maxima["kl_max"].append(mean)
        self._maxima["kl_sample_max"].append(samples.amax())

    def minibatch(self, learning_rate: float, grad_norm: Tensor) -> None:
        """Record the main optimizer's Python rate and its pre-clipping norm."""
        self._rates.append(learning_rate)
        self._means["grad_norm"].append(grad_norm)
        self._maxima["grad_norm_max"].append(grad_norm)

    @torch.no_grad()
    def summary(self, std: Tensor | None = None) -> dict[str, float]:
        """Reduce available samples and transfer all device scalars to Python together."""
        metrics = {k: torch.stack(xs).mean() for k, xs in self._means.items()}
        metrics.update({k: torch.stack(xs).amax() for k, xs in self._maxima.items()})
        metrics.update({k: torch.stack(xs).sum() for k, xs in self._counts.items()})
        metrics.update({k: torch.stack(xs).sum() for k, xs in self._episode_sums.items()})
        # A mixed training/evaluation reset has a device count. Include it in
        # the same transfer so an evaluation-only reset can omit episode keys.
        if isinstance(self._episodes, Tensor):
            metrics["_episodes"] = self._episodes
        if std is not None:
            metrics["action_std"] = std.mean()

        values = {}
        if metrics:
            values = dict(zip(metrics, torch.stack(list(metrics.values())).tolist(), strict=True))
        episodes = values.pop("_episodes", self._episodes)
        for key in self._episode_sums:
            total = values.pop(key)
            if episodes:
                values[key] = total / episodes
        if self._rates:
            values.update(learning_rate=self._rates[-1], learning_rate_min=min(self._rates),
                          learning_rate_max=max(self._rates))
        return {key: value for key, value in values.items() if math.isfinite(value)}
