"""Frozen-policy reductions on one stream of training transitions.

Reward keys retain WTW's rew_ prefix. All-step means include ongoing
episodes. Episode lengths (policy steps) and sums include the zero-action
step of the initial training reset. Step bins use those lengths and count
only policy actions. Only completed episodes contribute to episode statistics,
under the command active on their final step.
"""

import io
import math
from collections import defaultdict

import torch
from torch import Tensor

from wtw_isaaclab.learn.config import RunnerCfg
from wtw_isaaclab.learn.health import HealthMetrics
from wtw_isaaclab.learn.logger import Logger

STRATIFIED_TERMS = ("dof_pos_limits", "collision", "tracking_lin_vel")
SPEED_BINS = ("below_1", "1_to_2", "2_and_above")
ACTION_KEYS = ("clipped_action_share", "saturated_env_share", "action_mean_abs_max", "latent_abs_max")
EPISODE_GROUPS = ("first", "after_fall", "after_timeout")
STEP_BINS = ("1-5", "6-30", "31-60", "61+")
FALL_LENGTH_BINS = ("1-10", "11-20", "21-30", "31-45", "46-60", "61-120", "121-300", "301+")
FALL_COUNT_BINS = ("0", "1", "2-4", "5-19", "20-49", "50+")


class _MemoryOutputs:
    """Discard Logger's JSONL and TensorBoard output, retaining its on_summary row."""

    def __truediv__(self, filename):
        return self

    def open(self, mode):
        return io.StringIO()

    def add_scalar(self, key, value, step):
        pass

    def flush(self):
        pass


class _LegacyLog(Logger):
    """Use the training logger's scalar conversion and averaging without writing a run."""

    def __init__(self):
        self.samples = defaultdict(list)
        self.run_dir = self.writer = _MemoryOutputs()
        self.rows = []
        self.on_summary = self.rows.append


def _finite(row: dict, reason: str = "non-finite measurement") -> dict:
    """Keep missing/non-finite fields in strict JSON, explaining each null."""
    reasons = {}
    for key, value in row.items():
        if value is None or not math.isfinite(value):
            reasons[key] = reason if value is None else "non-finite measurement"
            row[key] = None
    if reasons:
        row["null_reasons"] = reasons
    return row


def legacy_blocks(samples: list[dict], log_freq: int) -> list[dict]:
    """Replay Runner's per-step persistent summaries in 24 × log_freq step windows."""
    width = RunnerCfg.num_steps_per_env * log_freq
    logger = _LegacyLog()
    for start in range(0, len(samples), width):
        block = samples[start:start + width]
        # WTW-QUIRK: even steps without resets repeat the last reset-group mean.
        for episode in block:
            logger.store_metrics("train/episode", **episode)
        logger.log_metrics_summary(start // RunnerCfg.num_steps_per_env,
                                   dict(start_step=start + 1, steps=len(block), partial=len(block) < width))
    return [_finite(row) for row in logger.rows]


def _episodes(falls: int, timeouts: int, length: float | None, terms: dict) -> dict:
    count = falls + timeouts
    row = dict(falls=falls, timeouts=timeouts, falls_per_1000_episodes=1000 * falls / count if count else None,
               episode_length=length, **terms)
    return _finite(row, "no completed episodes" if not count else "non-finite measurement")


def _group_sums(groups: Tensor, values: Tensor) -> Tensor:
    """Sum (fields, N) by (groups, N) masks without unordered CUDA scatter additions."""
    return torch.where(groups[:, None, :], values[None, :, :], 0).sum(-1, dtype=torch.float64)


def _bin_masks(values: Tensor, upper_bounds: Tensor) -> Tensor:
    """Return (bins, N) masks for inclusive upper bounds and a final unbounded bin."""
    bins = torch.bucketize(values, upper_bounds)
    return bins == torch.arange(len(upper_bounds) + 1, device=values.device)[:, None]


class Diagnostics:
    """Observe all environments, using A3a for whole-rollout means and live reset counts."""

    def __init__(self, num_envs: int, category_names: list[str], clip_actions: float, log_freq: int,
                 device: str | torch.device = "cpu"):
        self.health = HealthMetrics(clip_actions)
        self.log_freq = log_freq
        self.legacy: list[dict] = []
        self.saturated = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.later = torch.zeros_like(self.saturated, dtype=torch.bool)
        self.names = category_names
        self.categories = torch.arange(len(category_names), device=device)[:, None]
        # Each stratum gets step count, three reward sums, falls, timeouts and total length.
        self.strata = torch.zeros(len(category_names) + 3, 7, device=device, dtype=torch.float64)
        self.cohorts: Tensor | None = None
        self.falls = torch.zeros_like(self.saturated)
        self.fall_run = torch.zeros_like(self.falls)
        self.longest_run = torch.zeros_like(self.falls)
        self.previous_outcome = self.strata.new_zeros(2, 3)  # Falls, timeouts and total length.
        self.fall_bounds = torch.tensor([10, 20, 30, 45, 60, 120, 300], device=device)
        self.fall_lengths = self.falls.new_zeros(len(EPISODE_GROUPS), len(FALL_LENGTH_BINS))
        self.step_bounds = torch.tensor([5, 30, 60], device=device)
        # Majority saturation needs a separate denominator for each environment in each cell.
        self.bin_steps = self.falls.new_zeros(len(EPISODE_GROUPS), len(STEP_BINS), num_envs)
        self.bin_saturated = torch.zeros_like(self.bin_steps)
        self.bin_clipped = self.falls.new_zeros(len(EPISODE_GROUPS), len(STEP_BINS))

    @torch.no_grad()
    def step(self, actions: Tensor, means: Tensor, latent: Tensor, rewards: Tensor, dones: Tensor, infos: dict,
             *, category: Tensor, vx: Tensor, lengths: Tensor, episode_sums: dict[str, Tensor],
             terms: dict[str, Tensor]) -> None:
        """Reduce one transition, with per-environment data captured just before reset.

        Args:
            actions: Raw actions, before clipping.
            means: Student action means.
            latent: Student adaptation estimates.
            rewards: Environment rewards before any bootstrapping.
            dones: Live terminal flags.
            infos: WtwVecEnv extras with health metrics enabled.
            category: Curriculum category indices used for this reward.
            vx: Commanded forward speeds in m/s.
            lengths: Episode lengths in policy steps, including this step.
            episode_sums: WTW episode buffers including this step, keyed by term.
            terms: Individual scaled step contributions for STRATIFIED_TERMS.
        """
        self.health.step(actions, means, latent, rewards, dones, infos)
        clipped = actions.abs() >= self.health.clip_actions
        saturated = clipped.any(-1)
        self.saturated += saturated
        # A positive run means the last completed episode was a fall. Attribute
        # the terminal action and length before advancing that environment's run.
        after_fall = self.fall_run > 0
        previous = torch.stack((~self.later, after_fall, self.later & ~after_fall))
        cells = previous[:, None, :] & _bin_masks(lengths, self.step_bounds)
        self.bin_steps += cells
        self.bin_saturated += cells & saturated
        self.bin_clipped += (cells * clipped.sum(-1)).sum(-1)
        # _log_reset replaces the whole mapping on resets. Transfer scalars only at summary time.
        self.legacy.append(infos["train/episode"])

        speed = vx.abs()
        groups = torch.cat((category == self.categories, torch.stack(
            (speed < 1, (speed >= 1) & (speed < 2), speed >= 2))))
        values = torch.stack([torch.ones_like(vx), *(terms[k] for k in STRATIFIED_TERMS)])
        self.strata[:, :4] += _group_sums(groups, values)

        if self.cohorts is None:
            self.num_actions = actions.shape[-1]
            self.keys = tuple(episode_sums)
            self.cohorts = self.strata.new_zeros(2, len(self.keys) + 3)
        if "train/health_reset" in infos:
            live = infos["time_outs_live"].bool()
            endings = torch.stack((~live, live, lengths))
            self.strata[:, 4:] += _group_sums(groups & dones, endings)
            completed = torch.stack((~self.later, self.later)) & dones
            self.cohorts[:, :3] += _group_sums(completed, endings)
            self.cohorts[:, 3:] += _group_sums(completed, torch.stack([episode_sums[k] for k in self.keys]))
            self.previous_outcome += _group_sums(previous[1:] & dones, endings)
            falls = dones & ~live
            bins = _bin_masks(lengths, self.fall_bounds)
            self.fall_lengths += ((previous & falls)[:, None, :] & bins).sum(-1)
            self.falls += falls
            self.fall_run += falls
            self.fall_run.masked_fill_(dones & live, 0)
            self.longest_run = torch.maximum(self.longest_run, self.fall_run)
            self.later |= dones

    def _falls_per_env(self) -> dict:
        """Count all environments, rounding each top fraction up to a whole environment."""
        ranked = self.falls.cpu().sort(descending=True).values
        counts = _bin_masks(ranked, ranked.new_tensor([0, 1, 4, 19, 49])).sum(-1)
        total = int(ranked.sum())
        shares = {}
        for percent in (1, 5):
            n = math.ceil(len(ranked) * percent / 100)
            shares[f"top_{percent}pct_share"] = int(ranked[:n].sum()) / total if total else None
        return dict(counts=dict(zip(FALL_COUNT_BINS, counts.tolist(), strict=True)),
                    longest_run=int(self.longest_run.max()), envs_with_run_ge_5=int((self.longest_run >= 5).sum()),
                    **_finite(shares, "no falls"))

    def _by_episode_step(self) -> dict:
        """Pool actions across steps and measure majority saturation per participating environment."""
        steps = self.bin_steps
        counts = torch.stack((self.bin_clipped, steps.sum(-1), (2 * self.bin_saturated > steps).sum(-1),
                              (steps > 0).sum(-1)), dim=-1)
        result = {}
        for group, rows in zip(EPISODE_GROUPS, counts.tolist(), strict=True):
            result[group] = {}
            for label, (clipped, n, majority, envs) in zip(STEP_BINS, rows, strict=True):
                result[group][label] = _finite(dict(
                    clipped_action_share=clipped / (n * self.num_actions) if n else None,
                    majority_saturated_env_share=majority / envs if envs else None,
                ), "no steps")
        return result

    def summary(self) -> dict:
        """Report whole-rollout, cohort, command and training-log statistics."""
        if not self.legacy:
            raise ValueError("Need at least one transition")
        health = self.health.summary()
        rates = {k: health.get(k) for k in ACTION_KEYS}
        rates.update({f"rew_{k}": health.get(f"step/rew_{k}") for k in self.keys})
        rates["majority_saturated_env_share"] = (2 * self.saturated > len(self.legacy)).double().mean().item()
        episodes = _episodes(int(health["falls"]), int(health["timeouts"]), health.get("episode_length"),
                             {f"rew_{k}": health.get(f"episode/rew_{k}") for k in self.keys})

        cohorts = {}
        for name, (falls, timeouts, length, *sums) in zip(("first", "later"), self.cohorts.tolist(), strict=True):
            count = falls + timeouts
            terms = {f"rew_{k}": s / count if count else None for k, s in zip(self.keys, sums, strict=True)}
            cohorts[name] = _episodes(int(falls), int(timeouts), length / count if count else None, terms)

        previous = {}
        for name, (falls, timeouts, length) in zip(EPISODE_GROUPS[1:], self.previous_outcome.tolist(), strict=True):
            count = int(falls + timeouts)
            previous[name] = _episodes(int(falls), int(timeouts), length / count if count else None, {"episodes": count})
        hist = {name: dict(zip(FALL_LENGTH_BINS, counts, strict=True))
                for name, counts in zip(EPISODE_GROUPS, self.fall_lengths.tolist(), strict=True)}

        strata = {"category": {}, "abs_vx_m_s": {}}
        rows = iter(self.strata.tolist())
        for field, names in (("category", self.names), ("abs_vx_m_s", SPEED_BINS)):
            for name in names:
                steps, *sums, falls, timeouts, length = next(rows)
                count = falls + timeouts
                entry = _episodes(int(falls), int(timeouts), length / count if count else None, {})
                entry["env_steps"] = int(steps)
                for k, value in zip(STRATIFIED_TERMS, sums, strict=True):
                    key = f"rew_{k}"
                    if steps and math.isfinite(value):
                        entry[key] = value / steps
                    else:
                        entry[key] = None
                        entry.setdefault("null_reasons", {})[key] = "non-finite measurement" if steps else "no steps"
                strata[field][name] = entry

        return dict(all_steps=_finite(rates), episodes=episodes, cohorts=cohorts, strata=strata,
                    legacy=legacy_blocks(self.legacy, self.log_freq), previous_outcome=previous,
                    fall_length_hist=hist, falls_per_env=self._falls_per_env(), by_episode_step=self._by_episode_step())
