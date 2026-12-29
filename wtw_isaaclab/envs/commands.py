"""Gait-wise command sampling and curriculum bookkeeping."""

import numpy as np
import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg

from .curriculum import RewardThresholdCurriculum

# Grid key, limit/bin suffix, initial sampling range (in command-vector order).
_DIMENSIONS = (
    ("x_vel", "vel_x", "lin_vel_x"),
    ("y_vel", "vel_y", "lin_vel_y"),
    ("yaw_vel", "vel_yaw", "ang_vel_yaw"),
    ("body_height", "body_height", "body_height_cmd"),
    ("gait_frequency", "gait_frequency", "gait_frequency_cmd_range"),
    ("gait_phase", "gait_phase", "gait_phase_cmd_range"),
    ("gait_offset", "gait_offset", "gait_offset_cmd_range"),
    ("gait_bounds", "gait_bound", "gait_bound_cmd_range"),
    ("gait_duration", "gait_duration", "gait_duration_cmd_range"),
    ("footswing_height", "footswing_height", "footswing_height_range"),
    ("body_pitch", "body_pitch", "body_pitch_range"),
    ("body_roll", "body_roll", "body_roll_range"),
    ("stance_width", "stance_width", "stance_width_range"),
    ("stance_length", "stance_length", "stance_length_range"),
    ("aux_reward_coef", "aux_reward_coef", "aux_reward_coef_range"),
)
_LOCAL_RANGE = np.array([0.55] * 4 + [0.35] + [0.25] * 4 + [1.0] * 6)


def resampling_env_ids(episode_length_buf: Tensor, cfg: WtwCfg) -> Tensor:
    """Find environments due for command resampling, including step zero.

    Args:
        episode_length_buf: Completed policy steps per environment, shape (N,).
        cfg: Resampling period and policy step duration in s.

    Returns:
        A flat tensor of indices at multiples of the truncated interval
        (500 policy steps for Go1).
    """
    interval = int(cfg.commands.resampling_time / cfg.dt)
    return (episode_length_buf % interval == 0).nonzero().flatten()


class CommandManager:
    """Sample commands from one seeded curriculum grid per gait category.

    Attributes:
        commands: Go1 targets of shape (N, 15) with speeds in m/s and rad/s,
            distances in m, frequency in Hz, phases in cycles and angles in rad.
        env_command_bins: Current grid cell indices, shape (N,).
        env_command_categories: Current gait category indices, shape (N,).
        freeze_curriculum: Keep sampling from fixed weights during diagnostics.
    """

    def __init__(self, cfg: WtwCfg, num_envs: int | None = None, device: str | torch.device = "cpu"):
        """Initialize the command batch and seed each grid.

        Args:
            cfg: Command ranges, curriculum settings and reward thresholds.
            num_envs: Batch size N, defaulting to cfg.env.num_envs.
            device: Torch device for the command tensor.

        Raises:
            ValueError: If the curriculum type is unsupported.
        """
        self.cfg = cfg
        self.freeze_curriculum = False
        c = cfg.commands
        if c.curriculum_type != "RewardThresholdCurriculum":
            raise ValueError(c.curriculum_type)
        if num_envs is None:
            num_envs = cfg.env.num_envs
        self.commands = torch.zeros(num_envs, c.num_commands, device=device)
        self.env_command_bins = np.zeros(num_envs, dtype=int)
        self.env_command_categories = np.zeros(num_envs, dtype=int)
        # WTW-QUIRK: "pace" is physical bound and "bound" is pace with default foot offsets.
        self.category_names = ["pronk", "trot", "pace", "bound"] if c.gaitwise_curricula else ["nominal"]
        grid = {key: (*getattr(c, f"limit_{suffix}"), getattr(c, f"num_bins_{suffix}"))
                for key, suffix, _ in _DIMENSIONS}
        low, high = np.array([getattr(c, field) for _, _, field in _DIMENSIONS]).T
        self.curricula = [RewardThresholdCurriculum(c.curriculum_seed, **grid) for _ in self.category_names]
        for curriculum in self.curricula:
            curriculum.set_to(low, high)

    def _update(self, ids: Tensor, command_sums: dict[str, Tensor]) -> None:
        cfg = self.cfg
        # WTW-QUIRK: Short episodes still use the full interval (500 Go1 steps).
        length = min(cfg.max_episode_length, int(cfg.commands.resampling_time / cfg.dt))
        thresholds = {key: threshold * (getattr(cfg.reward_scales, key) * cfg.dt)
                      for key, threshold in vars(cfg.curriculum_thresholds).items() if key in command_sums}
        if not thresholds:
            return
        rows = ids.cpu().numpy()
        for i, curriculum in enumerate(self.curricula):
            mask = self.env_command_categories[rows] == i
            old_bins = self.env_command_bins[rows[mask]]
            batch = ids[mask]
            rewards = [command_sums[key][batch] / length for key in thresholds]
            curriculum.update(old_bins, rewards, list(thresholds.values()), local_range=_LOCAL_RANGE)

    def _transform(self, groups: list[Tensor], exclusive: bool = False) -> None:
        for i, ids in enumerate(groups):
            if i == 0:
                self.commands[ids, 5:8] = (self.commands[ids, 5:8] / 2 - 0.25) % 1
            else:
                value = self.commands[ids, 4 + i]
                self.commands[ids, 5:8] = 0
                self.commands[ids, 4 + i] = value if exclusive else value / 2 + 0.25

    def postprocess(self, env_ids: Tensor) -> None:
        """Round binary phases and zero planar speeds at or below 0.2 m/s in the selected rows."""
        c = self.cfg.commands
        if c.num_commands > 5 and c.binary_phases:
            self.commands[env_ids, 5:8] = torch.round(2 * self.commands[env_ids, 5:8]) / 2 % 1
        self.commands[env_ids, :2] *= self.commands[env_ids, :2].norm(dim=1, keepdim=True) > 0.2

    def resample(self, env_ids: Tensor, command_sums: dict[str, Tensor]) -> None:
        """Update previous bins and sample new commands for selected rows.

        Args:
            env_ids: Environment indices of shape (K,) to resample.
            command_sums: Per-term totals of shape (N,) since the last
                draw. Selected entries are zeroed in place after sampling.
        """
        if not len(env_ids):
            return
        if not self.freeze_curriculum:
            self._update(env_ids, command_sums)
        c = self.cfg.commands
        rand = torch.rand(len(env_ids), device=self.commands.device)
        count = len(self.curricula)
        groups = [env_ids[(rand >= i / count) & (rand < (i + 1) / count)] for i in range(count)]
        for i, (ids, curriculum) in enumerate(zip(groups, self.curricula)):
            if not len(ids):
                continue
            values, bins = curriculum.sample(len(ids))
            rows = ids.cpu().numpy()
            self.env_command_bins[rows] = bins
            self.env_command_categories[rows] = i
            self.commands[ids] = self.commands.new_tensor(values[:, :c.num_commands])

        if c.num_commands > 5:
            if c.gaitwise_curricula:
                self._transform(groups)
            elif c.exclusive_phase_offset:
                r = torch.rand_like(rand)
                self._transform([env_ids[:0], env_ids[r < .34], env_ids[(r >= .34) & (r < .67)],
                                 env_ids[r >= .67]], exclusive=True)
            elif c.balance_gait_distribution:
                r = torch.rand_like(rand)
                self._transform([env_ids[r <= .25], env_ids[(r >= .25) & (r < .5)],
                                 env_ids[(r >= .5) & (r < .75)], env_ids[r >= .75]])
        self.postprocess(env_ids)
        for total in command_sums.values():
            total[env_ids] = 0
