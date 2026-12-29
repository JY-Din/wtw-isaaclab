"""CoRL reward terms and WTW policy-step accumulation.

Each _reward_<name>(state, cfg) mirrors CoRLRewards._reward_<name> and
returns an unscaled tensor of shape (N,), one value per environment.
The WtwState batch supplies physical quantities in SI units and WtwCfg
supplies targets, tolerances and the policy period in seconds. The feet_slip
term also updates state.last_contacts for the next step.
"""

import warnings

import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg

from .math_utils import quat_apply_yaw, quat_conjugate, quat_from_angle_axis, quat_mul, quat_rotate_inverse
from .state import WtwState


def _reward_tracking_lin_vel(state: WtwState, cfg: WtwCfg) -> Tensor:
    error = (state.commands[:, :2] - state.base_lin_vel[:, :2]).square().sum(1)
    return torch.exp(-error / cfg.rewards.tracking_sigma)


def _reward_tracking_ang_vel(state: WtwState, cfg: WtwCfg) -> Tensor:
    error = (state.commands[:, 2] - state.base_ang_vel[:, 2]).square()
    return torch.exp(-error / cfg.rewards.tracking_sigma_yaw)


def _reward_lin_vel_z(state: WtwState, cfg: WtwCfg) -> Tensor:
    return state.base_lin_vel[:, 2].square()


def _reward_ang_vel_xy(state: WtwState, cfg: WtwCfg) -> Tensor:
    return state.base_ang_vel[:, :2].square().sum(1)


def _reward_orientation(state: WtwState, cfg: WtwCfg) -> Tensor:
    return state.projected_gravity[:, :2].square().sum(1)


def _reward_torques(state: WtwState, cfg: WtwCfg) -> Tensor:
    return state.torques.square().sum(1)


def _reward_dof_acc(state: WtwState, cfg: WtwCfg) -> Tensor:
    return ((state.last_dof_vel - state.dof_vel) / cfg.dt).square().sum(1)


def _reward_action_rate(state: WtwState, cfg: WtwCfg) -> Tensor:
    return (state.last_actions - state.actions).square().sum(1)


def _reward_collision(state: WtwState, cfg: WtwCfg) -> Tensor:
    return (state.contact_forces[:, state.penalised_contact_indices].norm(dim=-1) > 0.1).float().sum(1)


def soft_position_limits(low: Tensor, high: Tensor, fraction: float) -> Tensor:
    """Return centered joint bounds (rad) covering a fraction of each URDF range."""
    mid = (low + high) / 2
    radius = (high - low) * fraction / 2
    return torch.stack((mid - radius, mid + radius), 1)


def _reward_dof_pos_limits(state: WtwState, cfg: WtwCfg) -> Tensor:
    low, high = state.dof_pos_limits.unbind(1)
    return ((low - state.dof_pos).clip(min=0) + (state.dof_pos - high).clip(min=0)).sum(1)


def _reward_jump(state: WtwState, cfg: WtwCfg) -> Tensor:
    return -(state.base_pos[:, 2] - (state.commands[:, 3] + cfg.rewards.base_height_target)).square()


def _reward_tracking_contacts_shaped_force(state: WtwState, cfg: WtwCfg) -> Tensor:
    forces = state.contact_forces[:, state.feet_indices].norm(dim=-1)
    penalty = 1 - torch.exp(-forces.square() / cfg.rewards.gait_force_sigma)
    return -((1 - state.desired_contact_states) * penalty).mean(1)


def _reward_tracking_contacts_shaped_vel(state: WtwState, cfg: WtwCfg) -> Tensor:
    speed = state.foot_velocities.norm(dim=-1)
    penalty = 1 - torch.exp(-speed.square() / cfg.rewards.gait_vel_sigma)
    return -(state.desired_contact_states * penalty).mean(1)


def _reward_dof_pos(state: WtwState, cfg: WtwCfg) -> Tensor:
    return (state.dof_pos - state.default_dof_pos).square().sum(1)


def _reward_dof_vel(state: WtwState, cfg: WtwCfg) -> Tensor:
    return state.dof_vel.square().sum(1)


def _reward_action_smoothness_1(state: WtwState, cfg: WtwCfg) -> Tensor:
    diff = state.joint_pos_target - state.last_joint_pos_target
    # WTW-QUIRK: Zero actions mask individual joints, even mid-episode.
    return (diff.square() * (state.last_actions != 0)).sum(1)


def _reward_action_smoothness_2(state: WtwState, cfg: WtwCfg) -> Tensor:
    diff = state.joint_pos_target - 2 * state.last_joint_pos_target + state.last_last_joint_pos_target
    return (diff.square() * (state.last_actions != 0) * (state.last_last_actions != 0)).sum(1)


def _reward_feet_slip(state: WtwState, cfg: WtwCfg) -> Tensor:
    contact = state.contact_forces[:, state.feet_indices, 2] > 1
    filtered = contact | state.last_contacts
    # WTW-QUIRK: Only evaluating this term advances the contact filter.
    state.last_contacts = contact
    return (filtered * state.foot_velocities[:, :, :2].norm(dim=2).square()).sum(1)


def _reward_feet_contact_vel(state: WtwState, cfg: WtwCfg) -> Tensor:
    near_ground = state.foot_positions[:, :, 2] < 0.03
    return (near_ground * state.foot_velocities.norm(dim=2).square()).sum(1)


def _reward_feet_contact_forces(state: WtwState, cfg: WtwCfg) -> Tensor:
    forces = state.contact_forces[:, state.feet_indices].norm(dim=-1)
    return (forces - cfg.rewards.max_contact_force).clip(min=0).sum(1)


def _reward_feet_clearance_cmd_linear(state: WtwState, cfg: WtwCfg) -> Tensor:
    phases = 1 - (1 - (state.foot_indices * 2 - 1).clip(0, 1) * 2).abs()
    target = state.commands[:, 9:10] * phases + 0.02
    return ((target - state.foot_positions[:, :, 2]).square() * (1 - state.desired_contact_states)).sum(1)


def _reward_feet_impact_vel(state: WtwState, cfg: WtwCfg) -> Tensor:
    contact = state.contact_forces[:, state.feet_indices].norm(dim=-1) > 1
    return (contact * state.prev_foot_velocities[:, :, 2].clip(-100, 0).square()).sum(1)


def _reward_orientation_control(state: WtwState, cfg: WtwCfg) -> Tensor:
    c = state.commands
    roll = quat_from_angle_axis(-c[:, 11], c.new_tensor([1, 0, 0]))
    pitch = quat_from_angle_axis(-c[:, 10], c.new_tensor([0, 1, 0]))
    desired = quat_rotate_inverse(quat_mul(roll, pitch), state.gravity_vec)
    return (state.projected_gravity[:, :2] - desired[:, :2]).square().sum(1)


def _reward_raibert_heuristic(state: WtwState, cfg: WtwCfg) -> Tensor:
    feet = state.foot_positions - state.base_pos[:, None]
    body = quat_apply_yaw(quat_conjugate(state.base_quat)[:, None], feet)
    c = state.commands
    width = c[:, 12:13] if cfg.commands.num_commands >= 13 else 0.3
    length = c[:, 13:14] if cfg.commands.num_commands >= 14 else 0.45
    front = c.new_tensor([1, 1, -1, -1])
    left = c.new_tensor([1, -1, 1, -1])
    phase = (1 - state.foot_indices * 2).abs() - 0.5
    half_period = 0.5 / c[:, 4:5]
    x = front * (length / 2) + phase * c[:, :1] * half_period
    y = left * (width / 2) + phase * (c[:, 2:3] * length / 2) * half_period * front
    return (torch.stack((x, y), 2) - body[:, :, :2]).abs().square().sum((1, 2))


class RewardManager:
    """Combine per-step rewards and track totals for N environments.

    Attributes:
        reward_scales: Nonzero term scales multiplied by the policy period (s).
        episode_sums: Per-term totals and combined reward, each of shape (N,).
        command_sums: Term totals and tracking statistics of shape (N,) for
            the command curriculum.
    """

    def __init__(self, cfg: WtwCfg, num_envs: int | None = None, device: str | torch.device = "cpu"):
        """Select active terms and allocate zero-filled accumulators.

        Args:
            cfg: Reward scales, combination rules and policy timing.
            num_envs: Batch size N, defaulting to cfg.env.num_envs.
            device: Torch device for the accumulators.
        """
        self.cfg = cfg
        if num_envs is None:
            num_envs = cfg.env.num_envs
        self.reward_scales = {k: v * cfg.dt for k, v in vars(cfg.reward_scales).items() if v != 0}
        self.reward_functions = {}
        for name in self.reward_scales:
            if name == "termination":
                continue
            term = globals().get("_reward_" + name)
            if term is None:
                warnings.warn(f"Missing reward term {name}", stacklevel=2)
            else:
                self.reward_functions[name] = term
        extras = ("lin_vel_raw", "ang_vel_raw", "lin_vel_residual", "ang_vel_residual", "ep_timesteps")
        self.episode_sums = {k: torch.zeros(num_envs, device=device) for k in (*self.reward_scales, "total")}
        self.command_sums = {k: torch.zeros(num_envs, device=device) for k in (*self.reward_scales, *extras)}

    def compute_reward(self, state: WtwState, termination: Tensor | None = None, *,
                       step_means: dict[str, Tensor] | None = None, num_train_envs: int | None = None) -> Tensor:
        """Compute one policy step and accumulate episode and command totals.

        Args:
            state: Batch of N environments. The feet_slip term updates
                last_contacts in place when enabled.
            termination: Unscaled indicator of non-timeout terminations,
                shape (N,). Required when the termination scale is nonzero.
            step_means: Optional output mapping from rew_<term> to the mean
                increment of each episode sum over the training environments.
            num_train_envs: Number of leading training rows, defaulting to N.

        Returns:
            Combined rewards of shape (N,), including any termination reward
            added after clipping.

        Raises:
            ValueError: If termination is required but omitted.
        """
        # DEVIATION: CoRLRewards lacks _reward_termination. Accept an explicit
        # non-timeout indicator to support optional penalties (default scale 0).
        if "termination" in self.reward_scales and termination is None:
            raise ValueError("Nonzero termination scale requires a termination tensor")
        total = torch.zeros_like(self.episode_sums["total"])
        pos, neg = torch.zeros_like(total), torch.zeros_like(total)
        for name, term in self.reward_functions.items():
            scale = self.reward_scales[name]
            rew = term(state, self.cfg) * scale
            total += rew
            # WTW-QUIRK: Classify the whole batch by its sum, including ties in pos.
            sign = rew.sum()
            pos += torch.where(sign >= 0, rew, 0)
            neg += torch.where(sign < 0, rew, 0)
            self.episode_sums[name] += rew
            # DEVIATION: report the scaled contribution before any curriculum offset.
            if step_means is not None:
                step_means[f"rew_{name}"] = rew[:num_train_envs].mean()
            # WTW-QUIRK: Contact curriculum counts the remaining fraction of maximum.
            if name in ("tracking_contacts_shaped_force", "tracking_contacts_shaped_vel"):
                self.command_sums[name] += scale + rew
            else:
                self.command_sums[name] += rew

        rewards = self.cfg.rewards
        if rewards.only_positive_rewards:
            total = total.clip(min=0)
        elif rewards.only_positive_rewards_ji22_style:
            total = pos * torch.exp(neg / rewards.sigma_rew_neg)
        # WTW-QUIRK: Episode total excludes the post-clipping termination reward.
        self.episode_sums["total"] += total
        # DEVIATION: match the episode total even when termination is enabled.
        if step_means is not None:
            step_means["rew_total"] = total[:num_train_envs].mean()
        if "termination" in self.reward_scales:
            rew = termination * self.reward_scales["termination"]
            total += rew
            self.episode_sums["termination"] += rew
            # DEVIATION: track the separate termination contribution as well.
            if step_means is not None:
                step_means["rew_termination"] = rew[:num_train_envs].mean()
            self.command_sums["termination"] += rew
        lin, ang = state.base_lin_vel[:, 0], state.base_ang_vel[:, 2]
        self.command_sums["lin_vel_raw"] += lin
        self.command_sums["ang_vel_raw"] += ang
        self.command_sums["lin_vel_residual"] += (lin - state.commands[:, 0]).square()
        self.command_sums["ang_vel_residual"] += (ang - state.commands[:, 2]).square()
        self.command_sums["ep_timesteps"] += 1
        return total

    def reset(self, env_ids: Tensor) -> None:
        """Zero episode and command totals in place.

        Args:
            env_ids: Environment indices of shape (K,) to reset.
        """
        for sums in (self.episode_sums, self.command_sums):
            for total in sums.values():
                total[env_ids] = 0
