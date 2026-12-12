"""Go1 training observations and uniform noise amplitudes."""

import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg

from .math_utils import get_scale_shift
from .state import WtwState


def noise_scale_vec(cfg: WtwCfg) -> Tensor:
    """Compute uniform noise amplitudes in scaled observation units.

    Args:
        cfg: Observation layout, scales and noise levels for gravity direction,
            joint position (rad) and joint velocity (rad/s).

    Returns:
        One half-width per actor feature, shape (70,) for Go1.
    """
    n, s = cfg.noise_scales, cfg.obs_scales
    level = cfg.noise.noise_level
    joints = cfg.env.num_actions
    command_dims = cfg.commands.num_commands if cfg.env.observe_command else 0
    action_dims = joints * (2 if cfg.env.observe_two_prev_actions else 1)
    clock_dims = 4 if cfg.env.observe_clock_inputs else 0
    return torch.cat((
        torch.ones(3) * n.gravity * level,
        torch.zeros(command_dims),
        torch.ones(joints) * n.dof_pos * level * s.dof_pos,
        torch.ones(joints) * n.dof_vel * level * s.dof_vel,
        torch.zeros(action_dims + clock_dims),
    ))


def compute_observations(state: WtwState, cfg: WtwCfg, *,
                         generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
    """Build clipped actor and privileged observations.

    Args:
        state: Batch of N environments with joint angles (rad), velocities
            (rad/s), commands, projected gravity, actions and gait clocks.
        cfg: Feature selection, scaling, noise and clipping settings.
        generator: Random stream for enabled actor noise before clipping.
            Omitting it produces clean observations without drawing samples.

    Returns:
        Go1 actor features of shape (N, 70) and normalized friction and
        restitution coefficients of shape (N, 2).

    Raises:
        ValueError: If the privileged feature count differs from the configured size.
    """
    s = cfg.obs_scales
    scale = state.commands.new_tensor([
        s.lin_vel, s.lin_vel, s.ang_vel, s.body_height_cmd, s.gait_freq_cmd,
        s.gait_phase_cmd, s.gait_phase_cmd, s.gait_phase_cmd, s.gait_phase_cmd,
        s.footswing_height_cmd, s.body_pitch_cmd, s.body_roll_cmd,
        s.stance_width_cmd, s.stance_length_cmd, s.aux_reward_cmd,
    ])
    # WTW-QUIRK: Caller clears last_actions before reset observations, then copies
    # pre-reset actions into last_actions only after these observations are built.
    parts = [state.projected_gravity]
    if cfg.env.observe_command:
        parts.append(state.commands * scale[:cfg.commands.num_commands])
    parts.extend(((state.dof_pos - state.default_dof_pos) * s.dof_pos,
                  state.dof_vel * s.dof_vel, state.actions))
    if cfg.env.observe_two_prev_actions:
        parts.append(state.last_actions)
    if cfg.env.observe_clock_inputs:
        parts.append(state.clock_inputs)
    obs = torch.cat(parts, dim=1)
    if generator is not None and cfg.noise.add_noise:
        noise = torch.rand(obs.shape, device=obs.device, dtype=obs.dtype, generator=generator)
        obs += (2 * noise - 1) * noise_scale_vec(cfg).to(obs.device)

    norm = cfg.normalization
    fs, fm = get_scale_shift(norm.friction_range)
    rs, rm = get_scale_shift(norm.restitution_range)
    privileged = torch.cat(((state.friction_coeffs[:, :1] - fm) * fs,
                            (state.restitutions[:, :1] - rm) * rs), dim=1)
    if privileged.shape[1] != cfg.env.num_privileged_obs:
        raise ValueError("Go1 privileged observations require friction and restitution")
    limit = norm.clip_observations
    return obs.clip(-limit, limit), privileged.clip(-limit, limit)
