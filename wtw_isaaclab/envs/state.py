"""Tensor contract between the simulator and WTW's pure functions."""

from dataclasses import dataclass

from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg


@dataclass
class WtwState:
    """N environments, B bodies, P penalised bodies, legs FL, FR, RL, RR.

    Each leg has hip, thigh, calf in that order. Commands are xy velocity
    (m/s), yaw rate (rad/s), height (m), frequency (Hz), four cycle fractions,
    swing height (m), pitch and roll (rad), width and length (m), and a scalar.
    """

    base_lin_vel: Tensor  # (N, 3) body frame, m/s
    base_ang_vel: Tensor  # (N, 3) body frame, rad/s
    base_pos: Tensor  # (N, 3) world, m
    base_quat: Tensor  # (N, 4) XYZW unit quaternion
    gravity_vec: Tensor  # (N, 3) world unit direction
    projected_gravity: Tensor  # (N, 3) body unit direction
    commands: Tensor  # (N, 15) units above
    dof_pos: Tensor  # (N, 12) rad
    dof_vel: Tensor  # (N, 12) rad/s
    last_dof_vel: Tensor  # (N, 12) rad/s
    torques: Tensor  # (N, 12) N m
    actions: Tensor  # (N, 12) dimensionless
    last_actions: Tensor  # (N, 12) dimensionless
    last_last_actions: Tensor  # (N, 12) dimensionless
    joint_pos_target: Tensor  # (N, 12) rad
    last_joint_pos_target: Tensor  # (N, 12) rad
    last_last_joint_pos_target: Tensor  # (N, 12) rad
    default_dof_pos: Tensor  # (1, 12) rad
    dof_pos_limits: Tensor  # (12, 2) soft lower and upper bounds, rad
    contact_forces: Tensor  # (N, B, 3) world, N
    foot_positions: Tensor  # (N, 4, 3) world, m
    foot_velocities: Tensor  # (N, 4, 3) world, m/s
    prev_foot_velocities: Tensor  # (N, 4, 3) world, m/s
    feet_indices: Tensor  # (4,) body IDs
    penalised_contact_indices: Tensor  # (P,) body IDs
    last_contacts: Tensor  # (N, 4) bool
    desired_contact_states: Tensor  # (N, 4) probabilities
    foot_indices: Tensor  # (N, 4) unwarped cycle fractions
    clock_inputs: Tensor  # (N, 4) dimensionless
    gait_indices: Tensor  # (N,) cycle fractions
    friction_coeffs: Tensor  # (N, 1) or (N, 4) dimensionless
    restitutions: Tensor  # (N, 1) or (N, 4) dimensionless
    motor_strengths: Tensor  # (N, 12) dimensionless
    motor_offsets: Tensor  # (N, 12) rad
    Kp_factors: Tensor  # (N, 12) dimensionless
    Kd_factors: Tensor  # (N, 12) dimensionless
    torque_limits: Tensor  # (12,) N m


def time_outs(episode_length_buf: Tensor, cfg: WtwCfg) -> Tensor:
    """Check which environments have exceeded the episode limit.

    Args:
        episode_length_buf: Completed policy steps per environment, shape (N,).
        cfg: Episode duration and policy timing settings.

    Returns:
        Boolean timeout mask of shape (N,).
    """
    # WTW-QUIRK: Strict > makes episodes last 1002 steps for max_episode_length 1001.
    return episode_length_buf > cfg.max_episode_length
