"""Go1 substep actuation, with joints grouped by leg in FR, FL, RR, RL order."""

from pathlib import Path

import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg

from .state import WtwState


class LagBuffer:
    """Delay joint offsets by a fixed number of physics substeps.

    Attributes:
        buffer: Oldest-first queue of lag_steps + 1 tensors of shape (N, J)
            holding scaled joint offsets in rad.
    """

    def __init__(self, num_envs: int, num_joints: int, lag_steps: int, device: str | torch.device):
        """Initialize all queued offsets to zero.

        Args:
            num_envs: Batch size N.
            num_joints: Number of joints J per robot.
            lag_steps: Delay in physics substeps (six or 0.030 s for Go1).
            device: Torch device for the queue.
        """
        self.buffer = [torch.zeros(num_envs, num_joints, device=device) for _ in range(lag_steps + 1)]

    def push(self, x: Tensor) -> Tensor:
        """Advance the queue by one physics substep.

        Args:
            x: Scaled joint offsets in rad, shape (N, J).

        Returns:
            Delayed offsets in rad, shape (N, J).
        """
        self.buffer = self.buffer[1:] + [x.clone()]
        return self.buffer[0]

    def reset(self, env_ids: Tensor) -> None:
        """Clear all queued offsets for environments starting a new episode.

        Args:
            env_ids: Environment indices of shape (K,) to reset.
        """
        for item in self.buffer:
            item[env_ids] = 0


class ActuatorNetGo1:
    """Predict Go1 joint torques at each physics substep.

    Attributes:
        errors: Two previous batches of position errors (rad), newest first.
        velocities: Matching joint velocities (rad/s). Both histories contain
            tensors of shape (N, 12) and persist across episode resets.
    """

    def __init__(self, path: str | Path, num_envs: int, device: str | torch.device):
        """Load the shared joint model and initialize its histories to zero.

        Args:
            path: Path to the Go1 TorchScript actuator model.
            num_envs: Batch size N.
            device: Torch device for the model and history tensors.
        """
        self.net = torch.jit.load(str(path), map_location=device)
        # WTW-QUIRK: Unlike the lag buffer, these two histories survive episode resets.
        self.errors = (torch.zeros(num_envs, 12, device=device), torch.zeros(num_envs, 12, device=device))
        self.velocities = tuple(torch.zeros_like(x) for x in self.errors)

    def __call__(self, pos_err: Tensor, vel: Tensor) -> Tensor:
        """Predict torques and advance both histories by one physics substep.

        Args:
            pos_err: Measured angle minus target plus motor offset in rad,
                shape (N, 12).
            vel: Joint velocities in rad/s, shape (N, 12).

        Returns:
            Predicted torques in N·m before strength scaling and clipping,
            shape (N, 12).
        """
        features = torch.stack((pos_err, *self.errors, vel, *self.velocities), -1)
        torque = self.net(features.view(-1, 6)).view_as(pos_err)
        self.errors = (pos_err.clone(), self.errors[0])
        self.velocities = (vel.clone(), self.velocities[0])
        return torque


def pd_torque(q_target: Tensor, q: Tensor, qd: Tensor, kp: float | Tensor, kd: float | Tensor,
              kp_factor: Tensor, kd_factor: Tensor, motor_offset: Tensor) -> Tensor:
    """Compute proportional and derivative feedback for N robots with J joints.

    Args:
        q_target: Target angles in rad, shape (N, J).
        q: Measured angles in rad, shape (N, J).
        qd: Angular velocities in rad/s, shape (N, J).
        kp: Stiffness in N·m/rad, scalar or broadcastable to (N, J).
        kd: Damping in N·m·s/rad, scalar or broadcastable to (N, J).
        kp_factor: Dimensionless stiffness multipliers, shape (N, J).
        kd_factor: Dimensionless damping multipliers, shape (N, J).
        motor_offset: Additive target offsets in rad, shape (N, J).

    Returns:
        Unclipped torques in N·m, shape (N, J).
    """
    return kp * kp_factor * (q_target - q + motor_offset) - kd * kd_factor * qd


def compute_torques(state: WtwState, cfg: WtwCfg, lag: LagBuffer | None = None,
                    actuator_net: ActuatorNetGo1 | None = None) -> Tensor:
    """Update state.joint_pos_target (rad) and return torques (N m) for one substep.

    Args:
        state: Batch of N robots with clipped actions, joint angles (rad),
            velocities (rad/s) and motor parameters. The target angles are
            written to state.joint_pos_target, shape (N, 12).
        cfg: Action scaling, controller and lag settings.
        lag: Offset queue advanced once per substep when lag is enabled.
        actuator_net: Stateful joint model for actuator_net control.

    Returns:
        Strength-scaled torques clipped to the joint limits in N·m, shape
        (N, 12). The caller stores these in state.torques.

    Raises:
        ValueError: If the configured lag queue or actuator network is missing.
        NameError: If the controller type is unsupported.
    """
    control = cfg.control
    scaled = state.actions[:, :12] * control.action_scale
    scaled[:, [0, 3, 6, 9]] *= control.hip_scale_reduction
    # WTW-QUIRK: "randomize" enables a fixed lag, advanced on every sim substep.
    if cfg.domain_rand.randomize_lag_timesteps:
        if lag is None:
            raise ValueError("Lag enabled without a LagBuffer")
        scaled = lag.push(scaled)
    state.joint_pos_target = scaled + state.default_dof_pos
    if control.control_type == "actuator_net":
        if actuator_net is None:
            raise ValueError("Missing Go1 actuator network")
        error = state.dof_pos - state.joint_pos_target + state.motor_offsets
        torque = actuator_net(error, state.dof_vel)
    elif control.control_type == "P":
        torque = pd_torque(state.joint_pos_target, state.dof_pos, state.dof_vel,
                           control.stiffness["joint"], control.damping["joint"],
                           state.Kp_factors, state.Kd_factors, state.motor_offsets)
    else:
        raise NameError(f"Unknown controller type: {control.control_type}")
    return (torque * state.motor_strengths).clip(-state.torque_limits, state.torque_limits)
