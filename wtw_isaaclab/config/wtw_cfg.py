"""Effective Go1 training settings from Cfg, config_go1 and train_go1, in SI units."""

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EnvCfg:
    num_envs: int = 4000
    num_observations: int = 70
    num_privileged_obs: int = 2
    num_actions: int = 12
    num_observation_history: int = 30
    episode_length_s: int = 20
    observe_command: bool = True
    observe_two_prev_actions: bool = True
    observe_clock_inputs: bool = True
    observe_gait_commands: bool = True


@dataclass
class CommandsCfg:
    num_commands: int = 15
    resampling_time: int = 10
    curriculum_type: str = 'RewardThresholdCurriculum'
    curriculum_seed: int = 100
    exclusive_phase_offset: bool = False
    binary_phases: bool = True
    pacing_offset: bool = False
    balance_gait_distribution: bool = True
    gaitwise_curricula: bool = True
    lin_vel_x: list[float] = field(default_factory=lambda: [-1.0, 1.0])
    lin_vel_y: list[float] = field(default_factory=lambda: [-0.6, 0.6])
    ang_vel_yaw: list[float] = field(default_factory=lambda: [-1.0, 1.0])
    body_height_cmd: list[float] = field(default_factory=lambda: [-0.25, 0.15])
    limit_vel_x: list[float] = field(default_factory=lambda: [-5.0, 5.0])
    limit_vel_y: list[float] = field(default_factory=lambda: [-0.6, 0.6])
    limit_vel_yaw: list[float] = field(default_factory=lambda: [-5.0, 5.0])
    limit_body_height: list[float] = field(default_factory=lambda: [-0.25, 0.15])
    limit_gait_phase: list[float] = field(default_factory=lambda: [0.0, 1.0])
    limit_gait_offset: list[float] = field(default_factory=lambda: [0.0, 1.0])
    limit_gait_bound: list[float] = field(default_factory=lambda: [0.0, 1.0])
    limit_gait_frequency: list[float] = field(default_factory=lambda: [2.0, 4.0])
    limit_gait_duration: list[float] = field(default_factory=lambda: [0.5, 0.5])
    limit_footswing_height: list[float] = field(default_factory=lambda: [0.03, 0.35])
    limit_body_pitch: list[float] = field(default_factory=lambda: [-0.4, 0.4])
    limit_body_roll: list[float] = field(default_factory=lambda: [-0.0, 0.0])
    limit_aux_reward_coef: list[float] = field(default_factory=lambda: [0.0, 0.01])
    limit_stance_width: list[float] = field(default_factory=lambda: [0.1, 0.45])
    limit_stance_length: list[float] = field(default_factory=lambda: [0.35, 0.45])
    num_bins_vel_x: int = 21
    num_bins_vel_y: int = 1
    num_bins_vel_yaw: int = 21
    num_bins_body_height: int = 1
    num_bins_gait_frequency: int = 1
    num_bins_gait_phase: int = 1
    num_bins_gait_offset: int = 1
    num_bins_gait_bound: int = 1
    num_bins_gait_duration: int = 1
    num_bins_footswing_height: int = 1
    num_bins_body_pitch: int = 1
    num_bins_body_roll: int = 1
    num_bins_aux_reward_coef: int = 1
    num_bins_stance_width: int = 1
    num_bins_stance_length: int = 1
    gait_phase_cmd_range: list[float] = field(default_factory=lambda: [0.0, 1.0])
    gait_offset_cmd_range: list[float] = field(default_factory=lambda: [0.0, 1.0])
    gait_bound_cmd_range: list[float] = field(default_factory=lambda: [0.0, 1.0])
    gait_frequency_cmd_range: list[float] = field(default_factory=lambda: [2.0, 4.0])
    gait_duration_cmd_range: list[float] = field(default_factory=lambda: [0.5, 0.5])
    footswing_height_range: list[float] = field(default_factory=lambda: [0.03, 0.35])
    body_pitch_range: list[float] = field(default_factory=lambda: [-0.4, 0.4])
    body_roll_range: list[float] = field(default_factory=lambda: [-0.0, 0.0])
    aux_reward_coef_range: list[float] = field(default_factory=lambda: [0.0, 0.01])
    stance_width_range: list[float] = field(default_factory=lambda: [0.1, 0.45])
    stance_length_range: list[float] = field(default_factory=lambda: [0.35, 0.45])


@dataclass
class CurriculumThresholdsCfg:
    tracking_lin_vel: float = 0.8
    tracking_ang_vel: float = 0.7
    tracking_contacts_shaped_force: float = 0.9
    tracking_contacts_shaped_vel: float = 0.9


@dataclass
class InitStateCfg:
    default_joint_angles: dict[str, float] = field(default_factory=lambda: {
        'FL_hip_joint': 0.1,
        'RL_hip_joint': 0.1,
        'FR_hip_joint': -0.1,
        'RR_hip_joint': -0.1,
        'FL_thigh_joint': 0.8,
        'RL_thigh_joint': 1.0,
        'FR_thigh_joint': 0.8,
        'RR_thigh_joint': 1.0,
        'FL_calf_joint': -1.5,
        'RL_calf_joint': -1.5,
        'FR_calf_joint': -1.5,
        'RR_calf_joint': -1.5,
    })


@dataclass
class ControlCfg:
    control_type: str = 'actuator_net'
    stiffness: dict[str, float] = field(default_factory=lambda: {'joint': 20.0})
    damping: dict[str, float] = field(default_factory=lambda: {'joint': 0.5})
    action_scale: float = 0.25
    hip_scale_reduction: float = 0.5
    decimation: int = 4


@dataclass
class AssetCfg:
    foot_name: str = 'foot'
    penalize_contacts_on: list[str] = field(default_factory=lambda: ['thigh', 'calf'])
    terminate_after_contacts_on: list[str] = field(default_factory=lambda: ['base'])


@dataclass
class RewardsCfg:
    tracking_sigma: float = 0.25
    tracking_sigma_yaw: float = 0.25
    base_height_target: float = 0.3
    gait_force_sigma: float = 100.0
    gait_vel_sigma: float = 10.0
    max_contact_force: float = 100.0
    kappa_gait_probs: float = 0.07
    only_positive_rewards: bool = False
    only_positive_rewards_ji22_style: bool = True
    sigma_rew_neg: float = 0.02


@dataclass
class RewardScalesCfg:
    termination: float = -0.0
    tracking_lin_vel: float = 1.0
    tracking_ang_vel: float = 0.5
    lin_vel_z: float = -0.02
    ang_vel_xy: float = -0.001
    orientation: float = 0.0
    torques: float = -0.0001
    dof_vel: float = -0.0001
    dof_acc: float = -2.5e-07
    base_height: float = 0.0
    feet_air_time: float = 0.0
    collision: float = -5.0
    feet_stumble: float = -0.0
    action_rate: float = -0.01
    stand_still: float = -0.0
    tracking_lin_vel_lat: float = 0.0
    tracking_lin_vel_long: float = 0.0
    tracking_contacts: float = 0.0
    tracking_contacts_shaped: float = 0.0
    tracking_contacts_shaped_force: float = 4.0
    tracking_contacts_shaped_vel: float = 4.0
    jump: float = 10.0
    energy: float = 0.0
    energy_expenditure: float = 0.0
    survival: float = 0.0
    dof_pos_limits: float = -10.0
    feet_contact_forces: float = 0.0
    feet_slip: float = -0.04
    feet_clearance_cmd_linear: float = -30.0
    dof_pos: float = -0.0
    action_smoothness_1: float = -0.1
    action_smoothness_2: float = -0.1
    base_motion: float = 0.0
    feet_impact_vel: float = -0.0
    raibert_heuristic: float = -10.0
    estimation_bonus: float = 0.0
    feet_clearance: float = -0.0
    feet_clearance_cmd: float = -0.0
    orientation_control: float = -5.0
    tracking_stance_width: float = -0.0
    tracking_stance_length: float = -0.0
    hop_symmetry: float = 0.0


@dataclass
class NormalizationCfg:
    clip_observations: float = 100.0
    friction_range: list[float] = field(default_factory=lambda: [0, 1])
    restitution_range: list[float] = field(default_factory=lambda: [0, 1.0])


@dataclass
class ObsScalesCfg:
    lin_vel: float = 2.0
    ang_vel: float = 0.25
    dof_pos: float = 1.0
    dof_vel: float = 0.05
    body_height_cmd: float = 2.0
    gait_phase_cmd: float = 1.0
    gait_freq_cmd: float = 1.0
    footswing_height_cmd: float = 0.15
    body_pitch_cmd: float = 0.3
    body_roll_cmd: float = 0.3
    aux_reward_cmd: float = 1.0
    stance_width_cmd: float = 1.0
    stance_length_cmd: float = 1.0


@dataclass
class NoiseCfg:
    add_noise: bool = True
    noise_level: float = 1.0


@dataclass
class NoiseScalesCfg:
    dof_pos: float = 0.01
    dof_vel: float = 1.5
    gravity: float = 0.05


@dataclass
class DomainRandCfg:
    lag_timesteps: int = 6
    randomize_lag_timesteps: bool = True


@dataclass
class SimCfg:
    dt: float = 0.005


@dataclass
class WtwCfg:
    env: EnvCfg = field(default_factory=EnvCfg)
    commands: CommandsCfg = field(default_factory=CommandsCfg)
    curriculum_thresholds: CurriculumThresholdsCfg = field(default_factory=CurriculumThresholdsCfg)
    init_state: InitStateCfg = field(default_factory=InitStateCfg)
    control: ControlCfg = field(default_factory=ControlCfg)
    asset: AssetCfg = field(default_factory=AssetCfg)
    rewards: RewardsCfg = field(default_factory=RewardsCfg)
    reward_scales: RewardScalesCfg = field(default_factory=RewardScalesCfg)
    normalization: NormalizationCfg = field(default_factory=NormalizationCfg)
    obs_scales: ObsScalesCfg = field(default_factory=ObsScalesCfg)
    noise: NoiseCfg = field(default_factory=NoiseCfg)
    noise_scales: NoiseScalesCfg = field(default_factory=NoiseScalesCfg)
    domain_rand: DomainRandCfg = field(default_factory=DomainRandCfg)
    sim: SimCfg = field(default_factory=SimCfg)

    @property
    def dt(self) -> float:
        """Compute the policy period from the physics step and decimation.

        Returns:
            Duration of one policy step in seconds.
        """
        # WTW-QUIRK: IsaacGym stores SimParams.dt as float32, so the 20 s
        # Go1 episode has max_episode_length 1001 after rounding up.
        return self.control.decimation * float(np.float32(self.sim.dt))

    @property
    def max_episode_length(self) -> int:
        """Round the configured episode duration up to whole policy steps.

        Returns:
            Last step count allowed before timeout.
        """
        return math.ceil(self.env.episode_length_s / self.dt)


def go1_cfg() -> WtwCfg:
    """Build the effective WTW Go1 training configuration.

    Returns:
        A fresh configuration with the config_go1 and train_go1 overrides.
    """
    return WtwCfg()
