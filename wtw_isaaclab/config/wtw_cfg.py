"""Effective Go1 training settings from Cfg, config_go1 and train_go1, in SI units."""

import math
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from typing import get_args

import numpy as np

from wtw_isaaclab.assets.specs import get_spec


@dataclass
class EnvCfg:
    send_timeouts: bool = True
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
    # DEVIATION: WTW training never calls go1_gym/envs/wrappers/history_wrapper.py:32.
    # False preserves WTW's default of keeping history across episodes.
    reset_history_on_episode_reset: bool = False


@dataclass
class CommandsCfg:
    command_curriculum: bool = True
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
    """Initial pose (m, XYZW), velocities (m/s, rad/s) and joint angles (rad)."""

    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.34])
    rot: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])
    lin_vel: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    ang_vel: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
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
    soft_dof_pos_limit: float = 0.9
    use_terminal_body_height: bool = True
    terminal_body_height: float = 0.05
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
    clip_actions: float = 10.0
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
    """WTW randomization intervals (s), mass (kg), offsets (m or rad), gravity (m/s²) and pushes (m/s)."""

    rand_interval_s: int = 4
    randomize_rigids_after_start: bool = False
    randomize_friction: bool = True
    friction_range: list[float] = field(default_factory=lambda: [0.1, 3.0])
    randomize_restitution: bool = True
    restitution_range: list[float] = field(default_factory=lambda: [0.0, 0.4])
    randomize_base_mass: bool = True
    added_mass_range: list[float] = field(default_factory=lambda: [-1.0, 3.0])
    randomize_com_displacement: bool = False
    com_displacement_range: list[float] = field(default_factory=lambda: [-0.15, 0.15])
    randomize_motor_strength: bool = True
    motor_strength_range: list[float] = field(default_factory=lambda: [0.9, 1.1])
    randomize_Kp_factor: bool = False
    Kp_factor_range: list[float] = field(default_factory=lambda: [0.8, 1.3])
    randomize_Kd_factor: bool = False
    Kd_factor_range: list[float] = field(default_factory=lambda: [0.5, 1.5])
    gravity_rand_interval_s: float = 8.0
    gravity_impulse_duration: float = 0.99
    randomize_gravity: bool = True
    gravity_range: list[float] = field(default_factory=lambda: [-1.0, 1.0])
    push_robots: bool = False
    push_interval_s: int = 15
    max_push_vel_xy: float = 0.5
    randomize_lag_timesteps: bool = True
    lag_timesteps: int = 6
    restitution: float = 0.5
    randomize_friction_indep: bool = False
    randomize_ground_friction: bool = True
    ground_friction_range: list[float] = field(default_factory=lambda: [0.0, 0.0])
    randomize_motor_offset: bool = True
    motor_offset_range: list[float] = field(default_factory=lambda: [-0.02, 0.02])
    tile_height_range: list[float] = field(default_factory=lambda: [-0.0, 0.0])
    tile_height_curriculum: bool = False
    tile_height_update_interval: int = 1000000
    tile_height_curriculum_step: float = 0.01


@dataclass
class TerrainCfg:
    """Flat ground material, reset offsets and half-widths in m and yaw half-width in rad."""

    static_friction: float = 1.0
    dynamic_friction: float = 1.0
    restitution: float = 0.0
    x_init_range: float = 0.2
    y_init_range: float = 0.2
    yaw_init_range: float = 3.14
    x_init_offset: float = 0.0
    y_init_offset: float = 0.0


@dataclass
class PhysxCfg:
    """IsaacGym solver settings with contact distances in m and speeds in m/s."""

    num_threads: int = 10
    solver_type: int = 1
    num_position_iterations: int = 4
    num_velocity_iterations: int = 0
    contact_offset: float = 0.01
    rest_offset: float = 0.0
    bounce_threshold_velocity: float = 0.5
    max_depenetration_velocity: float = 1.0
    max_gpu_contact_pairs: int = 8388608
    default_buffer_size_multiplier: int = 5
    contact_collection: int = 2


@dataclass
class SimCfg:
    """Physics period in s and configured acceleration in m/s² before WTW overrides gravity."""

    physx: PhysxCfg = field(default_factory=PhysxCfg)
    dt: float = 0.005
    gravity: list[float] = field(default_factory=lambda: [0.0, 0.0, -9.81])


@dataclass
class WtwCfg:
    terrain: TerrainCfg = field(default_factory=TerrainCfg)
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

    @property
    def resampling_steps(self) -> int:
        """Return policy steps between commands, truncated as in WTW's callback."""
        return int(self.commands.resampling_time / self.dt)

    @property
    def rand_interval(self) -> int:
        """Return policy steps between motor draws."""
        return math.ceil(self.domain_rand.rand_interval_s / self.dt)

    @property
    def gravity_rand_interval(self) -> int:
        """Return global policy steps between gravity draws."""
        return math.ceil(self.domain_rand.gravity_rand_interval_s / self.dt)

    @property
    def gravity_rand_duration(self) -> int:
        """Return active steps based on the already rounded gravity interval."""
        return math.ceil(self.gravity_rand_interval * self.domain_rand.gravity_impulse_duration)

    @property
    def push_interval(self) -> int:
        """Return policy steps between pushes when enabled."""
        return math.ceil(self.domain_rand.push_interval_s / self.dt)


def go1_cfg() -> WtwCfg:
    """Build the effective WTW Go1 training configuration.

    Returns:
        A fresh configuration with the config_go1 and train_go1 overrides.
    """
    return WtwCfg()


def go2_cfg() -> WtwCfg:
    """Build the public Go2 training configuration with Go1's initial pose."""
    # GO2-REF: go2_gym/envs/go2/go2_config.py:11-27 keeps Go1's pose.
    cfg = go1_cfg()
    # GO2-REF: go2_gym/envs/go2/go2_config.py:74
    cfg.env.num_envs = 4096
    # GO2-REF: go2_gym/envs/go2/go2_config.py:31-32 sets the PD gains.
    # GO2-REF: scripts/train.py:32 selects actuator_net, so training ignores these gains.
    cfg.control.stiffness = {"joint": 25.0}
    cfg.control.damping = {"joint": 0.6}
    return cfg


class _MiniCheetahCfg(WtwCfg):
    """Identify Mini Cheetah independently of user overrides to control_type."""


def mini_cheetah_cfg() -> WtwCfg:
    """Adapt Go1 training to Mini Cheetah geometry (m), joint signs (rad) and PD control."""
    cfg = _MiniCheetahCfg()
    cfg.init_state.pos[2] = 0.32
    angles = cfg.init_state.default_joint_angles
    for leg in ("FR", "FL", "RR", "RL"):
        angles[f"{leg}_thigh_joint"] = -0.8
        angles[f"{leg}_calf_joint"] = 1.62
    cfg.control.control_type = "P"
    cfg.rewards.base_height_target = 0.27
    c = cfg.commands
    c.body_height_cmd = [-0.22, 0.13]
    c.limit_body_height = c.body_height_cmd.copy()
    c.footswing_height_range = [0.03, 0.30]
    c.limit_footswing_height = c.footswing_height_range.copy()
    c.stance_width_range = [0.09, 0.39]
    c.limit_stance_width = c.stance_width_range.copy()
    return cfg


def robot_cfg(name: str) -> WtwCfg:
    """Build a fresh training configuration for a robot's CLI name."""
    factory = {"go1": go1_cfg, "mini_cheetah": mini_cheetah_cfg, "go2": go2_cfg}.get(name)
    if factory is None:
        raise ValueError(f"Unknown robot {name!r}")
    return factory()


def play_cfg(cfg: WtwCfg) -> WtwCfg:
    """Copy training settings and apply WTW's play.py overrides."""
    cfg = deepcopy(cfg)
    # Ignore num_recording_envs, terrain num_rows/num_cols/border_size/center_robots/
    # center_span/teleport_robots and the absent randomize_joint_friction flag.
    cfg.env.num_envs = 1
    dr = cfg.domain_rand
    dr.push_robots = False
    dr.randomize_friction = dr.randomize_gravity = dr.randomize_restitution = False
    dr.randomize_motor_offset = dr.randomize_motor_strength = False
    dr.randomize_friction_indep = dr.randomize_ground_friction = False
    dr.randomize_base_mass = dr.randomize_com_displacement = False
    dr.randomize_Kd_factor = dr.randomize_Kp_factor = False
    # WTW-QUIRK: randomize_lag_timesteps enables a fixed delay of six physics steps.
    dr.lag_timesteps = 6
    dr.randomize_lag_timesteps = True
    # DEVIATION: WTW's play script forces actuator_net because it only ships Go1's network.
    cfg.control.control_type = "P" if isinstance(cfg, _MiniCheetahCfg) else "actuator_net"
    return cfg


def apply_params(cfg: WtwCfg, params: dict) -> tuple[WtwCfg, list[str]]:
    """Apply WTW's Cfg mapping or a saved wtw_cfg.yaml to an independent copy.

    Returns:
        Updated configuration and sorted paths of unsupported fields.

    Raises:
        TypeError: An override has an incompatible type.
        ValueError: The resulting observation layout is incompatible with the policy.
    """
    result = deepcopy(cfg)
    ignored = []

    def update(current, value, path, annotation=None):
        if isinstance(value, (np.generic, np.ndarray)):
            value = value.tolist()
        if is_dataclass(current) or isinstance(current, dict):
            target = vars(current) if is_dataclass(current) else current
            hints = {f.name: f.type for f in fields(current)} if is_dataclass(current) else {}
            if not isinstance(value, dict):
                raise TypeError(f"{path} expects a mapping, got {type(value).__name__}")
            for key, item in value.items():
                child = f"{path}.{key}"
                if key in target:
                    target[key] = update(target[key], item, child, hints.get(key))
                else:
                    ignored.append(child)
            return current
        if type(current) is float and type(value) is int:
            return float(value)
        if type(current) is not type(value):
            raise TypeError(f"{path} expects {type(current).__name__}, got {type(value).__name__}")
        if isinstance(value, list):
            # Contact lists may be empty, so use the declared element type.
            (element_type,) = get_args(annotation)
            sample = element_type()
            return [update(sample, item, f"{path}[{i}]") for i, item in enumerate(value)]
        return value

    for name, section in params.items():
        if name in vars(result):
            update(getattr(result, name), section, name)
        elif isinstance(section, dict):
            ignored.extend(f"{name}.{key}" for key in section)
        else:
            ignored.append(name)
    validate_observation_layout(result)
    return result, sorted(ignored)


def validate_robot(cfg: WtwCfg, robot: str) -> None:
    """Reject actuator network control for robots without a trained network."""
    if cfg.control.control_type == "actuator_net" and get_spec(robot).actuator_net is None:
        raise ValueError(f"{robot} has no actuator network for control.control_type='actuator_net'")


def validate_observation_layout(cfg: WtwCfg, *, observation_space: int = 70, state_space: int = 2,
                                action_space: int = 12, compute_final_obs: bool = False) -> None:
    """Check feature widths against WTW and scene declarations before allocating buffers."""
    if compute_final_obs:
        raise ValueError("compute_final_obs=True would advance history and previous actions twice")
    env = cfg.env
    frames = env.num_observation_history
    if type(frames) is not int or frames < 1:
        raise ValueError("env.num_observation_history must be a positive integer")
    # Gravity, joint angles and velocities, current actions, then optional features.
    actor = 3 + 3 * 12
    if env.observe_command:
        if not 0 <= cfg.commands.num_commands <= 15:
            raise ValueError("commands.num_commands exceeds the 15 available command features")
        actor += cfg.commands.num_commands
    if env.observe_two_prev_actions:
        actor += 12
    if env.observe_clock_inputs:
        actor += 4
    widths = {
        "env.num_actions": (env.num_actions, 12),
        "action_space": (action_space, 12),
        "env.num_observations (actor)": (env.num_observations, actor),
        "observation_space": (observation_space, actor),
        "env.num_privileged_obs (friction and restitution)": (env.num_privileged_obs, 2),
        "state_space": (state_space, 2),
        "history": (env.num_observations * frames, actor * frames),
    }
    errors = [f"{name} declares {size}, features require {actual}"
              for name, (size, actual) in widths.items() if size != actual]
    if errors:
        raise ValueError("Invalid observation layout: " + ", ".join(errors))


def validate_physics(cfg: WtwCfg, scene_sim) -> None:
    """Reject WTW overrides ignored by the scene, robot spawner or PhysX backend."""
    physics = scene_sim.physics
    # The robot builder uses stock WTW iterations, offsets and depenetration.
    # IsaacGym-only thread, buffer and collection settings have no override here.
    expected = PhysxCfg(
        solver_type=physics.solver_type,
        bounce_threshold_velocity=physics.bounce_threshold_velocity,
        max_gpu_contact_pairs=physics.gpu_max_rigid_contact_count,
    )
    errors = [f"sim.physx.{key}" for key, value in vars(expected).items()
              if getattr(cfg.sim.physx, key) != value]
    if cfg.sim.dt != scene_sim.dt:
        errors.append("sim.dt")
    # WTW-QUIRK: the nominal -9.81 m/s² setting is superseded by -9.8 m/s².
    if cfg.sim.gravity != SimCfg().gravity:
        errors.append("sim.gravity")
    for key in ("static_friction", "dynamic_friction", "restitution"):
        if getattr(cfg.terrain, key) != getattr(scene_sim.physics_material, key):
            errors.append(f"terrain.{key}")
    if errors:
        raise ValueError("Unsupported WTW physics overrides: " + ", ".join(errors))
