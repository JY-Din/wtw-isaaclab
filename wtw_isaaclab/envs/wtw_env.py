"""Walk-These-Ways policy step on IsaacLab PhysX."""

from dataclasses import fields

import isaaclab.sim as sim
import torch
import warp as wp
from isaaclab.envs import DirectRLEnv
from isaaclab_physx.physics import PhysxManager
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from torch import Tensor

from wtw_isaaclab.assets.specs import get_spec, match_bodies, urdf_joint_limits
from wtw_isaaclab.config.wtw_cfg import validate_observation_layout, validate_physics

from .actuators import ActuatorNetGo1, LagBuffer, compute_torques
from .commands import CommandManager, resampling_env_ids
from .domain_rand import gravity_direction, gravity_events, material_table, scaled_inertia, total_gravity
from .gait import ContactTargets, step_contact_targets
from .history import ObservationHistory
from .math_utils import quat_from_angle_axis, quat_rotate_inverse
from .observations import compute_observations
from .rewards import RewardManager, soft_position_limits
from .state import WtwState, time_outs
from .wtw_env_cfg import WtwEnvCfg


class WtwLocomotionEnv(DirectRLEnv):
    """Train either quadruped using WTW's canonical joint and foot order.

    With health metrics enabled, extras["train/health_step"] gives each
    scaled rew_<term> averaged over training environments on this step.
    extras["train/health_reset"] exists only on steps with resets.
    It holds their count, length_sum in policy steps and the sum of each
    rew_<term> over the completed episodes. The legacy train/episode
    summary persists until the next reset.
    """

    cfg: WtwEnvCfg
    # DEVIATION: the runner can disable the additional reward reductions.
    health_metrics: bool = True

    def _setup_scene(self) -> None:
        # Use the scene's default physics material on an offline, infinite plane.
        plane = UsdGeom.Plane.Define(sim.get_current_stage(), self.cfg.ground_path)
        plane.CreateAxisAttr("Z")
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
        # Author on the source environment before PhysX replicates the articulation.
        robot = self.scene.stage.GetPrimAtPath(self.scene.env_prim_paths[0] + "/Robot")
        links = {prim.GetName(): prim for prim in Usd.PrimRange(robot) if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
        # WTW-QUIRK: _process_rigid_body_props overwrites the base COM with
        # the zero displacement even when COM randomization is disabled.
        base = links[get_spec(self.cfg.robot_name).base_name]
        UsdPhysics.MassAPI.Apply(base).CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0))

    def __init__(self, cfg: WtwEnvCfg, render_mode: str | None = None, **kwargs):
        validate_observation_layout(
            cfg.wtw, observation_space=cfg.observation_space, state_space=cfg.state_space,
            action_space=cfg.action_space, compute_final_obs=cfg.compute_final_obs,
        )
        validate_physics(cfg.wtw, cfg.sim)
        dr = cfg.wtw.domain_rand
        if dr.randomize_rigids_after_start:
            raise NotImplementedError("randomize_rigids_after_start would exceed PhysX's 64,000-material limit")
        if dr.randomize_com_displacement:
            raise NotImplementedError("randomize_com_displacement conflicts with the fixed zero base COM")
        if dr.randomize_friction_indep:
            raise NotImplementedError("randomize_friction_indep requires separate per-foot materials")
        if dr.push_robots:
            raise NotImplementedError("push_robots requires a velocity impulse schedule")
        # WTW-QUIRK: WTW sets randomize_ground_friction but no code reads it.
        cfg.prepare_robot()
        super().__init__(cfg, render_mode, **kwargs)
        assert self._physics_handles_decimation is False, "WTW requires one actuator call per physics step"
        self.robot = self.scene["robot"]
        self.contact_sensor = self.scene["contact_sensor"]
        self.spec = get_spec(cfg.robot_name)
        self.wtw = cfg.wtw
        self.dt = self.wtw.dt
        self.num_train_envs = self.num_envs
        self.num_eval_envs = 0
        self.env_origins = self.scene.env_origins
        self._resolve_indices()
        self._init_buffers()

    @property
    def max_episode_length(self) -> int:
        """Use WTW's float32 physics period for the policy step limit."""
        return self.cfg.wtw.max_episode_length

    def _resolve_indices(self) -> None:
        # Resolve IsaacGym's sorted depth-first order explicitly across PhysX backends.
        joints, self.joint_names = self.robot.find_joints(self.spec.joint_names, preserve_order=True)
        feet, self.foot_names = self.robot.find_bodies(self.spec.foot_names, preserve_order=True)
        self.joint_ids = torch.tensor(joints, device=self.device, dtype=torch.int32)
        self.feet_indices = torch.tensor(feet, device=self.device)
        bodies = self.robot.body_names
        sensor_ids, _ = self.contact_sensor.find_sensors(bodies, preserve_order=True)
        self.sensor_ids = torch.tensor(sensor_ids, device=self.device)

        def contact_ids(patterns):
            return torch.tensor([bodies.index(name) for name in match_bodies(bodies, patterns)],
                                device=self.device, dtype=torch.long)

        self.penalised_contact_indices = contact_ids(self.wtw.asset.penalize_contacts_on)
        self.termination_contact_indices = contact_ids(self.wtw.asset.terminate_after_contacts_on)

    def _init_buffers(self) -> None:
        n, device, cfg = self.num_envs, self.device, self.wtw
        self.command_manager = CommandManager(cfg, n, device)
        self.commands = self.command_manager.commands
        self.curricula = self.command_manager.curricula
        self.category_names = self.command_manager.category_names
        self.env_command_bins = self.command_manager.env_command_bins
        self.env_command_categories = self.command_manager.env_command_categories
        self.reward_manager = RewardManager(cfg, n, device)
        self.command_sums = self.reward_manager.command_sums
        self.episode_sums = self.reward_manager.episode_sums
        self.history = ObservationHistory(n, cfg.env.num_observations, cfg.env.num_observation_history, device)
        self.lag_buffer = LagBuffer(n, 12, cfg.domain_rand.lag_timesteps, device)
        self.actuator_net = None
        if cfg.control.control_type == "actuator_net":
            self.actuator_net = ActuatorNetGo1(self.spec.actuator_net, n, device)

        limits = urdf_joint_limits(self.spec)
        self.torque_limits = self.actions.new_tensor(limits["effort"])
        low, high = (self.actions.new_tensor(limits[k]) for k in ("lower", "upper"))
        self.dof_pos_limits = soft_position_limits(low, high, cfg.rewards.soft_dof_pos_limit)
        self.default_dof_pos = self.actions.new_tensor([[cfg.init_state.default_joint_angles[k]
                                                        for k in self.joint_names]])
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.torques = torch.zeros_like(self.actions)
        self.joint_pos_target = torch.zeros_like(self.actions)
        self.last_joint_pos_target = torch.zeros_like(self.actions)
        self.last_last_joint_pos_target = torch.zeros_like(self.actions)
        self.last_root_vel = torch.zeros(n, 6, device=device)
        self.last_contacts = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self.feet_air_time = torch.zeros(n, 4, device=device)
        self._set_contact_targets(ContactTargets.initial(torch.zeros(n, device=device)))
        self.motor_strengths = torch.ones_like(self.actions)
        self.motor_offsets = torch.zeros_like(self.actions)
        self.Kp_factors = torch.ones_like(self.actions)
        self.Kd_factors = torch.ones_like(self.actions)
        self.payloads = torch.zeros(n, device=device)
        self.friction_coeffs = torch.ones(n, 4, device=device)
        self.restitutions = torch.zeros(n, 4, device=device)
        self.gravities = torch.zeros(n, 3, device=device)
        self.gravity_vec = torch.empty_like(self.gravities)
        self._gravity_trace: Tensor | None = None
        self._randomize_rigid_body_props()
        self._set_gravity()
        # WTW-QUIRK: _init_buffers resets gravity_vec after _create_envs randomized gravity,
        # so physics is perturbed while observations report nominal gravity until the first gravity event.
        self.gravity_vec[:] = self.actions.new_tensor([0, 0, -1])
        self._read_state()
        self.prev_foot_velocities = self.foot_velocities.clone()

    def _state(self) -> WtwState:
        """Share current tensor references with the simulator-independent functions."""
        return WtwState(**{f.name: getattr(self, f.name) for f in fields(WtwState)})

    def _set_contact_targets(self, targets: ContactTargets) -> None:
        self._contact_targets = targets
        for name, value in targets._asdict().items():
            setattr(self, name, value)

    def _read_joints(self) -> None:
        self.dof_pos = self.robot.data.joint_pos.torch[:, self.joint_ids]
        self.dof_vel = self.robot.data.joint_vel.torch[:, self.joint_ids]

    def _read_state(self) -> None:
        self._read_joints()
        data = self.robot.data
        self.root_states = torch.cat((data.root_link_pos_w.torch, data.root_link_quat_w.torch,
                                      data.root_com_lin_vel_w.torch, data.root_com_ang_vel_w.torch), 1)
        self.base_pos = self.root_states[:, :3]
        self.base_quat = self.root_states[:, 3:7]
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.foot_positions = data.body_link_pos_w.torch[:, self.feet_indices]
        self.foot_velocities = data.body_com_lin_vel_w.torch[:, self.feet_indices]
        self.contact_forces = self.contact_sensor.data.net_forces_w.torch[:, self.sensor_ids]

    def _pre_physics_step(self, actions: Tensor) -> None:
        limit = self.wtw.normalization.clip_actions
        self.actions = actions.clip(-limit, limit)
        self.prev_base_pos = self.base_pos.clone()
        self.prev_base_quat = self.base_quat.clone()
        self.prev_base_lin_vel = self.base_lin_vel.clone()
        self.prev_foot_velocities = self.foot_velocities.clone()

    @torch.no_grad()
    def _apply_action(self) -> None:
        # The first substep already has the previous step's final or reset joints.
        if self._sim_step_counter % self.cfg.decimation != 1:
            self._read_joints()
        state = self._state()
        # WTW-QUIRK: scale and shift the fixed lag queue on every physics substep.
        self.torques = compute_torques(state, self.wtw, self.lag_buffer, self.actuator_net)
        self.joint_pos_target = state.joint_pos_target
        self.robot.actuators.target_command.set_effort_index(value=self.torques, joint_ids=self.joint_ids)

    def _get_dones(self) -> tuple[Tensor, Tensor]:
        self._read_state()
        # DEVIATION: _teleport_robots not ported; robots on an infinite plane never reach a terrain edge.
        ids = resampling_env_ids(self.episode_length_buf, self.wtw)
        self.command_manager.resample(ids, self.command_sums)
        self._set_contact_targets(step_contact_targets(
            self.gait_indices, self.commands, self.wtw, self.dt, previous=self._contact_targets
        ))
        self._randomize_dof_props((self.episode_length_buf % self.wtw.rand_interval == 0).nonzero().flatten())
        self._update_gravity()
        # WTW-QUIRK: current-step forces only. Roll/pitch is never checked.
        forces = self.contact_forces[:, self.termination_contact_indices]
        terminated = (forces.norm(dim=-1) > 1).any(1)
        if self.wtw.rewards.use_terminal_body_height:
            terminated |= self.base_pos[:, 2] < self.wtw.rewards.terminal_body_height
        return terminated, time_outs(self.episode_length_buf, self.wtw)

    def _get_rewards(self) -> Tensor:
        state = self._state()
        # DEVIATION: extras persists, so expire only the fresh reset statistics
        # before IsaacLab decides whether to call _reset_idx on this step.
        self.extras.pop("train/health_reset", None)
        step_means = {} if self.health_metrics else None
        if step_means is None:
            self.extras.pop("train/health_step", None)
        else:
            self.extras["train/health_step"] = step_means
        reward = self.reward_manager.compute_reward(
            state, self.reset_terminated & ~self.reset_time_outs,
            step_means=step_means, num_train_envs=self.num_train_envs,
        )
        # WTW-QUIRK: feet_slip replaces this filter even on the terminal step.
        self.last_contacts = state.last_contacts
        return reward

    def _randomize_dof_props(self, env_ids: Tensor) -> None:
        """Sample one strength per robot and one offset (rad) per joint."""
        if not len(env_ids):
            return
        dr = self.wtw.domain_rand
        for name, target, width in (("motor_strength", self.motor_strengths, 1),
                                    ("motor_offset", self.motor_offsets, 12),
                                    ("Kp_factor", self.Kp_factors, 1), ("Kd_factor", self.Kd_factors, 1)):
            if getattr(dr, f"randomize_{name}"):
                target[env_ids] = target.new_empty((len(env_ids), width)).uniform_(*getattr(dr, f"{name}_range"))

    def _randomize_rigid_body_props(self) -> None:
        """Draw startup payloads (kg) and one pair of material coefficients per robot."""
        dr = self.wtw.domain_rand
        n = self.num_envs
        if dr.randomize_base_mass:
            low, high = dr.added_mass_range
            self.payloads[:] = torch.rand(n, device=self.device) * (high - low) + low
        if dr.randomize_friction:
            low, high = dr.friction_range
            self.friction_coeffs[:] = torch.rand(n, 1, device=self.device) * (high - low) + low
        if dr.randomize_restitution:
            low, high = dr.restitution_range
            self.restitutions[:] = torch.rand(n, 1, device=self.device) * (high - low) + low

        if dr.randomize_friction or dr.randomize_restitution:
            view = self.robot.root_view
            materials = material_table(self.friction_coeffs[:, 0].cpu(), self.restitutions[:, 0].cpu(), view.max_shapes)
            ids = torch.arange(n, device="cpu", dtype=torch.int32)
            view.set_material_properties(wp.from_torch(materials), wp.from_torch(ids))
        if dr.randomize_base_mass:
            base, _ = self.robot.find_bodies([self.spec.base_name], preserve_order=True)
            mass = self.robot.data.body_mass.torch[:, base]
            inertia = self.robot.data.body_inertia.torch[:, base]
            new_mass = mass + self.payloads[:, None]
            # DEVIATION: IsaacGym's recomputeInertia semantics are closed source; we scale
            # the URDF inertia by the mass ratio (IsaacLab's recompute_inertia).
            new_inertia = scaled_inertia(inertia, mass, new_mass)
            self.robot.set_masses_index(masses=new_mass, body_ids=base)
            self.robot.set_inertias_index(inertias=new_inertia, body_ids=base)

    def _set_gravity(self, offset: Tensor | None = None) -> None:
        """Apply a supplied or sampled scene-wide gravity offset (m/s²)."""
        dr = self.wtw.domain_rand
        if offset is not None:
            self.gravities[:] = offset
        elif dr.randomize_gravity:
            low, high = dr.gravity_range
            self.gravities[:] = torch.rand(3, device=self.device) * (high - low) + low
        total = total_gravity(self.gravities[0])
        self.gravity_vec[:] = gravity_direction(total)
        PhysxManager.set_gravity(tuple(total.tolist()))

    def set_gravity_trace(self, trace: Tensor | None) -> None:
        """Override global gravity for evaluation or resume WTW's schedule.

        Args:
            trace: Offsets in m/s² of shape (steps, 3), starting with the next
                policy step. Hold the last row until cleared with None.
        """
        # DEVIATION: evaluation alone replays seeded offsets relative to rollout start.
        if trace is None:
            if self._gravity_trace is not None:
                self._gravity_trace = None
                self._set_gravity(self._saved_gravity)
                # Preserve the startup quirk when the observed direction was nominal.
                self.gravity_vec[:] = self._saved_gravity_vec
            return
        if trace.ndim != 2 or trace.shape[1] != 3 or not len(trace):
            raise ValueError("gravity trace must have shape (steps, 3) with at least one step")
        if self._gravity_trace is None:
            self._saved_gravity = self.gravities[0].clone()
            self._saved_gravity_vec = self.gravity_vec[0].clone()
        self._gravity_trace = trace.detach().cpu()
        self._gravity_trace_step = 0
        self._set_gravity(self._gravity_trace[0])

    def _update_gravity(self) -> None:
        """Prepare gravity for the next policy step after reading the completed step."""
        trace = self._gravity_trace
        if trace is not None:
            i = self._gravity_trace_step + 1
            if i < len(trace):
                self._gravity_trace_step = i
                # Avoid a PhysX write and GPU synchronization for repeated rows.
                if not torch.equal(trace[i], trace[i - 1]):
                    self._set_gravity(trace[i])
            return
        # WTW-QUIRK: the counter is global and the offset is shared by every environment.
        cfg = self.wtw
        for event in gravity_events(self.common_step_counter, cfg.gravity_rand_interval, cfg.gravity_rand_duration):
            if event == "sample":
                self._set_gravity()
            else:
                self._set_gravity(self.gravities.new_zeros(3))

    def _reset_idx(self, env_ids: Tensor) -> None:
        if not len(env_ids):
            return
        self.command_manager.resample(env_ids, self.command_sums)
        self._randomize_dof_props(env_ids)

        # WTW-QUIRK: reset the cached joints in place. Projected gravity and
        # body-frame velocities still describe the final step of the old episode.
        count = len(env_ids)
        q = self.default_dof_pos * self.actions.new_empty((count, 12)).uniform_(0.5, 1.5)
        self.dof_pos[env_ids] = q
        self.dof_vel[env_ids] = 0
        self.robot.write_joint_position_to_sim_index(position=q, joint_ids=self.joint_ids, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(
            velocity=self.dof_vel[env_ids], joint_ids=self.joint_ids, env_ids=env_ids
        )
        terrain = self.wtw.terrain
        pos = self.env_origins[env_ids] + self.actions.new_tensor(self.wtw.init_state.pos)
        pos[:, 0] += pos.new_empty(count).uniform_(-terrain.x_init_range, terrain.x_init_range) + terrain.x_init_offset
        pos[:, 1] += pos.new_empty(count).uniform_(-terrain.y_init_range, terrain.y_init_range) + terrain.y_init_offset
        yaw = pos.new_empty(count).uniform_(-terrain.yaw_init_range, terrain.yaw_init_range)
        quat = quat_from_angle_axis(yaw, pos.new_tensor([0, 0, 1]))
        pose = torch.cat((pos, quat), 1)
        velocity = pos.new_empty((count, 6)).uniform_(-0.5, 0.5)
        self.root_states[env_ids] = torch.cat((pose, velocity), 1)
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)

        self.last_actions[env_ids] = 0
        self.last_last_actions[env_ids] = 0
        self.last_dof_vel[env_ids] = 0
        self.feet_air_time[env_ids] = 0
        self.gait_indices[env_ids] = 0
        # WTW-QUIRK: clear lag and retain actuator-net history. Observation
        # history also spans episodes unless the reset switch is enabled.
        self.lag_buffer.reset(env_ids)
        if self.wtw.env.reset_history_on_episode_reset:
            self.history.reset_idx(env_ids)
        self._log_reset(env_ids)
        super()._reset_idx(env_ids.int())

    def _log_reset(self, env_ids: Tensor) -> None:
        # DEVIATION: publish reset summaries, curriculum and optional timeouts.
        # Use live state tensors and critic observations for diagnostics to avoid
        # WTW's per-step CPU copies of joints, targets, feet, contacts and torques.
        episode = {}
        self.extras["train/episode"] = episode
        # DEVIATION: capture fresh training totals before the episode buffers clear.
        reset = None
        if self.health_metrics:
            lengths = self.episode_length_buf[env_ids]
            # Mask evaluation rows without compacting a second set of indices on CUDA.
            evaluation = env_ids >= self.num_train_envs if self.num_train_envs < self.num_envs else None
            if evaluation is None:
                reset = {"count": len(env_ids), "length_sum": lengths.sum()}
            else:
                reset = {"count": (~evaluation).sum(), "length_sum": lengths.masked_fill(evaluation, 0).sum()}
        for name, total in self.episode_sums.items():
            values = total[env_ids]
            episode[f"rew_{name}"] = values.mean()
            # DEVIATION: reuse the legacy gather for fresh training totals.
            if reset is not None:
                reset[f"rew_{name}"] = (values if evaluation is None else values.masked_fill(evaluation, 0)).sum()
            total[env_ids] = 0
        if reset is not None:
            # DEVIATION: a visualizer reset can follow a natural reset on the same step.
            for key, previous in self.extras.get("train/health_reset", {}).items():
                reset[key] = reset[key] + previous
            self.extras["train/health_reset"] = reset
        if self.wtw.commands.command_curriculum:
            self.extras["env_bins"] = torch.tensor(self.env_command_bins, dtype=torch.float32)
            for idx, name in enumerate(("x_vel", "y_vel", "yaw_vel", None, "freq", "phase", "offset",
                                        "bound", "duration", "swing_height")):
                if name:
                    episode[f"min_command_{name}"], episode[f"max_command_{name}"] = self.commands[:, idx].aminmax()
            episode["min_action"], episode["max_action"] = self.actions.aminmax()
            distribution = {}
            for category, curriculum in zip(self.category_names, self.curricula):
                episode[f"command_area_{category}"] = curriculum.weights.mean()
                distribution[f"weights_{category}"] = curriculum.weights
                distribution[f"grid_{category}"] = curriculum.grid
            self.extras["curriculum/distribution"] = distribution
        if self.wtw.env.send_timeouts:
            self.extras["time_outs"] = self.reset_time_outs

    @property
    def obs_history(self) -> Tensor:
        """Return flattened chronological policy observations."""
        return self.history.obs_history

    def _get_observations(self) -> dict[str, Tensor]:
        generator = (torch.cuda.default_generators[self.actions.get_device()] if self.actions.is_cuda
                     else torch.default_generator)
        obs, privileged = compute_observations(self._state(), self.wtw, generator=generator)
        history = self.history.update(obs)
        # WTW-QUIRK: reset observations have zero previous actions, then actions
        # from the terminal step become the next step's previous actions.
        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.last_last_joint_pos_target.copy_(self.last_joint_pos_target)
        self.last_joint_pos_target.copy_(self.joint_pos_target)
        self.last_dof_vel.copy_(self.dof_vel)
        self.last_root_vel.copy_(self.root_states[:, 7:])
        return {"policy": obs, "critic": privileged, "history": history}

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Run the WTW full reset and return Gymnasium observations and extras."""
        if seed is not None:
            self.seed(seed)
        self._reset_idx(torch.arange(self.num_envs, device=self.device, dtype=torch.int32))
        # WTW-QUIRK: VelocityTrackingEasyEnv advances one zero-action step,
        # then HistoryWrapper clears the whole history only on this full reset.
        self.step(torch.zeros_like(self.actions))
        self.history.reset()
        return self.obs_buf, self.extras

    def get_observations(self) -> dict[str, Tensor]:
        """Append the current observation as in WTW's explicit HistoryWrapper read."""
        obs = self.obs_buf["policy"]
        self.obs_buf["history"] = self.history.update(obs)
        return {"obs": obs, "privileged_obs": self.obs_buf["critic"], "obs_history": self.obs_history}
