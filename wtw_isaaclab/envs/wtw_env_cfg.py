"""IsaacLab scene and timing for the WTW training loop."""

import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.spawners.materials import PhysxRigidBodyMaterialCfg

from wtw_isaaclab.assets.robots import build_robot_usd, robot_articulation_cfg
from wtw_isaaclab.assets.specs import get_spec
from wtw_isaaclab.config.wtw_cfg import WtwCfg, go1_cfg


@configclass
class WtwSceneCfg(InteractiveSceneCfg):
    """Populate the articulation before constructing the scene."""

    robot: ArticulationCfg | None = None
    contact_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*", history_length=1, update_period=0.0
    )


@configclass
class WtwEnvCfg(DirectRLEnvCfg):
    """Direct WTW environment with a local infinite collision plane."""

    robot_name: str = "go1"
    wtw: WtwCfg = go1_cfg()
    observation_space = 70
    action_space = 12
    state_space = 2
    episode_length_s = wtw.env.episode_length_s
    decimation = wtw.control.decimation
    ground_path = "/World/Ground"
    sim = sim.SimulationCfg(
        dt=wtw.sim.dt, render_interval=decimation,
        # WTW-QUIRK: _randomize_gravity sets -9.8 m/s² even with randomization off.
        gravity=(0.0, 0.0, -9.8),
        physics=PhysxCfg(
            solver_type=wtw.sim.physx.solver_type,
            bounce_threshold_velocity=wtw.sim.physx.bounce_threshold_velocity,
            gpu_max_rigid_contact_count=wtw.sim.physx.max_gpu_contact_pairs,
        ),
        physics_material=PhysxRigidBodyMaterialCfg(
            static_friction=wtw.terrain.static_friction, dynamic_friction=wtw.terrain.dynamic_friction,
            restitution=wtw.terrain.restitution, friction_combine_mode="average", restitution_combine_mode="average",
        ),
    )
    # DEVIATION: Flat-ground dynamics and features ignore absolute xy. Separate grid
    # origins avoid WTW's overlapping central tiles and their broadphase cost.
    scene: WtwSceneCfg = WtwSceneCfg(num_envs=wtw.env.num_envs, env_spacing=3.0, filter_collisions=True)

    def prepare_robot(self) -> None:
        """Resolve the cached USD after Kit startup and before scene creation."""
        spec = get_spec(self.robot_name)
        init = self.wtw.init_state
        self.scene.robot = robot_articulation_cfg(
            spec, usd_path=build_robot_usd(spec), init_pos=tuple(init.pos),
            default_joint_angles=init.default_joint_angles, prim_path="{ENV_REGEX_NS}/Robot",
        )
        self.scene.robot.spawn.physics_material = self.sim.physics_material
