"""Go2 WTW training scene."""

from isaaclab.utils import configclass

from wtw_isaaclab.config.wtw_cfg import WtwCfg, go2_cfg, play_cfg

from .wtw_env_cfg import WtwEnvCfg, WtwSceneCfg


@configclass
class Go2EnvCfg(WtwEnvCfg):
    """Use the Go2 asset and its WTW training settings."""

    robot_name: str = "go2"
    wtw: WtwCfg = go2_cfg()
    scene: WtwSceneCfg = WtwSceneCfg(num_envs=wtw.env.num_envs, env_spacing=3.0, filter_collisions=True)


@configclass
class Go2PlayEnvCfg(Go2EnvCfg):
    """Run one Go2 with nominal physics."""

    wtw: WtwCfg = play_cfg(go2_cfg())
    scene: WtwSceneCfg = WtwSceneCfg(num_envs=wtw.env.num_envs, env_spacing=3.0, filter_collisions=True)
