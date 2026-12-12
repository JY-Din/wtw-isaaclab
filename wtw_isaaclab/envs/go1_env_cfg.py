"""Go1 WTW training scene."""

from isaaclab.utils import configclass

from wtw_isaaclab.config.wtw_cfg import WtwCfg, go1_cfg, play_cfg

from .wtw_env_cfg import WtwEnvCfg, WtwSceneCfg


@configclass
class Go1EnvCfg(WtwEnvCfg):
    """Use the Go1 asset and its WTW training settings."""

    robot_name: str = "go1"
    wtw: WtwCfg = go1_cfg()


@configclass
class Go1PlayEnvCfg(Go1EnvCfg):
    """Run one Go1 with nominal physics."""

    wtw: WtwCfg = play_cfg(go1_cfg())
    scene: WtwSceneCfg = WtwSceneCfg(num_envs=wtw.env.num_envs, env_spacing=3.0, filter_collisions=True)
