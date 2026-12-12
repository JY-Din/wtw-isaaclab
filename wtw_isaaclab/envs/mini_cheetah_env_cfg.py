"""MiniCheetah WTW training scene."""

from isaaclab.utils import configclass

from wtw_isaaclab.config.wtw_cfg import WtwCfg, mini_cheetah_cfg, play_cfg

from .wtw_env_cfg import WtwEnvCfg, WtwSceneCfg


@configclass
class MiniCheetahEnvCfg(WtwEnvCfg):
    """Use the MiniCheetah asset and its WTW training settings."""

    robot_name: str = "mini_cheetah"
    wtw: WtwCfg = mini_cheetah_cfg()


@configclass
class MiniCheetahPlayEnvCfg(MiniCheetahEnvCfg):
    """Run one MiniCheetah with nominal physics."""

    wtw: WtwCfg = play_cfg(mini_cheetah_cfg())
    scene: WtwSceneCfg = WtwSceneCfg(num_envs=wtw.env.num_envs, env_spacing=3.0, filter_collisions=True)
