"""Apply WTW settings to a registered scene without importing the simulator."""

from .wtw_cfg import WtwCfg


def apply_scene_settings(env_cfg, wtw: WtwCfg, *, device: str, seed: int, num_envs: int | None = None) -> None:
    """Set scene size, physics timing (s), episode length (s), device and seed.

    A size override applies only to the scene, leaving the WTW settings intact.
    """
    env_cfg.wtw = wtw
    env_cfg.scene.num_envs = wtw.env.num_envs if num_envs is None else num_envs
    env_cfg.sim.device = device
    env_cfg.sim.dt = wtw.sim.dt
    env_cfg.decimation = env_cfg.sim.render_interval = wtw.control.decimation
    env_cfg.episode_length_s = wtw.env.episode_length_s
    env_cfg.seed = seed
