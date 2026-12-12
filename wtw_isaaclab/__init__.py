"""Register WTW tasks without starting the simulator."""

import gymnasium as gym

__version__ = "0.1.0"

for _name, _module in (("Go1", "go1"), ("MiniCheetah", "mini_cheetah")):
    for _suffix, _variant in (("", ""), ("-Play", "Play")):
        gym.register(
            id=f"WTW-{_name}{_suffix}-v0",
            entry_point="wtw_isaaclab.envs.wtw_env:WtwLocomotionEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"wtw_isaaclab.envs.{_module}_env_cfg:{_name}{_variant}EnvCfg"},
        )
