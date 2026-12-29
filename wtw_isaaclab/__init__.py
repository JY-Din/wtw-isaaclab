"""Register WTW tasks without starting the simulator."""

import gymnasium as gym

__version__ = "0.1.0"

ROBOT_NAMES = {"go1": "Go1", "mini_cheetah": "MiniCheetah", "go2": "Go2"}


def task_id(robot: str, *, play: bool = False) -> str:
    """Return the Gymnasium training or play task ID for a robot's CLI name."""
    return f"WTW-{ROBOT_NAMES[robot]}{'-Play' if play else ''}-v0"


for _module, _name in ROBOT_NAMES.items():
    for _variant in ("", "Play"):
        gym.register(
            id=task_id(_module, play=bool(_variant)),
            entry_point="wtw_isaaclab.envs.wtw_env:WtwLocomotionEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"wtw_isaaclab.envs.{_module}_env_cfg:{_name}{_variant}EnvCfg"},
        )
