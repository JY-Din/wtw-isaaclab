"""Fixed commands in WTW play.py gait order."""

import torch

from wtw_isaaclab.config.wtw_cfg import WtwCfg, go1_cfg
from wtw_isaaclab.envs.commands import _DIMENSIONS

INDEX = {name: i for i, (name, _, _) in enumerate(_DIMENSIONS)}
# WTW-QUIRK: play.py uses physical gait names, with pace/bound reversed from curriculum labels.
GAITS = {
    "pronking": (0, 0, 0),
    "trotting": (0.5, 0, 0),
    "bounding": (0, 0.5, 0),
    "pacing": (0, 0, 0.5),
}
ALIASES = dict(pronk="pronking", trot="trotting", bound="bounding", pace="pacing")


def standard_command(gait: str, vx: float, vy: float = 0, wz: float = 0, frequency: float = 3.0,
                     body_height: float = 0, duration: float = 0.5, footswing: float = 0.08,
                     pitch: float = 0, roll: float = 0, stance_width: float = 0.25,
                     stance_length: float = 0.40, cfg: WtwCfg | None = None) -> torch.Tensor:
    """Build a command in m/s, rad/s, Hz, m and rad, with duration in cycles."""
    phase, offset, bound = GAITS[ALIASES.get(gait, gait)]
    # DEVIATION: fix stance length and use the aux midpoint. WTW leaves both sampled.
    lo, hi = (cfg or go1_cfg()).commands.aux_reward_coef_range
    values = dict(x_vel=vx, y_vel=vy, yaw_vel=wz, body_height=body_height, gait_frequency=frequency,
                  gait_phase=phase, gait_offset=offset, gait_bounds=bound, gait_duration=duration,
                  footswing_height=footswing, body_pitch=pitch, body_roll=roll, stance_width=stance_width,
                  stance_length=stance_length, aux_reward_coef=(lo + hi) / 2)
    return torch.tensor([values[key] for key in INDEX], dtype=torch.float32)
