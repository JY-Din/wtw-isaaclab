"""WTW contact schedule in FL, FR, RL, RR order."""

import math
from typing import NamedTuple

import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg


class ContactTargets(NamedTuple):
    """Gait state and targets for N environments in FL, FR, RL, RR order.

    Attributes:
        gait_indices: Global phase in cycles, shape (N,).
        foot_indices: Foot phases before duration adjustment, in cycles, shape (N, 4).
        clock_inputs: Sine of each adjusted foot phase, shape (N, 4).
        doubletime_clock_inputs: Double-frequency sine signals, shape (N, 4).
        halftime_clock_inputs: Half-frequency sine signals, shape (N, 4).
        desired_contact_states: Smoothed stance probabilities, shape (N, 4).
        desired_footswing_height: Commanded swing height in m, shape (N,).
    """

    gait_indices: Tensor
    foot_indices: Tensor
    clock_inputs: Tensor
    doubletime_clock_inputs: Tensor
    halftime_clock_inputs: Tensor
    desired_contact_states: Tensor
    desired_footswing_height: Tensor


def step_contact_targets(gait_indices: Tensor, commands: Tensor, cfg: WtwCfg, dt: float) -> ContactTargets:
    """Advance the gait clock without mutating the inputs.

    Args:
        gait_indices: Current phase in cycles, shape (N,).
        commands: Go1 commands of shape (N, 15). Columns 4 through 9 give
            frequency (Hz), three phase offsets (cycles), stance fraction
            and swing height (m).
        cfg: Foot phase ordering and contact smoothing settings.
        dt: Policy step duration in s.

    Returns:
        Updated phases, clock signals, contact probabilities and swing heights.
    """
    freq, phase, offset, bound, duration = commands[:, 4:9].unbind(1)
    gait = (gait_indices + dt * freq) % 1
    fl, rr = (bound, offset) if cfg.commands.pacing_offset else (offset, bound)
    raw = torch.stack((gait + phase + offset + bound, gait + fl, gait + rr, gait + phase), 1)
    # WTW-QUIRK: Rewards see pre-warp phases. Exact duration ties keep the raw phase.
    feet = raw % 1
    d = duration[:, None]
    stance = feet * (0.5 / d)
    swing = 0.5 + (feet - d) * (0.5 / (1 - d))
    warped = torch.where(feet < d, stance, torch.where(feet > d, swing, raw))

    # WTW-QUIRK: The "von mises" smoothing in WTW actually uses a normal CDF.
    cdf = torch.distributions.Normal(0, cfg.rewards.kappa_gait_probs).cdf
    r = warped % 1
    contact = cdf(r) * (1 - cdf(r - 0.5)) + cdf(r - 1) * (1 - cdf(r - 0.5 - 1))
    return ContactTargets(gait, feet, torch.sin(2 * math.pi * warped),
                          torch.sin(4 * math.pi * warped), torch.sin(math.pi * warped),
                          contact, commands[:, 9].clone())
