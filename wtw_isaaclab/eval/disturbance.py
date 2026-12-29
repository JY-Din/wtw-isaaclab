"""Paired, rollout-relative gravity offsets for evaluation."""

import torch
from torch import Tensor

from wtw_isaaclab.config.wtw_cfg import WtwCfg


def gravity_trace(cfg: WtwCfg, steps: int, seed: int) -> Tensor:
    """Return a CPU (steps, 3) trace of global gravity offsets in m/s²."""
    trace = torch.zeros((steps, 3), device="cpu")
    if cfg.domain_rand.randomize_gravity:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        interval, duration = cfg.gravity_rand_interval, cfg.gravity_rand_duration
        for start in range(0, steps, interval):
            offset = torch.empty(3, device="cpu").uniform_(*cfg.domain_rand.gravity_range, generator=generator)
            trace[start:start + duration] = offset
    return trace


def unique_draws(trace: Tensor) -> list[list[float]]:
    """List distinct nonzero offsets (m/s²) in order of first use."""
    offsets = dict.fromkeys(tuple(row) for row in trace.tolist() if any(row))
    return [list(offset) for offset in offsets]
