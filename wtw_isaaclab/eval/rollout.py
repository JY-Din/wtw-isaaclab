"""Fixed-command rollouts with WTW's reset and observation history order."""

import torch

from wtw_isaaclab.learn.vec_env import WtwVecEnv

from .commands import standard_command
from .disturbance import gravity_trace, unique_draws
from .final_policy import PHYSICAL_GAITS, ControlResponse, sample_in_distribution
from .metrics import EpisodeMetrics


def run_fixed_command(env: WtwVecEnv, policy, command: torch.Tensor, steps: int, settle_s: float = 5,
                      gravity_trace: torch.Tensor | None = None) -> dict:
    """Measure one episode per row, settling for settle_s seconds."""
    return _rollout(env, policy, command, steps, settle_s, EpisodeMetrics, gravity_trace)


def run_in_distribution(env: WtwVecEnv, policy, commands: torch.Tensor, steps: int, settle_s: float = 5,
                        gravity_trace: torch.Tensor | None = None) -> dict:
    """Track one sampled command per environment with velocity settling time in s."""
    return run_fixed_command(env, policy, commands, steps, settle_s, gravity_trace)


def run_control_response(env: WtwVecEnv, policy, command: torch.Tensor, steps: int, settle_s: float = 5,
                         gravity_trace: torch.Tensor | None = None) -> dict:
    """Measure control response and survival with settling time in s."""
    return _rollout(env, policy, command, steps, settle_s, ControlResponse, gravity_trace)


def run_gait(env: WtwVecEnv, policy, record: dict, gait: str, seed: int, steps: int, settle_s: float = 5) -> dict:
    """Measure one physical gait with paired commands and gravity offsets (m/s²)."""
    command_seed = 100 * (seed - 1) + 1 + PHYSICAL_GAITS[gait]
    commands = sample_in_distribution(env.wtw, record, gait, env.num_envs, command_seed)
    # evaluation_cfg disables gravity randomization except under --dr train.
    trace = gravity_trace(env.wtw, steps, command_seed) if env.wtw.domain_rand.randomize_gravity else None
    summary = run_in_distribution(env, policy, commands, steps, settle_s, gravity_trace=trace)
    return dict(command_seed=command_seed, gravity_draws=unique_draws(trace) if trace is not None else [],
                summary=summary)


@torch.inference_mode()
def _rollout(env, policy, command, steps, settle_s, accumulator, gravity_trace=None):
    obs = env.reset()
    try:
        if gravity_trace is not None:
            env.set_gravity_trace(gravity_trace)
        command = command.to(env.commands)
        metrics = accumulator(env.num_envs, env.dt, command.device, settle_s)
        for _ in range(steps):
            env.commands.copy_(command)
            obs, _, dones, infos = env.step(policy(obs))
            metrics.update(env, dones, infos["time_outs_live"])
        return metrics.summary()
    finally:
        if gravity_trace is not None:
            env.set_gravity_trace(None)


def max_trot_speed(env: WtwVecEnv, policy, speeds=(1., 1.5, 2., 2.5, 3., 3.5), frequency: float = 4.,
                   steps: int | None = None, settle_s: float = 5) -> dict:
    """Return the fastest qualifying command in m/s and every trial at frequency in Hz."""
    trials, passing = [], []
    for speed in speeds:
        command = standard_command("trot", speed, frequency=frequency, cfg=env.wtw)
        result = run_fixed_command(env, policy, command, steps or round(20 / env.dt), settle_s)
        vx = result["mean_vx"]
        passed = result["survival"] >= 0.95 and vx is not None and vx >= 0.8 * speed
        trials.append({"command": command.tolist(), "summary": result, "pass": passed})
        if passed:
            passing.append(speed)
    return {"max_trot_speed": max(passing, default=None), "sweep": trials}
