"""Fixed-command rollouts with WTW's reset and observation history order."""

import torch

from wtw_isaaclab.learn.vec_env import WtwVecEnv

from .commands import standard_command
from .metrics import EpisodeMetrics


@torch.inference_mode()
def run_fixed_command(env: WtwVecEnv, policy, command: torch.Tensor, steps: int, settle_s: float = 5) -> dict:
    """Measure one episode per row, settling for settle_s seconds."""
    obs = env.reset()
    command = command.to(env.commands)
    metrics = EpisodeMetrics(env.num_envs, env.dt, command.device, settle_s)
    for _ in range(steps):
        env.commands.copy_(command)
        obs, _, dones, infos = env.step(policy(obs))
        metrics.update(env, dones, infos["time_outs"])
    return metrics.summary()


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
