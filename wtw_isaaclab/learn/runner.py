"""WTW rollout, training and deployment export without simulator dependencies."""

import copy
import shutil
import time
from collections import deque
from pathlib import Path
from typing import Protocol

import torch

from .actor_critic import ActorCritic
from .config import ACCfg, PPOCfg, RunnerCfg
from .logger import Logger, load_pkl_stream
from .ppo import PPO


class WtwVecEnvLike(Protocol):
    """N environments, training rows first. Policy dt is in seconds.

    Episode lengths are measured in policy steps, with a writable (N,) buffer.
    Optional curricula and category_names pair weight arrays with gait names.
    """

    num_envs: int
    num_train_envs: int
    num_obs: int
    num_privileged_obs: int
    num_obs_history: int
    num_actions: int
    max_episode_length: int
    dt: float
    episode_length_buf: torch.Tensor

    def reset(self):
        """Reset all environments."""
        ...

    def get_observations(self) -> dict[str, torch.Tensor]:
        """Return obs, privileged_obs and obs_history, each shaped (N, width)."""
        ...

    def step(self, actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict]:
        """Apply (N, A) actions and return observations, (N,) rewards, (N,) dones and infos.

        Optional infos include (N,) time_outs and env_bins, train/episode and
        eval/episode scalar mappings, a curriculum marker and a
        curriculum/distribution mapping of weights_<gait> and grid_<gait>.
        """
        ...


LOSS_NAMES = (
    "mean_value_loss", "mean_surrogate_loss", "adaptation_loss", "mean_decoder_loss",
    "mean_decoder_loss_student", "mean_adaptation_module_test_loss",
    "mean_decoder_test_loss", "mean_decoder_test_loss_student",
)


class Runner:
    """Train WTW policies and write local run artifacts."""

    def __init__(self, env: WtwVecEnvLike, run_dir: str | Path, ac_cfg: ACCfg, ppo_cfg: PPOCfg,
                 runner_cfg: RunnerCfg, device="cpu"):
        self.env = env
        self.device = device
        self.cfg = runner_cfg
        self.run_dir = Path(run_dir)
        self.num_steps_per_env = runner_cfg.num_steps_per_env
        model = ActorCritic(env.num_obs, env.num_privileged_obs, env.num_obs_history, env.num_actions, ac_cfg)
        self.alg = PPO(model, ppo_cfg, device)
        self.alg.init_storage(env.num_train_envs, self.num_steps_per_env, [env.num_obs],
                              [env.num_privileged_obs], [env.num_obs_history], [env.num_actions])
        self.current_learning_iteration = 0
        self.tot_timesteps = 0
        if runner_cfg.resume:
            if runner_cfg.resume_path is None:
                raise ValueError("resume requires resume_path")
            self.load(runner_cfg.resume_path, runner_cfg.resume_curriculum)
        env.reset()
        self.logger = Logger(run_dir)
        self.logger.save_params(AC_Args=ac_cfg, PPO_Args=ppo_cfg, RunnerArgs=runner_cfg)

    def _observations(self, data):
        return tuple(data[k].to(self.device) for k in ("obs", "privileged_obs", "obs_history"))

    def learn(self, num_learning_iterations, init_at_random_ep_len=False, curriculum_dump_freq=500):
        """Run PPO updates. Summaries occur at absolute iterations 0, log_freq, 2*log_freq, ..."""
        env = self.env
        start = previous = time.perf_counter()
        if init_at_random_ep_len:
            # WTW-QUIRK: randomize the episode counters after reset.
            env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
        n = env.num_train_envs
        obs, privileged, history = self._observations(env.get_observations())
        self.alg.actor_critic.train()
        sums = torch.zeros(env.num_envs, device=self.device)
        lengths = torch.zeros_like(sums)
        buffers = [(deque(maxlen=100), deque(maxlen=100)) for _ in range(2)]
        first = self.current_learning_iteration
        for it in range(first, first + num_learning_iterations):
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    train = self.alg.act(obs[:n], privileged[:n], history[:n])
                    evaluation = self.alg.actor_critic.act_student(history[n:])
                    data, rewards, dones, infos = env.step(torch.cat((train, evaluation)))
                    obs, privileged, history = self._observations(data)
                    rewards, dones = rewards.to(self.device), dones.to(self.device)
                    self.alg.process_env_step(rewards[:n], dones[:n], infos)
                    for prefix in ("train/episode", "eval/episode"):
                        if prefix in infos:
                            self.logger.store_metrics(prefix, **infos[prefix])
                    if "curriculum" in infos:
                        sums += rewards
                        lengths += 1
                        done = (dones > 0).nonzero().flatten()
                        for ids, (returns, durations) in zip((done[done < n], done[done >= n]), buffers):
                            returns.extend(sums[ids].tolist())
                            durations.extend(lengths[ids].tolist())
                        sums[done] = lengths[done] = 0

                self.alg.compute_returns(history[:n], privileged[:n])
                # DEVIATION: omit curriculum/info.pkl because WTW's caches are empty.
                # WTW-QUIRK: only the final step's infos determine whether to dump.
                if it % curriculum_dump_freq == 0 and "curriculum/distribution" in infos:
                    self.logger.append_pkl("curriculum/distribution.pkl", {
                        "iteration": it, "distribution": infos["curriculum/distribution"],
                    })

            losses = self.alg.update()
            now = time.perf_counter()
            self.logger.store_metrics(time_elapsed=now - start, time_iter=now - previous,
                                      **dict(zip(LOSS_NAMES, losses, strict=True)))
            previous = now
            if self.cfg.save_video_interval:
                self.log_video(it)
            self.tot_timesteps += self.num_steps_per_env * env.num_envs
            # DEVIATION: advance once per update so later calls continue from the next iteration.
            self.current_learning_iteration = it + 1
            if it % self.cfg.log_freq == 0:
                self.logger.log_metrics_summary(it, {"timesteps": self.tot_timesteps, "iterations": it})
            if it % self.cfg.save_interval == 0:
                self._save(it)
        if num_learning_iterations > 0:
            # WTW-QUIRK: save again even when the last iteration just checkpointed.
            self._save(self.current_learning_iteration - 1)

    def log_video(self, it):
        """Leave video recording disabled."""
        # DEVIATION: retain save_video_interval for compatibility without recording.

    def _save(self, it):
        # DEVIATION: write checkpoints and scripted CPU copies directly under run_dir.
        folder = self.run_dir / "checkpoints"
        folder.mkdir(exist_ok=True)
        model = self.alg.actor_critic
        path = folder / f"ac_weights_{it:06d}.pt"
        torch.save(model.state_dict(), path)
        shutil.copyfile(path, folder / "ac_weights_last.pt")
        for name, module in (("adaptation_module", model.adaptation_module), ("body", model.actor_body)):
            torch.jit.script(copy.deepcopy(module).cpu()).save(str(folder / f"{name}_latest.jit"))

    def load(self, run_dir_or_checkpoint: str | Path, load_curriculum=True):
        """Restore a trusted run or state dict and optionally its latest gait weights.

        For an unnumbered WTW export without numbered siblings, use the last
        distribution iteration if available. Optimizer state is absent in WTW.
        """
        path = Path(run_dir_or_checkpoint)
        if path.is_dir():
            path = path / "checkpoints/ac_weights_last.pt"
        weights = torch.load(path, map_location=self.device, weights_only=True)
        self.alg.actor_critic.load_state_dict(weights, strict=True)
        folder = path.parent
        root = folder.parent if folder.name == "checkpoints" else folder
        suffix = path.stem.removeprefix("ac_weights_")
        # DEVIATION: infer the next iteration from WTW's state-dict-only files.
        numbers = (p.stem.removeprefix("ac_weights_") for p in folder.glob("ac_weights_*.pt"))
        iteration = int(suffix) if suffix.isdigit() else max((int(s) for s in numbers if s.isdigit()), default=-1)
        stream = root / "curriculum/distribution.pkl"
        restore = load_curriculum and hasattr(self.env, "curricula")
        if load_curriculum and stream.exists() and (restore or iteration < 0):
            records = load_pkl_stream(stream)
            if records and iteration < 0:
                iteration = records[-1]["iteration"]
            if records and restore:
                distribution = records[-1]["distribution"]
                for i, gait in enumerate(self.env.category_names):
                    self.env.curricula[i].weights = distribution[f"weights_{gait}"]
        self.current_learning_iteration = iteration + 1
        self.tot_timesteps = self.current_learning_iteration * self.num_steps_per_env * self.env.num_envs

    def get_inference_policy(self, device=None):
        """Return the student mapping observation dictionaries to (N, A) means."""
        model = self.alg.actor_critic.eval()
        if device is not None:
            model.to(device)
        return model.act_inference

    def get_expert_policy(self, device=None):
        """Return the teacher mapping observation dictionaries to (N, A) means."""
        model = self.alg.actor_critic.eval()
        if device is not None:
            model.to(device)
        return model.act_expert
