"""WTW rollout, training and deployment export without simulator dependencies."""

import copy
import json
import os
import shutil
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np
import torch

from .actor_critic import ActorCritic
from .config import ACCfg, PPOCfg, RunnerCfg
from .health import HealthMetrics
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
        self._initial_weights = [copy.deepcopy(c.weights) for c in getattr(env, "curricula", ())]
        self.restored_distribution_iteration: int | None = None
        if runner_cfg.resume:
            if runner_cfg.resume_path is None:
                raise ValueError("resume requires resume_path")
            self.load(runner_cfg.resume_path, runner_cfg.resume_curriculum)
        # DEVIATION: the simulator can skip its additional reward reductions when disabled.
        if hasattr(env, "set_health_metrics"):
            env.set_health_metrics(runner_cfg.health_metrics)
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
            # WTW-QUIRK: ppo_cse/__init__.py:114-116 draws counters even though they stay on the wrapper.
            env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
        n = env.num_train_envs
        obs, privileged, history = self._observations(env.get_observations())
        self.alg.actor_critic.train()
        sums = torch.zeros(env.num_envs, device=self.device)
        lengths = torch.zeros_like(sums)
        buffers = [(deque(maxlen=100), deque(maxlen=100)) for _ in range(2)]
        first = self.current_learning_iteration
        for it in range(first, first + num_learning_iterations):
            # DEVIATION: collect one independent sample per rollout and update.
            health = None
            if self.cfg.health_metrics:
                limit = env.wtw.normalization.clip_actions if hasattr(env, "wtw") else 10.0
                health = HealthMetrics(limit)
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    train = self.alg.act(obs[:n], privileged[:n], history[:n])
                    evaluation = self.alg.actor_critic.act_student(history[n:])
                    data, rewards, dones, infos = env.step(torch.cat((train, evaluation)))
                    obs, privileged, history = self._observations(data)
                    rewards, dones = rewards.to(self.device), dones.to(self.device)
                    self.alg.process_env_step(rewards[:n], dones[:n], infos, health)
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
                if it % curriculum_dump_freq == 0:
                    self._dump_curriculum(it, infos)

            losses = self.alg.update(health)
            now = time.perf_counter()
            self.logger.store_metrics(time_elapsed=now - start, time_iter=now - previous,
                                      **dict(zip(LOSS_NAMES, losses, strict=True)))
            # DEVIATION: the distribution still holds the last minibatch's pre-update std.
            if health is not None:
                self.logger.store_metrics("train/health", **health.summary(self.alg.actor_critic.std))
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
            final = self.current_learning_iteration - 1
            self._save(final)
            # DEVIATION: WTW only dumps every 500 iterations. Pair the final model with its own grid.
            if final % curriculum_dump_freq != 0:
                self._dump_curriculum(final, infos)

    def _dump_curriculum(self, it: int, infos: dict) -> None:
        if "curriculum/distribution" in infos:
            self.logger.append_pkl("curriculum/distribution.pkl", {
                "iteration": it, "distribution": infos["curriculum/distribution"],
            })

    def log_video(self, it):
        """Leave video recording disabled."""
        # DEVIATION: retain save_video_interval for compatibility without recording.

    def _save(self, it: int) -> None:
        # DEVIATION: finish all writes before publishing any file, with the latest sidecar last.
        folder = self.run_dir / "checkpoints"
        folder.mkdir(exist_ok=True)
        model = self.alg.actor_critic
        stem = f"ac_weights_{it:06d}"
        counters = json.dumps({"iteration": it, "timesteps": self.tot_timesteps}) + "\n"
        token = uuid4().hex
        staged = {}

        def stage(name: str) -> Path:
            # Torch embeds the stem in its archive. Change only the extension so
            # interrupted writes keep the same contents but miss ac_weights_*.pt.
            destination = folder / name
            temp = destination.with_suffix(f"{destination.suffix}-tmp-{token}")
            staged[temp] = destination
            return temp

        try:
            path = stage(f"{stem}.pt")
            torch.save(model.state_dict(), path)
            stage(f"{stem}.json").write_text(counters)
            for name, module in (("adaptation_module", model.adaptation_module), ("body", model.actor_body)):
                torch.jit.script(copy.deepcopy(module).cpu()).save(str(stage(f"{name}_latest.jit")))
            shutil.copyfile(path, stage("ac_weights_last.pt"))
            stage("ac_weights_last.json").write_text(counters)
            for temp, destination in staged.items():
                os.replace(temp, destination)
        finally:
            for temp in staged:
                temp.unlink(missing_ok=True)

    def load(self, run_dir_or_checkpoint: str | Path, load_curriculum=True):
        """Load weights with fresh optimizers and curriculum appropriate to the checkpoint."""
        path = Path(run_dir_or_checkpoint)
        if path.is_dir():
            path = path / "checkpoints/ac_weights_last.pt"
        weights = torch.load(path, map_location=self.device, weights_only=True)
        self.alg.actor_critic.load_state_dict(weights, strict=True)
        self.alg.reset_optimizers()
        folder = path.parent
        root = folder.parent if folder.name == "checkpoints" else folder
        suffix = path.stem.removeprefix("ac_weights_")
        numbered = suffix.isdigit()
        metadata = path.with_suffix(".json")
        has_metadata = metadata.exists()
        if has_metadata:
            counters = json.loads(metadata.read_text())
            iteration = counters["iteration"]
            self.tot_timesteps = counters["timesteps"]
        else:
            # DEVIATION: infer progress for WTW exports and older state-dict-only runs.
            numbers = (p.stem.removeprefix("ac_weights_") for p in folder.glob("ac_weights_*.pt"))
            iteration = int(suffix) if numbered else max((int(s) for s in numbers if s.isdigit()), default=-1)

        self.restored_distribution_iteration = None
        stream = root / "curriculum/distribution.pkl"
        restore = load_curriculum and hasattr(self.env, "curricula")
        records = []
        if load_curriculum and stream.exists() and (restore or iteration < 0):
            records = load_pkl_stream(stream)
        if records and iteration < 0:
            iteration = records[-1]["iteration"]
        if restore:
            # WTW-QUIRK: without a sidecar, WTW resumes the latest file with the last record.
            cutoff = iteration if has_metadata else None
            if numbered:
                cutoff = int(suffix)
            self._restore_curriculum(records, cutoff)
        self.current_learning_iteration = iteration + 1
        if not has_metadata:
            self.tot_timesteps = self.current_learning_iteration * self.num_steps_per_env * self.env.num_envs
            print(f"No checkpoint metadata for {path}. Estimated next iteration {self.current_learning_iteration}, "
                  f"estimated cumulative timesteps {self.tot_timesteps}", flush=True)

    def _restore_curriculum(self, records: list[dict], cutoff: int | None) -> None:
        if cutoff is None:
            if not records:
                return
            record = records[-1]
        else:
            eligible = (r for r in reversed(records) if r["iteration"] <= cutoff)
            record = max(eligible, key=lambda r: r["iteration"], default=None)
            if record is None:
                warnings.warn(f"No curriculum at or before iteration {cutoff}, using initial weights", stacklevel=3)
                for curriculum, initial in zip(self.env.curricula, self._initial_weights, strict=True):
                    curriculum.weights = copy.deepcopy(initial)
                return
        distribution = record["distribution"]
        # Validate every gait before replacing any weights. Equal bin counts can mask changed limits.
        for gait, curriculum in zip(self.env.category_names, self.env.curricula, strict=True):
            weights, grid = f"weights_{gait}", f"grid_{gait}"
            if weights not in distribution or grid not in distribution:
                raise ValueError(f"Missing curriculum weights or grid for {gait}")
            if np.shape(distribution[weights]) != curriculum.weights.shape:
                raise ValueError(f"Curriculum weights shape mismatch for {gait}")
            if not np.array_equal(distribution[grid], curriculum.grid):
                raise ValueError(f"Curriculum grid mismatch for {gait}")
        for gait, curriculum in zip(self.env.category_names, self.env.curricula, strict=True):
            curriculum.weights = distribution[f"weights_{gait}"]
        self.restored_distribution_iteration = record["iteration"]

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
