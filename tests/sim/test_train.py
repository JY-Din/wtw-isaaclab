"""Exercise WTW training, deployment artifacts and resume on live Go1 environments."""

import json
import math

import numpy as np
import pytest
import torch

from wtw_isaaclab.config.scene import apply_scene_settings
from wtw_isaaclab.envs.go1_env_cfg import Go1EnvCfg
from wtw_isaaclab.envs.wtw_env import WtwLocomotionEnv
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg
from wtw_isaaclab.learn.logger import load_pkl_stream
from wtw_isaaclab.learn.runner import Runner
from wtw_isaaclab.learn.vec_env import WtwVecEnv


def _rows(folder):
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    for row in rows:
        assert all(math.isfinite(value) for value in row.values())
        assert {
            "train/episode/rew_total/mean", "train/episode/command_area_trot/mean",
            "train/episode/max_command_x_vel/mean", "train/episode/max_command_yaw_vel/mean",
            "adaptation_loss/mean",
        } <= row.keys()
    return rows


@pytest.mark.sim
def test_train_and_resume(tmp_path):
    cfg = Go1EnvCfg()
    apply_scene_settings(cfg, cfg.wtw, device=cfg.sim.device, seed=1, num_envs=64)
    run = tmp_path / "run"
    with WtwLocomotionEnv(cfg) as env:
        vec = WtwVecEnv(env)
        runner = Runner(vec, run, ACCfg(), PPOCfg(), RunnerCfg(log_freq=1), device=env.device)
        try:
            runner.learn(3, init_at_random_ep_len=True)
        finally:
            runner.logger.close()
        assert vec.episode_length_buf is not env.episode_length_buf
        assert env.episode_length_buf.max().item() <= 1 + 3 * runner.num_steps_per_env
        assert [row["iterations"] for row in _rows(run)] == [0, 1, 2]
        assert any((run / "tb").iterdir())
        assert (run / "parameters.yaml").is_file()
        for name in ("ac_weights_000000.pt", "ac_weights_last.pt", "body_latest.jit", "adaptation_module_latest.jit"):
            assert (run / "checkpoints" / name).stat().st_size > 0
        distribution = load_pkl_stream(run / "curriculum/distribution.pkl")[-1]["distribution"]
        assert all(np.isfinite(value).all() for value in distribution.values())
        # Make a missing restore observable even before the curriculum expands.
        for curriculum in env.curricula:
            curriculum.weights.fill(0.5)
        resume = RunnerCfg(log_freq=1, resume=True, resume_path=str(run))
        second = Runner(vec, tmp_path / "resume", ACCfg(), PPOCfg(), resume, device=env.device)
        try:
            for name, curriculum in zip(env.category_names, env.curricula, strict=True):
                np.testing.assert_array_equal(curriculum.weights, distribution[f"weights_{name}"])
            assert second.tot_timesteps == 3 * 64 * runner.num_steps_per_env
            second.learn(1, init_at_random_ep_len=True)
        finally:
            second.logger.close()
        assert _rows(second.run_dir)[0]["iterations"] == 3


@pytest.mark.sim
def test_training_health_metrics(tmp_path, monkeypatch):
    cfg = Go1EnvCfg()
    # Short episodes guarantee a reset in each rollout, even if no robot falls.
    cfg.wtw.env.episode_length_s = 0.08
    apply_scene_settings(cfg, cfg.wtw, device=cfg.sim.device, seed=1, num_envs=16)
    with WtwLocomotionEnv(cfg) as env:
        vec = WtwVecEnv(env)
        settings = RunnerCfg(num_steps_per_env=env.max_episode_length + 1, log_freq=1, health_metrics=True)
        ppo = PPOCfg(num_learning_epochs=1, num_mini_batches=1)
        runner = Runner(vec, tmp_path, ACCfg(), ppo, settings, device=env.device)
        terms = [f"rew_{name}" for name in env.episode_sums]
        step = vec.step
        reset_steps = []

        def check_step(actions):
            lengths = env.episode_length_buf + 1
            previous = env.extras["train/episode"]
            before = torch.stack(tuple(env.episode_sums.values())).sum(1)
            data, rewards, dones, infos = step(actions)
            means = infos["train/health_step"]
            assert means.keys() == set(terms)
            torch.testing.assert_close(means["rew_total"], rewards.mean())
            done_ids = dones.nonzero().flatten()
            count = len(done_ids)
            reset_steps.append(count > 0)
            after = torch.stack(tuple(env.episode_sums.values())).sum(1)
            if count:
                reset = infos["train/health_reset"]
                assert reset.keys() == {"count", "length_sum", *terms}
                assert reset["count"] == count
                torch.testing.assert_close(reset["length_sum"], lengths[done_ids].sum())
                completed = torch.stack([reset[key] for key in terms])
                legacy = torch.stack([infos["train/episode"][key] for key in terms])
                torch.testing.assert_close(completed / count, legacy)
                after += completed
            else:
                assert "train/health_reset" not in infos
                assert infos["train/episode"] is previous
            # Reconstruct every accumulator, including the ones cleared on reset.
            increments = torch.stack([means[key] for key in terms]) * env.num_train_envs
            torch.testing.assert_close(after, before + increments)
            return data, rewards, dones, infos

        monkeypatch.setattr(vec, "step", check_step)
        try:
            runner.learn(2)
        finally:
            runner.logger.close()
        assert len(reset_steps) == 2 * settings.num_steps_per_env
        assert any(reset_steps) and not all(reset_steps)
        keys = {
            "learning_rate", "learning_rate_min", "learning_rate_max", "kl_mean", "kl_max", "kl_sample_max",
            "grad_norm", "grad_norm_max", "action_std", "clipped_action_share", "clipped_mean_share",
            "saturated_env_share", "action_mean_abs_max", "latent_abs_max", "latent_abs_mean", "step_reward",
            "falls", "timeouts", "episode_length", "reset_steps", "stale_timeout_bootstraps",
        }
        keys.update(f"{prefix}/{term}" for prefix in ("step", "episode") for term in terms)
        rows = _rows(tmp_path)
        assert len(rows) == 2
        for i, row in enumerate(rows):
            assert {f"train/health/{key}/mean" for key in keys} <= row.keys()
            start = i * settings.num_steps_per_env
            assert row["train/health/reset_steps/mean"] == sum(reset_steps[start:start + settings.num_steps_per_env])
            assert row["train/health/step_reward/mean"] == pytest.approx(row["train/health/step/rew_total/mean"])
