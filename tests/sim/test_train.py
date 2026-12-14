"""Exercise WTW training, deployment artifacts and resume on live Go1 environments."""

import json
import math

import numpy as np
import pytest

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
    cfg.scene.num_envs = 64
    cfg.seed = 1
    run = tmp_path / "run"
    with WtwLocomotionEnv(cfg) as env:
        vec = WtwVecEnv(env)
        runner = Runner(vec, run, ACCfg(), PPOCfg(), RunnerCfg(log_freq=1), device=env.device)
        try:
            runner.learn(3, init_at_random_ep_len=True)
        finally:
            runner.logger.close()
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
            second.learn(1, init_at_random_ep_len=True)
        finally:
            second.logger.close()
        assert _rows(second.run_dir)[0]["iterations"] == 3
