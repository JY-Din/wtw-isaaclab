"""Released WTW policy integration without parity thresholds."""

import json
import math

import pytest
import torch

from wtw_isaaclab.envs.go1_env_cfg import Go1PlayEnvCfg
from wtw_isaaclab.envs.wtw_env import WtwLocomotionEnv
from wtw_isaaclab.eval.commands import standard_command
from wtw_isaaclab.eval.config import RELEASE, evaluation_cfg
from wtw_isaaclab.eval.policy import load_jit_policy
from wtw_isaaclab.eval.report import provenance, write_report
from wtw_isaaclab.eval.rollout import run_fixed_command
from wtw_isaaclab.learn.vec_env import WtwVecEnv


@pytest.mark.sim
def test_released_trot(tmp_path):
    cfg = Go1PlayEnvCfg()
    cfg.wtw, settings = evaluation_cfg(RELEASE, "go1", 16, 2)
    cfg.scene.num_envs = cfg.wtw.env.num_envs
    cfg.seed = 1
    checkpoints = RELEASE / "checkpoints"
    with WtwLocomotionEnv(cfg) as env:
        command = standard_command("trot", 1, cfg=env.wtw).to(env.device)
        policy = load_jit_policy(checkpoints, env.device)
        steps = round(2 / env.dt)

        class CheckedEnv(WtwVecEnv):
            def step(self, actions):
                result = super().step(actions)
                live = ~result[2]
                torch.testing.assert_close(self.commands[live], command.expand_as(self.commands)[live])
                return result

        summary = run_fixed_command(CheckedEnv(env), policy, command, steps, settle_s=0)
        assert summary["steps"] == 100
        assert all(math.isfinite(value) for value in summary.values())
        report = dict(provenance=provenance(RELEASE, checkpoints, [], env.dt, steps, settings),
                      suites={"trot_1": dict(command=command.tolist(), summary=summary)})
        path = tmp_path / "eval.json"
        write_report(path, report)
        assert json.loads(path.read_text()) == report
