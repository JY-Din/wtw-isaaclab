"""Short released-policy regression for ISSUE-012."""

import pytest

from wtw_isaaclab.config.scene import apply_scene_settings
from wtw_isaaclab.envs.go1_env_cfg import Go1PlayEnvCfg
from wtw_isaaclab.envs.wtw_env import WtwLocomotionEnv
from wtw_isaaclab.eval.commands import standard_command
from wtw_isaaclab.eval.config import RELEASE, evaluation_cfg
from wtw_isaaclab.eval.policy import load_jit_policy
from wtw_isaaclab.eval.rollout import run_fixed_command
from wtw_isaaclab.learn.vec_env import WtwVecEnv


@pytest.mark.sim
def test_released_policy_trot():
    cfg = Go1PlayEnvCfg()
    wtw, _ = evaluation_cfg(RELEASE, "go1", 16, 3.0)
    apply_scene_settings(cfg, wtw, device=cfg.sim.device, seed=1)
    with WtwLocomotionEnv(cfg) as env:
        legs = ("FL", "FR", "RL", "RR")
        assert env.joint_names == [f"{leg}_{part}_joint" for leg in legs for part in ("hip", "thigh", "calf")]
        assert env.foot_names == [f"{leg}_foot" for leg in legs]
        policy = load_jit_policy(RELEASE / "checkpoints", env.device)
        summary = run_fixed_command(
            WtwVecEnv(env), policy, standard_command("trot", 1.0), round(3.0 / env.dt), settle_s=1.0
        )
        # ISSUE-012: the 64-env, 10 s probe at 1 m/s had survival 1.0 and r_vxy 0.935.
        assert summary["survival"] == 1.0
        assert summary["r_vxy"] >= 0.8
