"""Policy order against WTW deployment and physical foot placement."""

import ast

import pytest
import torch

import wtw_ref as ref
from wtw_isaaclab.assets.specs import GO1, MINI_CHEETAH
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.rewards import _reward_raibert_heuristic
from wtw_isaaclab.envs.state import WtwState
from wtw_isaaclab.eval.commands import standard_command


def test_policy_order_matches_deploy():
    path = ref.WTW_ROOT / "go1_gym_deploy/envs/lcm_agent.py"
    [joints] = [
        ast.literal_eval(node.value)
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "joint_names" for target in node.targets
        )
    ]
    feet = [name.removesuffix("_hip_joint") + "_foot" for name in joints if name.endswith("_hip_joint")]
    for spec in (GO1, MINI_CHEETAH):
        assert list(spec.joint_names) == joints
        assert list(spec.foot_names) == feet


def test_raibert_nominal_stance():
    cfg = go1_cfg()
    state = WtwState(**ref.random_inputs(ref.fake_env(2)))
    state.commands.copy_(standard_command("trot", 0.0))
    state.base_pos.zero_()
    state.base_quat[:] = torch.tensor([0., 0., 0., 1.])
    width, length = state.commands[0, 12:14]
    for i, foot in enumerate(GO1.foot_names):
        state.foot_positions[:, i, 0] = length / 2 if foot.startswith("F") else -length / 2
        state.foot_positions[:, i, 1] = width / 2 if foot[1] == "L" else -width / 2
    state.foot_positions[1, :, 1].neg_()

    nominal, mirrored = _reward_raibert_heuristic(state, cfg) * cfg.reward_scales.raibert_heuristic
    assert nominal.item() == pytest.approx(0.0, abs=1e-7)
    assert mirrored.item() < -1.0
    assert mirrored.item() == pytest.approx(-4 * width.item() ** 2 * abs(cfg.reward_scales.raibert_heuristic))
