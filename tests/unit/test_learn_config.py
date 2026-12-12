from dataclasses import asdict

import pytest

import wtw_ref as ref
from wtw_isaaclab.learn.config import ACCfg, PPOCfg, RunnerCfg


def test_training_defaults():
    with ref.learner() as wtw:
        assert asdict(ACCfg()) == ref.fields(wtw.AC_Args)
        assert asdict(PPOCfg()) == ref.fields(wtw.PPO_Args)
        assert asdict(RunnerCfg()) == ref.fields(wtw.RunnerArgs)


def test_decoder_rejected():
    with pytest.raises(ValueError, match="use_decoder"):
        ACCfg(use_decoder=True)
