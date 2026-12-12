import torch

import wtw_ref as ref
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.envs.history import ObservationHistory


def test_history_rollover_and_resets():
    env = ref.fake_env(6)
    env.get_privileged_observations = lambda: torch.zeros(6, 2)
    env.get_observations = lambda: obs
    env.step = lambda action: (obs, None, None, {"privileged_obs": env.get_privileged_observations()})
    env.reset = lambda: torch.ones(6, 70)
    env.reset_idx = lambda ids: None
    wrapper = ref.HistoryWrapper(env)
    cfg = go1_cfg()
    cfg.env.num_envs = env.num_envs
    buf = ObservationHistory.from_cfg(cfg)
    assert buf.num_obs_history == wrapper.num_obs_history == 2100
    rng = torch.Generator().manual_seed(92)
    ids = torch.tensor([0, 2])
    for step in range(40):
        obs = torch.randn(6, 70, generator=rng)
        if step == 10:
            env.reset_idx(ids)  # Internal episode reset bypasses the wrapper.
        result = wrapper.step(None)[0] if step % 2 else wrapper.get_observations()
        torch.testing.assert_close(buf.update(obs), result["obs_history"])
        if step == 34:
            wrapper.reset_idx(ids)
            buf.reset_idx(ids)
            torch.testing.assert_close(buf.obs_history, wrapper.obs_history)
    buf.reset()
    torch.testing.assert_close(buf.obs_history, wrapper.reset()["obs_history"])
