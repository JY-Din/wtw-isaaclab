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


def test_episode_reset_preserves_published_history():
    buf = ObservationHistory(4, num_obs=2, num_observation_history=3)
    for obs in torch.arange(1, 25, dtype=torch.float32).reshape(3, 4, 2):
        published = buf.update(obs)
    view = published[:3]
    before = published.clone()
    ids = torch.tensor([0, 2])
    continuing = torch.tensor([1, 3])

    buf.reset_idx(ids)
    assert buf.obs_history is not published
    assert torch.equal(published, before)
    assert torch.equal(view, before[:3])
    assert not buf.obs_history[ids].any()
    assert torch.equal(buf.obs_history[continuing], before[continuing])

    obs = torch.arange(25, 33, dtype=torch.float32).reshape(4, 2)
    updated = buf.update(obs)
    assert not updated[ids, :-2].any()
    assert torch.equal(updated[continuing, :-2], before[continuing, 2:])
    assert torch.equal(updated[:, -2:], obs)


def test_empty_episode_reset_is_noop():
    buf = ObservationHistory(2, num_obs=1, num_observation_history=2)
    published = buf.update(torch.ones(2, 1))
    before = published.clone()
    buf.reset_idx(torch.empty(0, dtype=torch.long))
    assert buf.obs_history is published
    assert torch.equal(published, before)
