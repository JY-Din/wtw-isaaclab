import torch

import wtw_ref as ref
from wtw_isaaclab.learn.actor_critic import ActorCritic
from wtw_isaaclab.learn.config import ACCfg

DIMS = (70, 2, 2100, 12)


def test_default_policy():
    with ref.learner() as wtw:
        torch.manual_seed(7)
        expected = wtw.ActorCritic(*DIMS)
        torch.manual_seed(7)
        model = ActorCritic(*DIMS, ACCfg())
        assert list(model.state_dict()) == list(expected.state_dict())
        torch.testing.assert_close(model.state_dict(), expected.state_dict())
        model.load_state_dict(expected.state_dict())
        h, p = torch.randn(5, 2100), torch.randn(5, 2)
        torch.manual_seed(8)
        actions = expected.act(h)
        torch.manual_seed(8)
        torch.testing.assert_close(model.act(h), actions)
        for attr in ("entropy", "action_mean", "action_std"):
            torch.testing.assert_close(getattr(model, attr), getattr(expected, attr))
        torch.testing.assert_close(model.get_actions_log_prob(actions), expected.get_actions_log_prob(actions))
        torch.testing.assert_close(model.evaluate(h, p), expected.evaluate(h, p))
        torch.testing.assert_close(model.get_student_latent(h), expected.get_student_latent(h))
        ob = {"obs_history": h, "privileged_obs": p}
        for method, args in (("act_student", (h,)), ("act_teacher", (h, p)),
                             ("act_inference", (ob,)), ("act_expert", (ob,))):
            info, gold = {}, {}
            torch.testing.assert_close(getattr(model, method)(*args, info), getattr(expected, method)(*args, gold))
            torch.testing.assert_close(info, gold)


def test_normal_validation_method():
    ActorCritic(*DIMS, ACCfg())
    assert callable(torch.distributions.Normal.set_default_validate_args)


def test_pretrained_policy():
    torch.manual_seed(12)
    model = ActorCritic(*DIMS, ACCfg())
    folder = ref.WTW_RUN / "checkpoints"
    model.load_state_dict(torch.load(folder / "ac_weights_last.pt", map_location="cpu", weights_only=True),
                          strict=True)
    adapt = torch.jit.load(str(folder / "adaptation_module_latest.jit"), map_location="cpu")
    body = torch.jit.load(str(folder / "body_latest.jit"), map_location="cpu")
    h = torch.randn(8, 2100)
    torch.testing.assert_close(model.act_student(h), body(torch.cat((h, adapt(h)), -1)))
