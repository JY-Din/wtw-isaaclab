"""Read WTW randomization back from PhysX and check its effect on each robot."""

from contextlib import closing

import gymnasium as gym
import pytest
import torch
from isaaclab_physx.physics import PhysxManager

from wtw_isaaclab.config.scene import apply_scene_settings
from wtw_isaaclab.envs.domain_rand import gravity_events
from wtw_isaaclab.envs.go1_env_cfg import Go1EnvCfg
from wtw_isaaclab.envs.go2_env_cfg import Go2EnvCfg
from wtw_isaaclab.envs.math_utils import quat_rotate_inverse
from wtw_isaaclab.envs.mini_cheetah_env_cfg import MiniCheetahEnvCfg
from wtw_isaaclab.envs.wtw_env import WtwLocomotionEnv

pytestmark = pytest.mark.sim


@pytest.fixture(params=[Go1EnvCfg, MiniCheetahEnvCfg, Go2EnvCfg])
def cfg(request):
    cfg = request.param()
    apply_scene_settings(cfg, cfg.wtw, device=cfg.sim.device, seed=42, num_envs=8)
    cfg.wtw.noise.add_noise = False
    return cfg


def _gravity():
    """Read the live scene acceleration (m/s²), bypassing the static simulation config."""
    return tuple(PhysxManager.get_physics_sim_view().get_gravity())


def _check_draw(values, limits):
    low, high = limits
    assert ((values >= low) & (values <= high)).all()
    assert values.min() < values.max()


def test_materials_and_gravity_schedule(cfg):
    with closing(WtwLocomotionEnv(cfg)) as env:
        obs, _ = env.reset()
        dr = cfg.wtw.domain_rand
        f, r = env.friction_coeffs[:, 0], env.restitutions[:, 0]
        _check_draw(f, dr.friction_range)
        _check_draw(r, dr.restitution_range)
        assert (env.friction_coeffs == f[:, None]).all()
        assert (env.restitutions == r[:, None]).all()
        actual = torch.from_numpy(env.robot.root_view.get_material_properties().numpy())
        expected = torch.stack((f, f, r), 1).cpu()
        assert actual.shape == (8, env.robot.root_view.max_shapes, 3)
        torch.testing.assert_close(actual, expected[:, None].expand_as(actual))
        torch.testing.assert_close(obs["critic"], (torch.stack((f, r), 1) - 0.5) * 2)

        nominal = env.actions.new_tensor([0, 0, -1]).expand(8, 3)
        startup = env.gravities.clone()
        assert startup.any() and (startup == startup[:1]).all()
        assert (startup.abs() <= 1).all()
        torch.testing.assert_close(env.gravity_vec, nominal)
        assert _gravity() == pytest.approx((startup[0] + nominal[0] * 9.8).tolist())
        env.common_step_counter = 395
        for counter in range(396, 403):
            previous = env.gravities.clone()
            direction = env.gravity_vec.clone()
            env.step(torch.zeros_like(env.actions))
            assert env.common_step_counter == counter
            events = gravity_events(counter, 401, 397)
            if events == ["clear"]:
                assert not env.gravities.any()
                torch.testing.assert_close(env.gravity_vec, nominal)
            elif events == ["sample"]:
                assert env.gravities.any() and not torch.equal(env.gravities, startup)
                assert (env.gravities.abs() <= 1).all()
                assert not torch.equal(env.gravity_vec, direction)
            else:
                torch.testing.assert_close(env.gravities, previous)
                torch.testing.assert_close(env.gravity_vec, direction)
            assert (env.gravities == env.gravities[:1]).all()
            total = env.gravities + nominal * 9.8
            assert _gravity() == pytest.approx(total[0].tolist())
            if counter >= 397:
                torch.testing.assert_close(env.gravity_vec, total / total.norm(dim=1, keepdim=True))


def _stand(env, steps):
    """Return mean vertical support (N) over all bodies in the final second of standing."""
    action = torch.zeros_like(env.actions)
    support = []
    for step in range(steps):
        _, _, terminated, timeout, _ = env.step(action)
        assert not (terminated | timeout).any(), step
        if step >= steps - 50:
            # Internal contact forces cancel, so the sum at rest equals the weight
            # even when a Go2 with a 2 to 3 kg payload rests on its rear calves.
            support.append(env.contact_forces[:, :, 2].sum(1))
    return torch.stack(support).mean(0).cpu()


class _MeasuredEnv(WtwLocomotionEnv):
    """Capture the unmodified PhysX bodies in backend order before startup draws."""

    def _randomize_rigid_body_props(self):
        view = self.robot.root_view
        self.masses = torch.from_numpy(view.get_masses().numpy()).clone()
        self.inertias = torch.from_numpy(view.get_inertias().numpy()).clone()
        super()._randomize_rigid_body_props()


@pytest.mark.parametrize("payload", [True, False], ids=["payload", "gravity"])
def test_standing_weight(cfg, payload, set_default_pose):
    dr = cfg.wtw.domain_rand
    dr.randomize_motor_offset = dr.randomize_motor_strength = False
    dr.randomize_base_mass = payload
    dr.randomize_gravity = not payload
    with closing(_MeasuredEnv(cfg)) as env:
        env.reset()
        view = env.robot.root_view
        base = env.robot.backend_body_names.index(env.spec.base_name)
        masses = torch.from_numpy(view.get_masses().numpy())
        inertias = torch.from_numpy(view.get_inertias().numpy())
        expected = env.masses.clone()
        expected[:, base] += env.payloads.cpu()
        torch.testing.assert_close(masses, expected)
        torch.testing.assert_close(inertias, env.inertias * (expected / env.masses)[..., None], atol=1e-7, rtol=1e-5)
        if payload:
            _check_draw(env.payloads, dr.added_mass_range)
            acceleration = 9.8
        else:
            assert not env.payloads.any()
            env._set_gravity(env.actions.new_tensor([0, 0, 1.0]))
            acceleration = 8.8
        assert _gravity() == pytest.approx((0, 0, -acceleration))
        set_default_pose(env)
        # At 100 steps the loaded Go2 was still settling, with support up to 1.029 times its weight.
        support = _stand(env, 250)
        torch.testing.assert_close(support, expected.sum(1) * acceleration, rtol=0.03, atol=0)
        projected = quat_rotate_inverse(env.base_quat, env.gravity_vec)
        torch.testing.assert_close(env.obs_buf["policy"][:, :3], projected)


def test_average_combine(cfg, set_default_pose):
    dr = cfg.wtw.domain_rand
    dr.randomize_motor_offset = dr.randomize_motor_strength = False
    dr.randomize_base_mass = dr.randomize_gravity = dr.randomize_restitution = False
    dr.friction_range = [0., 0.]
    # Align the long support axis with the applied acceleration to isolate sliding from tipping.
    cfg.wtw.terrain.yaw_init_range = 0.
    # DEVIATION: test-only stiff PD stance (100 N·m/rad, 1 N·m·s/rad) isolates sliding
    # from leg deflection and tipping under the 3 m/s² load.
    cfg.wtw.control.control_type = "P"
    cfg.wtw.control.stiffness["joint"] = 100.0
    cfg.wtw.control.damping["joint"] = 1.0
    with closing(WtwLocomotionEnv(cfg)) as env:
        env.reset()
        assert not env.robot.root_view.get_material_properties().numpy().any()
        set_default_pose(env)
        _stand(env, 100)  # Settle onto the plane before measuring displacement.
        start = env.base_pos[:, :2].clone()
        env._set_gravity(env.actions.new_tensor([3., 0., 0.]))
        assert _gravity() == pytest.approx((3., 0., -9.8))
        _stand(env, 50)
        drift = (env.base_pos[:, :2] - start).norm(dim=1)
        print(cfg.robot_name, "maximum drift (m)", drift.max().item())
        # Free sliding at 3 m/s² would cover 1.5 m in 50 steps and 13.5 m in 150 steps.
        assert (drift < 0.10).all(), drift
        _stand(env, 100)
        final_drift = (env.base_pos[:, :2] - start).norm(dim=1)
        assert ((final_drift - drift).abs() < 0.01).all(), (drift, final_drift)


@pytest.mark.parametrize("task", ["WTW-Go1-Play-v0", "WTW-MiniCheetah-Play-v0", "WTW-Go2-Play-v0"])
def test_play(task):
    cfg = gym.envs.registration.load_env_creator(gym.spec(task).kwargs["env_cfg_entry_point"])()
    assert cfg.scene.num_envs == 1
    cfg.seed = 42
    with gym.make(task, cfg=cfg) as wrapped:
        env = wrapped.unwrapped
        assert env.num_envs == 1
        wrapped.reset()
        action = torch.zeros_like(env.actions)
        for _ in range(450):
            wrapped.step(action)
        actual = torch.from_numpy(env.robot.root_view.get_material_properties().numpy())
        torch.testing.assert_close(actual, actual.new_tensor([1, 1, 0]).expand_as(actual))
        assert not env.payloads.any() and not env.gravities.any()
        assert _gravity() == pytest.approx((0, 0, -9.8))


@pytest.mark.parametrize("flag", [
    "randomize_rigids_after_start", "randomize_com_displacement", "randomize_friction_indep", "push_robots",
])
def test_unsupported(cfg, flag):
    setattr(cfg.wtw.domain_rand, flag, True)
    with pytest.raises(NotImplementedError, match=flag):
        WtwLocomotionEnv(cfg)
