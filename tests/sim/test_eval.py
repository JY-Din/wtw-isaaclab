"""Released WTW policy integration without parity thresholds."""

import json
import math

import pytest
import torch

from wtw_isaaclab.config.scene import apply_scene_settings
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
    wtw, settings = evaluation_cfg(RELEASE, "go1", 16, 2)
    apply_scene_settings(cfg, wtw, device=cfg.sim.device, seed=1)
    checkpoints = RELEASE / "checkpoints"
    with WtwLocomotionEnv(cfg) as env:
        command = standard_command("trot", 1, cfg=env.wtw).to(env.device)
        policy = load_jit_policy(checkpoints, env.device)
        steps = round(2 / env.dt)

        class CheckedEnv(WtwVecEnv):
            def step(self, actions):
                result = super().step(actions)
                torch.testing.assert_close(result[3]["time_outs_live"], self.env.reset_time_outs)
                live = ~result[2]
                torch.testing.assert_close(self.commands[live], command.expand_as(self.commands)[live])
                return result

        summary = run_fixed_command(CheckedEnv(env), policy, command, steps, settle_s=0)
        assert summary["steps"] == 100
        assert all(math.isfinite(value) for value in summary.values())
        report = dict(provenance=provenance(RELEASE, checkpoints, [], env.dt, steps, settings, policy),
                      suites={"trot_1": dict(command=command.tolist(), summary=summary)})
        path = tmp_path / "eval.json"
        write_report(path, report)
        assert json.loads(path.read_text()) == report


@pytest.mark.sim
def test_final_policy_rollouts():
    from wtw_isaaclab.envs.commands import CommandManager
    from wtw_isaaclab.eval.final_policy import sample_in_distribution
    from wtw_isaaclab.eval.rollout import run_control_response, run_in_distribution

    cfg = Go1PlayEnvCfg()
    wtw, _ = evaluation_cfg(RELEASE, "go1", 8, 2)
    wtw.env.episode_length_s = 2
    apply_scene_settings(cfg, wtw, device=cfg.sim.device, seed=1)
    manager = CommandManager(cfg.wtw)
    record = {"distribution": {f"weights_{name}": grid.weights
                               for name, grid in zip(manager.category_names, manager.curricula)}}
    commands = sample_in_distribution(cfg.wtw, record, "trot", 8, seed=2)
    with WtwLocomotionEnv(cfg) as raw:
        env = WtwVecEnv(raw)
        policy = load_jit_policy(RELEASE / "checkpoints", env.device)
        steps = round(2 / env.dt)
        tracking = run_in_distribution(env, policy, commands, steps, settle_s=0.5)
        command = standard_command("trot", 1, body_height=0.1, cfg=cfg.wtw)
        control = run_control_response(env, policy, command, steps, settle_s=0.5)
        assert {"r_vxy", "r_wz", "r_cf", "r_cv", "survival"} <= tracking.keys()
        assert {"body_height", "footswing", "stance_width", "pitch", "survival"} <= control.keys()
        for summary in (tracking, control):
            assert summary["steps"] == steps and summary["num_envs"] == 8
            assert all(math.isfinite(value) for value in summary.values())


@pytest.mark.sim
def test_gravity_trace_and_restore():
    from isaaclab_physx.physics import PhysxManager

    cfg = Go1PlayEnvCfg()
    apply_scene_settings(cfg, cfg.wtw, device=cfg.sim.device, seed=4, num_envs=8)
    cfg.wtw.domain_rand.randomize_gravity = True
    trace = torch.tensor([[.2, -.1, .3], [.5, .1, -.4], [0., 0., 0.], [-.4, .2, .1]])

    def check_gravity(offset):
        total = offset + offset.new_tensor([0., 0., -9.8])
        actual = tuple(PhysxManager.get_physics_sim_view().get_gravity())
        assert actual == pytest.approx(total.tolist())
        expected = total.to(env.device).expand_as(env.gravity_vec) / total.norm().item()
        torch.testing.assert_close(env.gravity_vec, expected)

    with WtwLocomotionEnv(cfg) as raw:
        env = WtwVecEnv(raw)
        env.reset()
        action = torch.zeros_like(env.actions)
        raw.common_step_counter = 394  # The scheduled clear at 397 must not override row 3.
        env.set_gravity_trace(trace)
        for i in range(len(trace) + 2):
            check_gravity(trace[min(i, len(trace) - 1)])
            env.step(action)
        env.set_gravity_trace(None)
        raw.common_step_counter = 396
        env.step(action)
        check_gravity(torch.zeros(3))
        for _ in range(4):
            env.step(action)
        assert raw.common_step_counter == 401
        assert env.gravities.any()
        check_gravity(env.gravities[0])


@pytest.mark.sim
def test_two_seed_training_dr():
    from types import SimpleNamespace

    from scripts.evaluate import measure_suites
    from wtw_isaaclab.eval.disturbance import gravity_trace, unique_draws
    from wtw_isaaclab.eval.final_policy import PHYSICAL_GAITS, select_distribution

    cfg, _ = evaluation_cfg(RELEASE, "go1", 8, 2., domain_rand=True, final=True)
    record, _ = select_distribution(cfg, RELEASE, None)
    policy = load_jit_policy(RELEASE / "checkpoints", "cpu")
    args = SimpleNamespace(final=True, dr="train", device=Go1PlayEnvCfg().sim.device)
    steps = round(2 / cfg.dt)
    report = dict(robot="go1", provenance=dict(seeds=[1, 2], steps=steps, settle_s=5.), suites={})
    measure_suites(args, cfg, policy, report, [], record)
    assert len(report["suites"]) == 4 and "sweep" not in report
    for gait, index in PHYSICAL_GAITS.items():
        suite = report["suites"][f"table4_{gait}"]
        assert suite["summary"]["num_envs"] == 16 and suite["summary"]["steps"] == 200
        for seed in (1, 2):
            entry = suite["seeds"][str(seed)]
            command_seed = 100 * (seed - 1) + 1 + index
            assert entry["command_seed"] == command_seed
            assert len(entry["gravity_draws"]) == 1
            assert entry["gravity_draws"] == unique_draws(gravity_trace(cfg, steps, command_seed))
            summary = entry["summary"]
            assert summary["steps"] == 100 and summary["num_envs"] == 8
            assert 0 <= summary["survival"] <= 1
        assert suite["seeds"]["1"]["gravity_draws"] != suite["seeds"]["2"]["gravity_draws"]


@pytest.mark.sim
def test_frozen_checkpoint_replay(tmp_path):
    """Replay 100 sampled steps and compare the first episodes across history modes."""
    import hashlib
    import pickle
    from dataclasses import asdict

    import yaml

    from scripts import diagnose_checkpoints as driver
    from wtw_isaaclab.config.wtw_cfg import go1_cfg
    from wtw_isaaclab.envs.commands import CommandManager
    from wtw_isaaclab.learn.actor_critic import ActorCritic
    from wtw_isaaclab.learn.config import ACCfg

    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "curriculum").mkdir()
    cfg = go1_cfg()
    cfg.env.episode_length_s = 1  # Every row starts a second episode within the short rollout.
    cfg.commands.resampling_time = 1
    ac = ACCfg(actor_hidden_dims=[8], critic_hidden_dims=[8], adaptation_module_branch_hidden_dims=[8])
    (run / "run_info.json").write_text(json.dumps({"robot": "go1"}))
    (run / "wtw_cfg.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    (run / "parameters.yaml").write_text(yaml.safe_dump(dict(AC_Args=asdict(ac))))
    torch.manual_seed(7)
    model = ActorCritic(70, 2, 2100, 12, ac)
    weights = run / "checkpoints/ac_weights_000400.pt"
    torch.save(model.state_dict(), weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    manager = CommandManager(cfg, 1)
    grid = {}
    for name, c in zip(manager.category_names, manager.curricula, strict=True):
        grid[f"weights_{name}"] = c.weights * .5
        grid[f"grid_{name}"] = c.grid
    with (run / "curriculum/distribution.pkl").open("wb") as stream:
        pickle.dump(dict(iteration=0, distribution=grid), stream)

    def replay(argv):
        args = driver.parser().parse_args(argv)
        settings, record, policies, report = driver.prepare(args, argv)
        driver.diagnose(settings, record, policies, report, Go1PlayEnvCfg().sim.device)
        for name in manager.category_names:
            key = f"weights_{name}"
            assert (record["distribution"][key] == grid[key]).all()
        json.dumps(report, allow_nan=False)
        return report["results"]

    argv = ["--policy", f"{run}:400", "--policy", f"{run}:last", "--num_envs", "64", "--steps", "100",
            "--actions", "sampled"]
    default = replay(argv)
    first, second = default
    assert first == second
    assert first["model_sha256_before"] == first["model_sha256_after"]
    assert first["sha256"] == {weights.name: digest} and hashlib.sha256(weights.read_bytes()).hexdigest() == digest
    assert first["curriculum_unchanged"]
    cohort = first["cohorts"]["first"]
    assert cohort["falls"] + cohort["timeouts"] == 64
    assert sum(s["env_steps"] for s in first["strata"]["category"].values()) == 64 * 100

    both = replay([*argv, "--history", "both"])
    for baseline, keep, clear in zip(default, both[::2], both[1::2], strict=True):
        assert keep["history"] == "keep" and clear["history"] == "clear"
        assert keep == baseline
        for key in ("run_dir", "iteration", "sha256", "arm"):
            assert clear[key] == keep[key]
        assert clear["cohorts"]["first"] == keep["cohorts"]["first"]
