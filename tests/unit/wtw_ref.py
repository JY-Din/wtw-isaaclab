"""Load the pinned WTW code in isolation and supply IsaacGym-compatible math."""

import ast
import copy
import math
import os
import sys
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

WTW_ROOT = Path(os.environ.get("WTW_ROOT", Path(__file__).resolve().parents[2] / "third_party/walk-these-ways"))
NET = WTW_ROOT / "resources/actuator_nets/unitree_go1.pt"


def normalize(x, eps=1e-9):
    return x / x.norm(dim=-1, keepdim=True).clamp(min=eps)


def quat_mul(a, b):
    x, y, z, w = a.unbind(-1)
    i, j, k, r = b.unbind(-1)
    return torch.stack((w*i+x*r+y*k-z*j, w*j+y*r+z*i-x*k,
                        w*k+z*r+x*j-y*i, w*r-x*i-y*j-z*k), -1)


def quat_conjugate(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def quat_apply(q, v):
    shape = v.shape
    xyz = q.reshape(-1, 4)[:, :3]
    v = v.reshape(-1, 3)
    t = 2 * xyz.cross(v, dim=-1)
    return (v + q.reshape(-1, 4)[:, 3:] * t + xyz.cross(t, dim=-1)).reshape(shape)


def quat_rotate(q, v):
    xyz, w = q[:, :3], q[:, 3:]
    return (v * (2 * w.square() - 1) + 2 * xyz.cross(v, dim=-1) * w
            + 2 * xyz * torch.bmm(xyz[:, None], v[:, :, None]).view(-1, 1))


def quat_rotate_inverse(q, v):
    return quat_rotate(quat_conjugate(q), v)


def quat_from_angle_axis(angle, axis):
    half = angle.reshape(-1, 1) / 2
    return normalize(torch.cat((normalize(axis) * half.sin(), half.cos()), -1))


def torch_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(*shape, device=device) + lower


class Proto:
    def __init_subclass__(cls, cli=False):
        super().__init_subclass__()


class Wrapper:
    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self):
        return self.env.reset()

    def reset_idx(self, ids):
        return self.env.reset_idx(ids)


@contextmanager
def isolated_modules():
    """Restore all replaced packages, including when an upstream import fails."""
    roots = {"go1_gym_learn", "go1_gym", "isaacgym", "gym", "ml_logger", "params_proto", "matplotlib"}

    def selected():
        return {k: v for k, v in sys.modules.items() if k.partition(".")[0] in roots}

    saved = selected()
    old_flag = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(WTW_ROOT))
        for key in saved:
            del sys.modules[key]
        yield
    finally:
        for key in selected():
            del sys.modules[key]
        sys.modules.update(saved)
        sys.path.pop(0)
        sys.dont_write_bytecode = old_flag


def stub(name, **attrs):
    mod = sys.modules[name] = ModuleType(name)
    vars(mod).update(attrs)
    return mod


def training_config():
    """Apply only direct Cfg.section.field assignments from train_go1."""
    cfg = import_module("go1_gym.envs.base.legged_robot_config").Cfg
    import_module("go1_gym.envs.go1.go1_config").config_go1(cfg)
    path = WTW_ROOT / "scripts/train.py"
    train = next(n for n in ast.parse(path.read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name == "train_go1")
    for node in train.body:
        match node:
            case ast.Assign(targets=[ast.Attribute(value=ast.Attribute(value=ast.Name(id="Cfg")))]):
                exec(compile(ast.Module([node], []), str(path), "exec"), {"Cfg": cfg})
    return cfg


with isolated_modules():
    stub("params_proto", PrefixProto=Proto, ParamsProto=Proto, Meta=Proto)
    stub("ml_logger")
    stub("gym", Env=object, Wrapper=Wrapper, spaces=SimpleNamespace())
    stub("matplotlib", pyplot=stub("matplotlib.pyplot"))
    utils = stub("isaacgym.torch_utils", np=np, torch=torch, normalize=normalize,
                 quat_mul=quat_mul, quat_apply=quat_apply, quat_rotate=quat_rotate,
                 quat_rotate_inverse=quat_rotate_inverse, quat_conjugate=quat_conjugate,
                 quat_from_angle_axis=quat_from_angle_axis, torch_rand_float=torch_rand_float)
    stub("isaacgym", torch_utils=utils, **{k: stub("isaacgym." + k)
         for k in ("gymtorch", "gymapi", "gymutil", "terrain_utils")})
    Cfg = training_config()
    robot = import_module("go1_gym.envs.base.legged_robot")
    LeggedRobot = robot.LeggedRobot
    curriculum = import_module("go1_gym.envs.base.curriculum")
    rewards = import_module("go1_gym.envs.rewards.corl_rewards")
    CoRLRewards = rewards.CoRLRewards
    HistoryWrapper = import_module("go1_gym.envs.wrappers.history_wrapper").HistoryWrapper
    math_utils = import_module("go1_gym.utils.math_utils")
    # WTW uses the removed np.int alias. Keep the shim local to legged_robot.
    robot.np = SimpleNamespace(**(vars(np) | {"int": int}))


def call(method, env, *args):
    """Run an unbound method, restoring its two lazy imports temporarily."""
    with isolated_modules():
        for mod in (curriculum, rewards):
            sys.modules[mod.__name__] = mod
        return getattr(LeggedRobot, method)(env, *args)


def fields(section):
    return {k: v for k, v in vars(section).items() if not k.startswith("_")}


def fake_env(n):
    cfg = SimpleNamespace(**{k: SimpleNamespace(**fields(v)) for k, v in fields(Cfg).items()
                             if isinstance(v, type)})
    # Mimic gymutil.parse_sim_config writing into IsaacGym's float32 SimParams.dt.
    dt = cfg.control.decimation * float(np.float32(cfg.sim.dt))
    cfg.env.max_episode_length = math.ceil(cfg.env.episode_length_s / dt)
    return SimpleNamespace(cfg=cfg, device="cpu", num_envs=n, dt=dt, num_dof=12, num_actuated_dof=12,
                           num_actions=12, num_obs=70, num_privileged_obs=2, obs_scales=cfg.obs_scales,
                           reward_scales=fields(Cfg.reward_scales),
                           curriculum_thresholds=fields(Cfg.curriculum_thresholds))


def init_buffers(env, *names):
    """Run selected _init_buffers assignments and nested functions without a sim."""
    path = Path(robot.__file__)
    body = next(node for node in ast.walk(ast.parse(path.read_text()))
                if isinstance(node, ast.FunctionDef) and node.name == "_init_buffers")
    scope = dict(vars(robot), self=env)
    for node in ast.walk(body):
        match node:
            case ast.Assign(targets=[ast.Attribute(attr=name)]) if name in names:
                pass
            case ast.FunctionDef(name="eval_actuator_network") if "actuator_network" in names:
                scope["actuator_network"] = torch.jit.load(str(NET), map_location="cpu")
            case _:
                continue
        exec(compile(ast.Module([node], []), str(path), "exec"), scope)


def random_inputs(env):
    """Populate independent reference and candidate tensors in WTW body order."""
    n = env.num_envs
    rng = torch.Generator().manual_seed(105)

    def rand(*shape):
        return torch.rand(n, *shape, generator=rng)

    def normal(*shape):
        return torch.randn(n, *shape, generator=rng)

    angles = env.cfg.init_state.default_joint_angles
    default = torch.tensor([[angles[f"{leg}_{joint}_joint"] for leg in ("FR", "FL", "RR", "RL")
                             for joint in ("hip", "thigh", "calf")]])
    commands = rand(15)
    commands[:, 4] += 2
    forces = normal(17, 3)
    forces[::2, :13] = 0
    forces[0, -1] *= 500
    data = dict(
        base_lin_vel=normal(3), base_ang_vel=normal(3), base_pos=rand(3),
        base_quat=normalize(normal(4)), gravity_vec=normalize(normal(3)),
        projected_gravity=normalize(normal(3)), commands=commands,
        dof_pos=default + normal(12), dof_vel=normal(12), last_dof_vel=normal(12),
        torques=normal(12), actions=normal(12), last_actions=normal(12), last_last_actions=normal(12),
        joint_pos_target=normal(12), last_joint_pos_target=normal(12), last_last_joint_pos_target=normal(12),
        default_dof_pos=default, dof_pos_limits=torch.tensor([[-1., 1.]]).repeat(12, 1),
        contact_forces=forces, foot_positions=normal(4, 3) * 0.05, foot_velocities=normal(4, 3),
        prev_foot_velocities=normal(4, 3), feet_indices=torch.tensor([4, 8, 12, 16]),
        penalised_contact_indices=torch.tensor([2, 3, 6, 7, 10, 11, 14, 15]),
        last_contacts=rand(4) > 0.5, desired_contact_states=rand(4), foot_indices=rand(4),
        clock_inputs=normal(4), gait_indices=rand(), friction_coeffs=rand(4) * 3,
        restitutions=rand(4), motor_strengths=0.9 + rand(12) * 0.2, motor_offsets=normal(12) * 0.02,
        Kp_factors=rand(12) + 0.5, Kd_factors=rand(12) + 0.5, torque_limits=torch.full((12,), 33.5),
    )
    data["last_actions"][0] = 0
    data["last_last_actions"][1, ::2] = 0
    vars(env).update({k: v.clone() for k, v in data.items()})
    return data


WTW_RUN = WTW_ROOT / "runs/gait-conditioned-agility/pretrain-v0/train/025417.456545"


class RecordingLogger:
    """Capture ml_logger calls from the unmodified WTW runner."""

    prefix = "test"
    Sync = nullcontext

    def __init__(self):
        self.metrics = []
        self.summaries = []
        self.checkpoints = []
        self.records = []
        self.metric_prefix = None
        self.count = 0

    @contextmanager
    def Prefix(self, metrics):
        self.metric_prefix = metrics
        try:
            yield
        finally:
            self.metric_prefix = None

    def store_metrics(self, **values):
        self.metrics.append((self.metric_prefix, {k: float(v) for k, v in values.items()}))

    def every(self, freq, key, start_on):
        self.count += 1
        return (self.count - start_on) % freq == 0

    def log_metrics_summary(self, key_values):
        self.summaries.append(key_values)

    def torch_save(self, state, path):
        self.checkpoints.append((path, copy.deepcopy(state)))

    def save_pkl(self, obj, path, append):
        assert append
        self.records.append((path, copy.deepcopy(obj)))

    def start(self, *args):
        pass

    def since(self, key):
        return 0.0

    split = since
    duplicate = start
    job_running = start

    def upload_file(self, **kwargs):
        pass


@contextmanager
def learner(tiny=False):
    """Keep WTW's lazy runner imports isolated for the duration of a test."""
    # WTW assigns False to a torch class method. Restore it when leaving the reference scope.
    from unittest.mock import patch

    normal = torch.distributions.Normal
    with isolated_modules(), patch.object(normal, "set_default_validate_args", normal.set_default_validate_args):
        stub("params_proto", PrefixProto=Proto)
        logger = RecordingLogger()
        stub("ml_logger", logger=logger)
        package = import_module("go1_gym_learn.ppo_cse")
        ppo = import_module("go1_gym_learn.ppo_cse.ppo")
        ac = package.actor_critic.AC_Args
        if tiny:
            ac.actor_hidden_dims = [12, 8]
            ac.critic_hidden_dims = [11, 7]
            ac.adaptation_module_branch_hidden_dims = [9]
        yield SimpleNamespace(AC_Args=ac, PPO_Args=ppo.PPO_Args, RunnerArgs=package.RunnerArgs,
                              ActorCritic=package.ActorCritic, RolloutStorage=package.RolloutStorage,
                              PPO=ppo.PPO, Runner=package.Runner, logger=logger)
