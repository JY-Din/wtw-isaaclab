"""CPU checks for play.py's optional headless camera and MP4 writer."""

import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from scripts import evaluate, play
from wtw_isaaclab.config.wtw_cfg import go1_cfg
from wtw_isaaclab.learn.vec_env import WtwVecEnv

CHECK_CLIP = Path(__file__).resolve().parents[2] / ".sim/scratch/v1_video_20261229/check_clip.py"
COMMAND = torch.tensor([1.5, 0., 0., 0., 3., .5, 0., 0., .5, .08, 0., 0., .25]).tolist()
LIGHT = (0.60, 0.60, 0.58)
DARK = (0.30, 0.32, 0.34)


@pytest.fixture(scope="module")
def usd():
    # Keep USD imports at the script's video boundary (test_no_sim_imports).
    return play._video_usd()


@pytest.fixture
def stage(usd):
    return usd.Usd.Stage.CreateInMemory()


class FakeEnv:
    device = "cpu"
    step_dt = 0.02

    def __init__(self):
        self.log = []
        self.wtw = go1_cfg()
        self.wtw.env.num_envs = 1
        self.commands = self
        self.base_quat = torch.tensor([[0., 0., 0., 1.]])
        # A nonzero reset position and a decoy row distinguish tracking env 0.
        self.base_pos = torch.tensor([[1.25, -2.25, .34], [80., 90., .34]])
        self.index = 0
        self.sim = SimpleNamespace(
            visualizers=[], is_rendering=False, forward=lambda: self.log.append("forward"),
            vis_marker_registry=SimpleNamespace(dispatch_callbacks=lambda: self.log.append("markers")),
        )

    def __getitem__(self, key):
        assert key == (slice(None), slice(None, 13))
        return self

    def copy_(self, command):
        self.log.append(("copy", command.tolist()))

    def obs(self):
        return dict(policy=self.index, critic=None, history=None)

    def reset(self):
        self.log.append("reset")
        return self.obs(), {}

    def step(self, action):
        self.log.append(("step", action))
        self.index += 1
        self.base_pos[0, 0] += 1.
        self.base_pos[0, 1] -= 2.
        # Turn 90 degrees after reset to exercise the world-axis camera offset.
        self.base_quat = torch.tensor([[0., 0., 1., 1.]]) / 2**0.5
        return self.obs(), 0., torch.tensor([False]), torch.tensor([False]), {}

    @property
    def base_lin_vel(self):
        self.log.append("velocity")
        return torch.tensor([[self.index, 0., 0.]])

    @property
    def dof_pos(self):
        self.log.append("joints")
        return torch.arange(12)[None, :] + 10 * self.index


@pytest.fixture
def playback(monkeypatch):
    env = FakeEnv()

    def add_launcher_args(parser):
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--visualizer", "--viz", type=lambda v: [] if v == "none" else [v])

    @contextmanager
    def simulation(args):
        env.log.append(("simulation", vars(args).copy()))
        yield
        env.log.append("shutdown")

    @contextmanager
    def play_env(robot, cfg, device):
        env.log.append(("play_env", robot, cfg, device))
        yield WtwVecEnv(env)
        env.log.append("close")

    def load_policy(checkpoints, device):
        env.log.append(("load", checkpoints, device))

        def policy(obs):
            assert torch.is_inference_mode_enabled()
            env.log.append(("policy", obs["obs"]))
            return obs["obs"] + 10

        return policy

    def save_traces(samples, dt, vx, headless, robot):
        env.log.append(("save", samples.tolist(), dt, vx, headless, robot))

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(add_launcher_args=add_launcher_args))
    monkeypatch.setattr(evaluate, "simulation", simulation)
    monkeypatch.setattr(evaluate, "play_env", play_env)
    monkeypatch.setattr(play, "evaluation_cfg", lambda *args, **kwargs: (env.wtw, {}))
    monkeypatch.setattr(play, "load_jit_policy", load_policy)
    monkeypatch.setattr(play, "save_traces", save_traces)
    monkeypatch.setattr(sys, "argv", ["play.py", "--steps", "5"])
    return env


@pytest.mark.parametrize("case", ["file", "directory", "symlink", "dangling", "extension", "--viz", "--visualizer"])
def test_video_refused_before_launch(playback, tmp_path, capsys, case):
    path = tmp_path / ("clip.mov" if case == "extension" else "clip.mp4")
    if case == "file":
        path.touch()
    elif case == "directory":
        path.mkdir()
    elif case in ("symlink", "dangling"):
        path.symlink_to(tmp_path if case == "symlink" else tmp_path / "missing")
    elif case.startswith("--"):
        sys.argv.extend([case, "kit" if case == "--viz" else "none"])
    sys.argv.extend(["--video", str(path)])
    with pytest.raises(SystemExit) as exc:
        play.main()
    assert exc.value.code == 2 and not playback.log
    assert "--video" in capsys.readouterr().err.splitlines()[-1]


def _expected_log(env, path=None):
    # Original play.py, five default trot steps. Only the two launcher keys,
    # scene construction and frame calls differ for recording.
    args = dict(run_dir=play.RELEASE, robot=None, steps=5, video_file=path, gait="trot", device="cpu",
                visualizer=None, vx=1.5, vy=0., wz=0., body_height=0., frequency=3., duration=.5,
                footswing=.08, pitch=0., roll=0., stance_width=.25)
    if path is not None:
        args.update(enable_cameras=True, visualizer_intent={"has_kit_visualizer": True})
    log = [("simulation", args), ("play_env" if path is None else "make", "go1", env.wtw, "cpu"),
           ("load", play.RELEASE / "checkpoints", "cpu"), "reset"]
    if path is not None:
        log.extend(["forward", "markers", ("render", 0)] * 3)
    rows = []
    for i in range(5):
        log.extend([("policy", i), ("copy", COMMAND), ("step", i + 10), "velocity", "joints"])
        rows.append([i + 1, *range(10 * (i + 1), 10 * (i + 1) + 12)])
        if path is not None:
            log.extend(["forward", "markers", ("render", i + 1), ("write", i + 21)])
    return [*log, "close", ("save", rows, env.wtw.dt, 1.5, True, "go1"), "shutdown"]


def test_play_without_video(playback, monkeypatch):
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    monkeypatch.setitem(sys.modules, "isaaclab_visualizers.kit", None)
    monkeypatch.setitem(sys.modules, "pxr", None)
    monkeypatch.setattr(play, "_video_camera", lambda *_: pytest.fail("Unexpected camera"))
    monkeypatch.setattr(play, "_video_writer", lambda *_: pytest.fail("Unexpected writer"))
    play.main()
    assert playback.log == _expected_log(playback)


def _faces(mesh):
    points = np.asarray(mesh.GetPointsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    assert np.all((0 <= indices) & (indices < len(points)))
    return points[indices.reshape(1800, 4)]


def test_video_ground_structure(usd, stage):
    plane = usd.UsdGeom.Plane.Define(stage, "/World/Ground").GetPrim()
    assert plane.ApplyAPI("PhysicsCollisionAPI")
    assert "PhysicsCollisionAPI" in plane.GetAppliedSchemas()
    layer = stage.GetRootLayer()
    before = layer.GetPrimAtPath("/World/Ground").GetAsText()
    follow = play._video_ground(stage)
    assert layer.GetPrimAtPath("/World/Ground").GetAsText() == before
    assert not stage.GetPrimAtPath("/World/envs")

    ground = usd.UsdGeom.Xform.Get(stage, "/World/VideoGround")
    translate, = ground.GetOrderedXformOps()
    assert translate.GetOpName() == "xformOp:translate"
    assert translate.GetPrecision() == usd.UsdGeom.XformOp.PrecisionDouble
    assert tuple(translate.Get()) == (0., 0., .002)
    play._check_video_physics(ground.GetPrim(), stage.GetPrimAtPath("/World/VideoSun"))

    meshes = [usd.UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(usd.UsdGeom.Mesh)]
    assert len(meshes) == 2
    cells = set()
    materials = set()
    for mesh in meshes:
        assert mesh.GetPrim().GetParent() == ground.GetPrim()
        assert not mesh.GetOrderedXformOps()
        assert mesh.GetSubdivisionSchemeAttr().Get() == "none"
        assert list(mesh.GetFaceVertexCountsAttr().Get()) == [4] * 1800
        points = np.asarray(mesh.GetPointsAttr().Get())
        assert np.all(points[:, 2] == 0.)
        np.testing.assert_array_equal(mesh.GetExtentAttr().Get(), [points.min(axis=0), points.max(axis=0)])
        faces = _faces(mesh)
        edges = np.roll(faces, -1, axis=1) - faces
        assert np.all(np.sort(np.abs(edges), axis=2) == [0., 0., .5])
        normals = np.cross(edges, np.roll(edges, -1, axis=1))
        assert np.all(normals[:, :, 2] > 0.)
        cells.update(map(tuple, faces[:, :, :2].min(axis=1)))

        color = {"LightSquares": LIGHT, "DarkSquares": DARK}[mesh.GetPrim().GetName()]
        display = mesh.GetDisplayColorPrimvar()
        assert display.GetInterpolation() == "constant"
        np.testing.assert_allclose(display.Get(), [color])
        assert mesh.GetPrim().HasAPI(usd.UsdShade.MaterialBindingAPI)
        material, _ = usd.UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        assert material.GetPath().GetParentPath() == "/World/VideoGround/Looks"
        materials.add(material.GetPath())
        shader, output, kind = material.ComputeSurfaceSource()
        assert output == "surface" and kind == usd.UsdShade.AttributeType.Output
        assert shader.GetIdAttr().Get() == "UsdPreviewSurface"
        np.testing.assert_allclose(shader.GetInput("diffuseColor").Get(), color)
        assert shader.GetInput("roughness").Get() == pytest.approx(.9)
        assert shader.GetInput("metallic").Get() == 0.

    assert len(materials) == 2
    # 3,600 faces and 3,600 distinct half-metre cells exclude gaps and overlaps.
    assert cells == {(i / 2, j / 2) for i in range(-30, 30) for j in range(-30, 30)}
    follow(7.5, 3.2)
    assert layer.GetPrimAtPath("/World/Ground").GetAsText() == before


@pytest.mark.parametrize("existing", ["/World/VideoGround", "/World/VideoSun", "both"])
def test_video_ground_refuses_existing_prims(stage, existing):
    if existing == "both":
        play._video_ground(stage)
    else:
        stage.DefinePrim(existing, "Scope")
    before = stage.GetRootLayer().ExportToString()
    with pytest.raises(RuntimeError, match="already exists"):
        play._video_ground(stage)
    assert stage.GetRootLayer().ExportToString() == before


@pytest.mark.parametrize("violation", [
    "PhysicsCollisionAPI", "PhysxCollisionAPI", "physics:test", "physxLight:test",
])
def test_video_physics_guard(usd, stage, violation):
    play._video_ground(stage)
    ground = stage.GetPrimAtPath("/World/VideoGround")
    sun = stage.GetPrimAtPath("/World/VideoSun")
    if violation == "PhysicsCollisionAPI":
        assert ground.GetChild("LightSquares").ApplyAPI(violation)
    elif violation == "PhysxCollisionAPI":
        ground.GetChild("DarkSquares").AddAppliedSchema(violation)
    else:
        prim = sun if violation.startswith("physx") else ground.GetChild("Looks").GetChild("Light")
        prim.CreateAttribute(violation, usd.Sdf.ValueTypeNames.Bool).Set(True)
    with pytest.raises(RuntimeError, match="Physics"):
        play._check_video_physics(ground, sun)


@pytest.mark.parametrize("x,y", [(0., 0.), (.49, -.51), (.5, .5), (7.5, 3.2), (-29.6, 41.3)])
def test_video_ground_world_pattern(usd, stage, x, y):
    follow = play._video_ground(stage)
    follow(x, y)
    center = stage.GetAttributeAtPath("/World/VideoGround.xformOp:translate").Get()
    assert tuple(center) == (round(x), round(y), .002)
    for name in ("LightSquares", "DarkSquares"):
        mesh = usd.UsdGeom.Mesh.Get(stage, f"/World/VideoGround/{name}")
        world = _faces(mesh)[:, :, :2] + np.asarray(center)[:2]
        assert np.all(world.min(axis=(0, 1)) <= np.array([x, y]) - 14.5)
        assert np.all(world.max(axis=(0, 1)) >= np.array([x, y]) + 14.5)
        # Sample all cell centers, safely inside the faces even at negative coordinates.
        even = np.floor(world.mean(axis=1) / .5).sum(axis=1) % 2 == 0
        expected = np.where(even[:, None], LIGHT, DARK)
        color = mesh.GetDisplayColorAttr().Get()[0]
        np.testing.assert_allclose(np.broadcast_to(color, expected.shape), expected)


def test_video_sun(usd, stage):
    follow = play._video_ground(stage)
    follow(-29.6, 41.3)
    sun = usd.UsdLux.DistantLight.Get(stage, "/World/VideoSun")
    assert [p for p in stage.Traverse() if p.HasAPI(usd.UsdLux.LightAPI)] == [sun.GetPrim()]
    assert sun.GetIntensityAttr().Get() == 3000.
    assert sun.GetAngleAttr().Get() == 1.
    assert tuple(sun.GetColorAttr().Get()) == (1., 1., 1.)
    assert usd.UsdLux.ShadowAPI(sun).GetShadowEnableAttr().Get() is True
    orient, = sun.GetOrderedXformOps()
    assert orient.GetOpName() == "xformOp:orient"
    transform = sun.ComputeLocalToWorldTransform(usd.Usd.TimeCode.Default())
    direction = transform.TransformDir(usd.Gf.Vec3d(0., 0., -1.))
    np.testing.assert_allclose(direction, np.array([.5, .5, -1.]) / np.sqrt(1.5), atol=1e-6, rtol=0.)
    assert not any(name.startswith(("Physics", "Physx")) for name in sun.GetPrim().GetAppliedSchemas())


@pytest.fixture
def recording(playback, tmp_path, monkeypatch, stage):
    env = playback
    env.scene = SimpleNamespace(stage=stage)
    path = tmp_path / "nested" / "clip.mp4"
    sys.argv.extend(["--video", str(path)])
    env.problem = None
    env.renders = 0

    def render():
        env.log.append(("render", env.index))
        env.renders += 1
        translate = stage.GetAttributeAtPath("/World/VideoGround.xformOp:translate")
        assert tuple(translate.Get()) == (1 + env.index, -2 - 2 * env.index, .002)
        assert stage.GetPrimAtPath("/World/VideoSun")
        expected = (2.5, 0., .35) if env.index else (0., -2.5, .35)
        assert camera.eye == pytest.approx(expected, abs=1e-6)
        if env.index == 2:
            if env.problem == "none":
                return None
            if env.problem == "shape":
                return np.empty((960, 540, 3), dtype=np.uint8)
            if env.problem == "dtype":
                return np.empty((540, 960, 3), dtype=np.float32)
        value = 0 if env.renders <= 2 or env.problem == "black" else env.index + 20
        return np.full((540, 960, 4), value, dtype=np.uint8)[:, :, :3]

    def load(creator):
        assert creator == "wtw_isaaclab.envs.go1_env_cfg:Go1PlayEnvCfg"
        return lambda: SimpleNamespace(scene=SimpleNamespace(), sim=SimpleNamespace(visualizer_cfgs=[]))

    camera = SimpleNamespace(visualizer_type="kit")

    def kit_cfg(**kwargs):
        vars(camera).update(kwargs)
        return camera

    @contextmanager
    def make(task, cfg):
        assert task == "WTW-Go1-Play-v0" and cfg.seed == 1 and cfg.scene.num_envs == 1
        assert cfg.sim.visualizer_cfgs == [camera]
        assert camera.headless and camera.origin_type == "asset" and camera.origin_env_index == 0
        assert camera.origin_track_path == "robot" and camera.lookat == (0., 0., 0.)
        assert (camera.window_width, camera.window_height) == (960, 540)
        env.log.append(("make", "go1", cfg.wtw, cfg.sim.device))
        if env.problem != "missing":
            env.sim.visualizers.append(SimpleNamespace(
                cfg=camera, render_rgb_array=render, supports_markers=lambda: True,
            ))
        yield SimpleNamespace(unwrapped=env)
        env.log.append("close")

    def write_frames(name, size, **options):
        assert Path(name).parent == path.parent and not path.exists()
        assert size == (960, 540) and options == dict(fps=round(1 / env.step_dt), codec="libx264",
                                                    pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1)
        try:
            while True:
                frame = yield
                assert frame.shape == (540, 960, 3) and frame.dtype == np.uint8 and frame.flags.c_contiguous
                env.log.append(("write", int(frame[0, 0, 0])))
        finally:
            Path(name).write_bytes(b"encoded")

    def count_frames(name):
        assert Path(name).read_bytes() == b"encoded"
        count = sum(event[0] == "write" for event in env.log)
        return count - int(env.problem == "truncated"), 0.

    monkeypatch.setitem(sys.modules, "isaaclab_visualizers.kit", SimpleNamespace(KitVisualizerCfg=kit_cfg))
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", SimpleNamespace(
        write_frames=write_frames, count_frames_and_secs=count_frames,
    ))
    monkeypatch.setattr(gym.envs.registration, "load_env_creator", load)
    monkeypatch.setattr(gym, "make", make)
    return path


@pytest.mark.parametrize("period,fps", [(.02, 50), (.015, 67)])
def test_play_with_video(playback, recording, capsys, period, fps):
    playback.step_dt = period
    play.main()
    assert playback.log == _expected_log(playback, recording)
    assert recording.read_bytes() == b"encoded" and list(recording.parent.iterdir()) == [recording]
    assert capsys.readouterr().out == f"Video: {recording} (5 frames, {fps} fps, 960x540, 3 warm-up frames)\n"


def test_video_ground_capture_order(playback, recording, monkeypatch):
    build = play._video_ground
    created_after = []
    updates = []

    def observe_build(stage):
        created_after.append(playback.log[-1])
        follow = build(stage)

        def observe_follow(x, y):
            updates.append((playback.renders, playback.index, x, y))
            follow(x, y)

        return observe_follow

    monkeypatch.setattr(play, "_video_ground", observe_build)
    play.main()
    assert created_after == ["reset"]
    # Before each render, including all three warm-ups at the same position.
    assert updates == [(n, i, 1.25 + i, -2.25 - 2 * i) for n, i in enumerate([0, 0, 0, 1, 2, 3, 4, 5])]


@pytest.mark.parametrize("rendering,expected", [(True, []), (False, ["forward"])])
def test_video_sync_without_markers(playback, rendering, expected, stage):
    playback.scene = SimpleNamespace(stage=stage)
    playback.sim.is_rendering = rendering
    cfg = SimpleNamespace(visualizer_type="kit", eye=(0., -2.5, .35))
    frame = np.full((540, 960, 3), 2, dtype=np.uint8)
    playback.sim.visualizers.append(SimpleNamespace(
        cfg=cfg, supports_markers=lambda: False, render_rgb_array=lambda: frame,
    ))
    capture, warmup = play._video_camera(playback)
    assert warmup == 1 and playback.log == expected
    np.testing.assert_array_equal(capture(), frame)
    assert playback.log == expected * 2


@pytest.mark.parametrize("problem,message", [
    ("missing", "No Kit visualizer"), ("none", "returned None"), ("shape", "960, 540, 3"),
    ("dtype", "float32"), ("black", "16 warm-up frames"), ("truncated", "4 frames, expected 5"),
])
def test_video_capture_failure(playback, recording, problem, message):
    playback.problem = problem
    with pytest.raises(RuntimeError, match=message):
        play.main()
    assert not recording.exists() and not list(recording.parent.glob("*"))
    if problem == "black":
        assert playback.renders == 16 and playback.index == 0
    elif problem == "truncated":
        assert playback.index == 5


def test_video_never_replaces_racing_file(recording):
    with pytest.raises(FileExistsError):
        with play._video_writer(recording, 50, 1) as writer:
            writer.send(np.zeros((540, 960, 3), dtype=np.uint8))
            recording.write_bytes(b"other")
    assert recording.read_bytes() == b"other" and list(recording.parent.iterdir()) == [recording]


@pytest.fixture(scope="module")
def real_clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    levels = list(range(20, 241, 20))
    with play._video_writer(path, 50, len(levels)) as writer:
        for level in levels:
            writer.send(np.full((540, 960, 3), level, dtype=np.uint8))
    return path, levels


def test_real_video_writer(real_clip):
    import imageio_ffmpeg

    path, levels = real_clip
    frames = imageio_ffmpeg.read_frames(path)
    meta = next(frames)
    assert meta["size"] == (960, 540) and meta["fps"] == 50
    assert meta["codec"] == "h264" and meta["pix_fmt"].startswith("yuv420p")
    means = [np.frombuffer(frame, dtype=np.uint8).mean() for frame in frames]
    assert len(means) == 12 and means == pytest.approx(levels, abs=3)


@pytest.mark.skipif(not CHECK_CLIP.is_file(), reason="The local review checker is under Git-ignored .sim/")
def test_check_clip(real_clip):
    path, _ = real_clip
    for count, status in [(12, 0), (13, 1)]:
        result = subprocess.run([sys.executable, "-I", CHECK_CLIP, path, "--frames", str(count)],
                                capture_output=True, text=True)
        assert result.returncode == status, result.stderr
        assert "frames=12 size=960x540 fps=50" in result.stdout
        assert "black=0 identical_to_previous=0" in result.stdout
        assert "pixel_mean=" in result.stdout and "pixel_std=" in result.stdout
        assert "first_last_mean_absolute_difference=" in result.stdout
