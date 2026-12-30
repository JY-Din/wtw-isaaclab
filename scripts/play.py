"""Play one WTW policy and save velocity and joint traces. Use --viz kit for the GUI."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtw_isaaclab import ROBOT_NAMES
from wtw_isaaclab.eval.commands import ALIASES, GAITS, INDEX, standard_command
from wtw_isaaclab.eval.config import RELEASE, check_checkpoint_source, evaluation_cfg, run_robot
from wtw_isaaclab.eval.policy import load_jit_policy


def _video_writer(path: Path, fps: int, steps: int):
    """Stream RGB frames at the control rate (Hz) and publish only a complete MP4."""
    import os
    from contextlib import closing, contextmanager
    from tempfile import NamedTemporaryFile

    import imageio_ffmpeg

    @contextmanager
    def encode():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete_on_close=False) as tmp:
            tmp.close()
            with closing(imageio_ffmpeg.write_frames(
                tmp.name, (960, 540), fps=fps, codec="libx264", pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p", macro_block_size=1,
            )) as writer:
                writer.send(None)
                yield writer
            # write_frames waits for FFmpeg but doesn't check its final exit code.
            count, _ = imageio_ffmpeg.count_frames_and_secs(tmp.name)
            if count != steps:
                raise RuntimeError(f"FFmpeg encoded {count} frames, expected {steps}")
            # Atomic no-replace, even if another process claimed the name during playback.
            os.link(tmp.name, path)

    return encode()


def _video_env(robot, cfg, args):
    """Open the one-robot Play scene with a headless Kit camera and encoder."""
    from contextlib import contextmanager

    import gymnasium as gym
    from isaaclab_visualizers.kit import KitVisualizerCfg

    from wtw_isaaclab import task_id
    from wtw_isaaclab.config.scene import apply_scene_settings
    from wtw_isaaclab.learn.vec_env import WtwVecEnv

    # Mirror play_env here because scripts/evaluate.py is frozen.
    task = task_id(robot, play=True)
    cfg_env = gym.envs.registration.load_env_creator(gym.spec(task).kwargs["env_cfg_entry_point"])()
    apply_scene_settings(cfg_env, cfg, device=args.device, seed=1)
    cfg_env.sim.visualizer_cfgs = [KitVisualizerCfg(
        headless=True, origin_type="asset", origin_track_path="robot", origin_env_index=0,
        eye=(0., -2.5, 0.35), lookat=(0., 0., 0.), window_width=960, window_height=540,
    )]

    @contextmanager
    def recording():
        with gym.make(task, cfg=cfg_env) as wrapped:
            env = WtwVecEnv(wrapped.unwrapped)
            fps = round(1 / env.step_dt)
            with _video_writer(args.video_file, fps, args.steps) as writer:
                yield env, writer, fps

    return recording()


def _video_usd():
    """Load the USD modules for video and in-memory scene checks without starting Kit."""
    import pxr.Gf
    import pxr.Sdf
    import pxr.Usd
    import pxr.UsdGeom
    import pxr.UsdLux
    import pxr.UsdShade

    return pxr


def _check_video_physics(*roots) -> None:
    """Reject physics APIs or attributes anywhere in the new render-only subtrees."""
    from pxr import Usd

    for root in roots:
        for prim in Usd.PrimRange.AllPrims(root):
            schemas = prim.GetAppliedSchemas()
            # CPU USD can omit unregistered PhysX schemas from GetAppliedSchemas().
            authored = prim.GetMetadata("apiSchemas")
            if authored:
                schemas.extend(authored.GetAppliedItems())
            if any(name.startswith(("Physics", "Physx")) for name in schemas):
                raise RuntimeError(f"Physics schema on video prim {prim.GetPath()}")
            if any(attr.GetName().startswith(("physics:", "physx")) for attr in prim.GetAttributes()):
                raise RuntimeError(f"Physics attribute on video prim {prim.GetPath()}")


def _video_ground(stage):
    """Build a render-only checker and sun, returning a follow function for world x, y in m."""
    pxr = _video_usd()
    # Keep both roots outside the per-env RTX partitions (kit_visualizer.py:962-1003).
    ground_path = "/World/VideoGround"
    sun_path = "/World/VideoSun"
    for path in (ground_path, sun_path):
        if stage.GetPrimAtPath(path):
            raise RuntimeError(f"Video prim already exists at {path}")

    square_m = 0.5
    half_size_m = 15.0
    # Clear the 2 m visual without touching the collision plane (wtw_env.py:43-47).
    lift_m = 0.002
    half_cells = int(half_size_m / square_m)
    ground = pxr.UsdGeom.Xform.Define(stage, ground_path)
    translate = ground.AddTranslateOp(pxr.UsdGeom.XformOp.PrecisionDouble)
    translate.Set((0., 0., lift_m))
    pxr.UsdGeom.Scope.Define(stage, f"{ground_path}/Looks")
    palette = (("Light", (0.60, 0.60, 0.58)), ("Dark", (0.30, 0.32, 0.34)))
    for parity, (name, color) in enumerate(palette):
        points = []
        for i in range(-half_cells, half_cells):
            for j in range(-half_cells, half_cells):
                # Lower-left grid indices with even i + j are light. Wind CCW from +Z.
                if (i + j) % 2 != parity:
                    continue
                x, y = i * square_m, j * square_m
                points.extend([(x, y, 0.), (x + square_m, y, 0.),
                               (x + square_m, y + square_m, 0.), (x, y + square_m, 0.)])
        mesh = pxr.UsdGeom.Mesh.Define(stage, f"{ground_path}/{name}Squares")
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * (len(points) // 4))
        mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
        mesh.CreateSubdivisionSchemeAttr(pxr.UsdGeom.Tokens.none)
        mesh.CreateExtentAttr([(-half_size_m, -half_size_m, 0.), (half_size_m, half_size_m, 0.)])
        mesh.CreateDisplayColorPrimvar(pxr.UsdGeom.Tokens.constant).Set([color])

        material = pxr.UsdShade.Material.Define(stage, f"{ground_path}/Looks/{name}")
        shader = pxr.UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", pxr.Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("roughness", pxr.Sdf.ValueTypeNames.Float).Set(0.9)
        shader.CreateInput("metallic", pxr.Sdf.ValueTypeNames.Float).Set(0.)
        surface = shader.CreateOutput("surface", pxr.Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(surface)
        pxr.UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    sun = pxr.UsdLux.DistantLight.Define(stage, sun_path)
    sun.CreateIntensityAttr(3000.)
    sun.CreateAngleAttr(1.)
    sun.CreateColorAttr((1., 1., 1.))
    pxr.UsdLux.ShadowAPI.Apply(sun.GetPrim()).CreateShadowEnableAttr(True)
    # One world-fixed orient op aims the light's local -Z along the incoming rays.
    direction = pxr.Gf.Vec3d(0.5, 0.5, -1.).GetNormalized()
    rotation = pxr.Gf.Rotation(pxr.Gf.Vec3d(0., 0., -1.), direction)
    sun.AddOrientOp(pxr.UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
    _check_video_physics(ground.GetPrim(), sun.GetPrim())

    # Moving by two squares preserves the color of every world-space cell.
    period_m = 2 * square_m

    def follow(x: float, y: float) -> None:
        translate.Set((round(x / period_m) * period_m, round(y / period_m) * period_m, lift_m))

    return follow


def _video_camera(env):
    """Prepare the side view after reset, discarding up to 16 RTX warm-up renders."""
    from wtw_isaaclab.envs.math_utils import quat_apply_yaw

    sim = env.sim
    viz = next((v for v in sim.visualizers if v.cfg.visualizer_type == "kit"), None)
    if viz is None:
        raise RuntimeError("No Kit visualizer is active for --video")
    follow_ground = _video_ground(env.scene.stage)
    side = env.base_quat.new_tensor(viz.cfg.eye)

    def capture() -> np.ndarray:
        # base_pos is the tracked root's world position (wtw_env.py:175-178).
        follow_ground(*env.base_pos[0, :2].tolist())
        # Kit adds world-axis offsets to the root (kit_visualizer.py:1297-1307).
        # Reset yaw is random, so rotate the 2.5 m side offset with the base yaw.
        viz.cfg.eye = tuple(quat_apply_yaw(env.base_quat[0], side).tolist())
        # Match video_recorder.py:203-208,237. Kit pumps without physics (kit_visualizer.py:513-543).
        if not sim.is_rendering:
            sim.forward()
            if viz.supports_markers():
                sim.vis_marker_registry.dispatch_callbacks()
        frame = viz.render_rgb_array()
        if frame is None:
            raise RuntimeError("Kit render_rgb_array() returned None")
        if frame.shape != (540, 960, 3) or frame.dtype != np.uint8:
            raise RuntimeError(f"Expected a (540, 960, 3) uint8 frame, got {frame.shape} {frame.dtype}")
        # Kit can return a strided RGB slice of RGBA (kit_visualizer.py:344).
        return np.ascontiguousarray(frame)

    for warmup in range(1, 17):
        if capture().mean() >= 2.0:  # video_recorder.py:346-348
            return capture, warmup
    raise RuntimeError("Kit still returned black frames after 16 warm-up frames")


def save_traces(samples, dt, vx, headless, robot):
    """Plot forward velocity in m/s and joint angles in rad versus time in s."""
    if headless:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path("runs/go2/play") if robot == "go2" else Path("runs/play")
    folder = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    time_s = np.arange(1, len(samples) + 1) * dt
    target = np.full(len(samples), vx)
    np.savez(folder / "play.npz", time_s=time_s, measured_x_vels=samples[:, 0],
             target_x_vels=target, joint_positions=samples[:, 1:])
    fig, (velocity, joints) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    velocity.plot(time_s, samples[:, 0], label="Measured")
    velocity.plot(time_s, target, "k--", label="Desired")
    velocity.set(title="Forward linear velocity", ylabel="Velocity (m/s)")
    velocity.legend()
    joints.plot(time_s, samples[:, 1:])
    joints.set(title="Joint positions", xlabel="Time (s)", ylabel="Position (rad)")
    fig.savefig(folder / "play.png")
    plt.close(fig)
    print("Plot:", folder / "play.png", flush=True)


def main():
    """Play one fixed gait, starting from WTW's zero history."""
    from isaaclab.app import add_launcher_args

    from scripts.evaluate import play_env, simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, default=RELEASE,
                        help="Trusted run directory or converted reference (default is the Go1 release)")
    parser.add_argument("--robot", choices=tuple(ROBOT_NAMES))
    parser.add_argument("--steps", type=int, default=250)
    # The launcher's "video" key requires MoviePy (kit_launcher.py:541-551).
    parser.add_argument("--video", dest="video_file", type=Path, default=None, metavar="FILE.mp4",
                        help="Write an MP4 of the first env, 960x540, one frame per control step")
    commands = dict(vx=1.5, vy=0., wz=0., body_height=0., frequency=3., duration=0.5,
                    footswing=0.08, pitch=0., roll=0., stance_width=0.25)
    for name, default in commands.items():
        parser.add_argument("--" + name, type=float, default=default)
    parser.add_argument("--gait", choices=(*ALIASES, *GAITS), default="trot")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.video_file is not None:
        if args.video_file.suffix != ".mp4":
            parser.error("--video must end in .mp4")
        if args.video_file.is_symlink() or args.video_file.exists():
            parser.error(f"--video path already exists: {args.video_file}")
        if args.visualizer is not None:
            parser.error("--video cannot be combined with --viz/--visualizer")
        # simulation() scans only SimulationCfg, so it cannot auto-enable offscreen cameras
        # (sim_launcher.py:643-649, kit_launcher.py:514-517,651-655).
        args.enable_cameras = True
        # Request RTX spectator support before Kit starts (sim_launcher.py:266-281,638,
        # kit_launcher.py:741-747). The Play scene is built after launch.
        args.visualizer_intent = {"has_kit_visualizer": True}
    checkpoints = args.run_dir / "checkpoints"
    try:
        check_checkpoint_source(checkpoints)
        robot = args.robot or (run_robot(args.run_dir) if (args.run_dir / "run_info.json").exists() else "go1")
        cfg, _ = evaluation_cfg(args.run_dir, robot, 1, pretrained=not (args.run_dir / "wtw_cfg.yaml").exists())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    command = standard_command(args.gait, cfg=cfg, **{name: vars(args)[name] for name in commands})
    with simulation(args):
        if args.video_file is None:
            scene = play_env(robot, cfg, args.device)
        else:
            scene = _video_env(robot, cfg, args)
        with scene as playback, torch.inference_mode():
            if args.video_file is None:
                env = playback
            else:
                env, writer, fps = playback
            policy = load_jit_policy(checkpoints, env.device)
            samples = torch.empty(args.steps, 13, device=env.device)
            obs = env.reset()
            command = command.to(env.device)
            # WTW-QUIRK: interactive play leaves stance length and aux at their sampled values.
            end = INDEX["stance_length"]
            if args.video_file is not None:
                capture, warmup = _video_camera(env)
            for row in samples:
                actions = policy(obs)
                env.commands[:, :end].copy_(command[:end])
                obs, _, _, _ = env.step(actions)
                row[0] = env.base_lin_vel[0, 0]
                row[1:] = env.dof_pos[0]
                if args.video_file is not None:
                    writer.send(capture())
        save_traces(samples.cpu().numpy(), cfg.dt, args.vx, not args.visualizer, robot)
        if args.video_file is not None:
            print(f"Video: {args.video_file} ({args.steps} frames, {fps} fps, 960x540, {warmup} warm-up frames)",
                  flush=True)


if __name__ == "__main__":
    main()
