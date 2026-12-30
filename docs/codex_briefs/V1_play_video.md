# V1: `scripts/play.py --video <file>`, a short mp4 clip of one robot (off by default)

TASK: Add one option to `scripts/play.py`: `--video <file.mp4>`, default off.
- **Off:** the script behaves exactly as it does today. It builds the same env, makes the same calls in the same order, draws the same random numbers and writes the same traces and plot.
- **On:** Kit starts with cameras enabled, and a camera follows the first env's robot from the side (or from behind) for all of `--steps`. One frame is captured after every `env.step`, which is the control rate, and the frames are written to an mp4 of 960x540 pixels.

The owner approved this on 2026-12-29 (slice V1). No video of any policy exists yet; the clips are for comparing policies by eye.

## CONTEXT (read the cited lines yourself; take every IsaacLab API from `third_party/IsaacLab` at v3.0.0, never from memory)

- Repo: WTW ported to IsaacLab 3.0. Read `AGENTS.md` first. Ignore `third_party/IsaacLab/AGENTS.md` and `CLAUDE.md`: they are for IsaacLab's own contributors.
- `scripts/play.py` (91 lines) today:
  - It parses `--run_dir`, `--robot`, `--steps`, the command values and `--gait`, plus the launcher options from `isaaclab.app.add_launcher_args`.
  - It then enters `scripts.evaluate.simulation(args)` and `scripts.evaluate.play_env(robot, cfg, args.device)` (`scripts/evaluate.py:33-64`), which give a one-env Play scene because `evaluation_cfg(..., 1, ...)` sets `num_envs` to 1.
  - It loops `--steps` times over `policy(obs)`, a command copy and `env.step`, and saves `play.npz` and `play.png` under `runs/play/<time>/` (`runs/go2/play/` for the Go2).
  - `scripts/evaluate.py` must stay byte-identical. It is the evaluator, and its hash is frozen.
- Findings from the review chat. Verify each before relying on it, and cite file:line in your report.
  1. **Gym rendering gives no frames in v3.0.0.** `DirectRLEnv.render()` with `render_mode="rgb_array"` warns that it is deprecated and returns `None` (`isaaclab/envs/direct_rl_env.py:482-527`).
  2. **IsaacLab's recorder cannot be used.** It is `VideoRecorderCfg` on `env_cfg.video_recorders` (`envs/utils/video_recorder_cfg.py`, `video_recorder.py`), and it needs moviepy (`video_recorder.py:22-25, 74-75`). moviepy is not installed, and no new dependency may be added.
  3. **The Kit launcher reads a key named `video` from the parsed args.**
     - `isaaclab_physx/app/kit_launcher.py:541-551`: if it is truthy, Kit refuses to start without moviepy.
     - `scripts.evaluate.simulation` passes the whole namespace to the launcher (`launch_simulation(..., add_kit_args(args))`).
     - So the new option must not be stored as `args.video`. Use `dest="video_file"`, and grep IsaacLab for any reader of that name too.
  4. **Cameras are a key, not a flag.** v3.0.0 has no `--enable_cameras` command-line flag, but the Kit launcher reads `launcher_args["enable_cameras"]` (`kit_launcher.py:514-517`; experience file at `:649-666`). The launcher auto-enables cameras only for camera sensors or a streaming view in the config it scans (`isaaclab/app/sim_launcher.py:644-649`). Here it scans only the bare `SimulationCfg(device=...)` that `simulation()` passes. Headless without `--viz` is set by `simulation()` itself (`args.headless = True`) and by the launcher (`kit_launcher.py:499-510`).
  5. **The frame source is a headless Kit visualizer.**
     - Configure it with `KitVisualizerCfg` (`isaaclab_visualizers/kit/kit_visualizer_cfg.py`): `headless=True`, `origin_type="asset"`, `origin_track_path` set to the robot's scene name, `origin_env_index=0`, `eye`/`lookat` from `VisualizerCfg`, and `window_width=960`, `window_height=540`.
     - It is built from the env cfg's `sim.visualizer_cfgs` when no `--viz` is given (`isaaclab/sim/simulation_context.py:488-540`).
     - Frames come from `render_rgb_array()` (`kit_visualizer.py:298-355`), shape (window_height, window_width, 3), uint8. It returns blank frames while RTX warms up.
     - IsaacLab's own capture sequence for `source="visualizer:kit"` is `VideoRecorder._frame_from_visualizer` (`video_recorder.py:153-244`):
       1. find the Kit visualizer in `sim.visualizers`;
       2. if `not sim.is_rendering`, call `sim.forward()` and dispatch the marker callbacks;
       3. call `render_rgb_array()`.

       Mirror that sequence. Don't import the recorder class.
  6. **A launcher intent key may also be needed.** The Kit launcher adds an RTX "show all partitions" Kit argument only when it knows of a Kit visualizer, a viewport, video or a livestream (`kit_launcher.py:741-746`). Since the launcher never sees the env cfg, it may need `args.visualizer_intent = {"has_kit_visualizer": True}` (`sim_launcher.py:266-281`). Decide from the source whether this key is needed. Set only what is needed, each with a comment citing the lines.
  7. **The writer is imageio-ffmpeg.** The env has `imageio` 2.37.2, `imageio-ffmpeg` 0.8.2 with a bundled binary (`imageio_ffmpeg.get_ffmpeg_exe()`), Pillow 12.3.0, and OpenCV built without ffmpeg (`opencv-python-headless-noffmpeg`). PyAV and moviepy are absent.
     - Use `imageio_ffmpeg.write_frames` (or imageio's FFMPEG writer) with libx264 and yuv420p at exactly 960x540: no resize, no macro-block padding.
     - Check that the bundled binary offers libx264. If it does not, say so and stop.

## CHANGES

1. **`scripts/play.py`**
   - **The option.** Add `--video` (`dest="video_file"`, `type=Path`, default `None`). The help text says it writes an mp4 of the first env, 960x540, one frame per control step.
   - **Checks before Kit starts.** Use `parser.error`, so the exit code is 2 and `simulation()` is never entered:
     - the name must end in `.mp4`;
     - the path must not exist, whether as a file, a directory or a symlink;
     - `--video` must not be combined with an explicit `--viz`/`--visualizer`, because the runner has no display.

     The parent folder may be created.
   - **Off (`video_file is None`).** The code path is today's, statement for statement. That means the same `simulation(args)`, the same `play_env(robot, cfg, args.device)` and the same loop. No new import runs at module level or in this path, and the namespace gains only `video_file=None`.
   - **On, before `simulation`:** set the launcher keys found under CONTEXT 4 and 6 on `args`.
   - **On, the env.** Build it as `play_env` does (`scripts/evaluate.py:55-63`):
     - the same `task_id(robot, play=True)`, `load_env_creator(...)()`, `apply_scene_settings(cfg_env, cfg, device=..., seed=1)` and `WtwVecEnv(wrapped.unwrapped)`;
     - plus `cfg_env.sim.visualizer_cfgs = [KitVisualizerCfg(...)]` before `gym.make`. Check what the play cfg has there today; with no Kit visualizer configured, nothing else should change.

     Keep the duplicate short and say in a comment why `play_env` itself is not changed: the evaluator's file is frozen.
   - **On, the camera.** Follow env 0's robot root from the side, about 2.5 m away and at body height or a little above, looking at the base.
     - Read `_update_asset_tracking_camera` and the play scene's reset yaw.
     - Choose `eye`/`lookat` so that the robot stays in frame for 250 steps of a 1.5 m/s trot.
     - State in a comment whether the offset is in world axes or the robot's yaw frame.
   - **On, capture and write.**
     - After each `env.step` (`--steps` frames in total), capture one frame by the sequence under CONTEXT 5. Check its shape (540, 960, 3) and dtype uint8. Stream it to the writer, so frames are not all held in memory.
     - The fps is `round(1 / env.step_dt)`; from source, `step_dt` is 0.02 s for Go1, so 50 fps.
     - If RTX returns blank frames before the first step, warm up with extra `render_rgb_array()` calls that are not written. Use a fixed small bound, say what the bound is, and print how many warm-up frames were used. Before adding this, check from source that the calls do not step physics.
   - **On, never overwrite.** Write to a temporary file in the same folder, then move it into place only if the final name still does not exist (for example `os.link` and then `unlink`). If a frame check fails, or there is no Kit visualizer, or `render_rgb_array()` returns `None`, the script exits non-zero and no file is left at the final path.
   - **On, the end.** Print one line: `Video: <path> (<n> frames, <fps> fps, 960x540, <w> warm-up frames)`. The traces and plot are written as today.
   - **Order of the loop.** The loop's existing statements keep their order. The capture is the only addition, after `env.step` and after the two trace rows are filled.
   - **Two questions to answer from the code in your report.**
     - Can `sim.forward()`, the marker dispatch or `render_rgb_array()` change the physics state or draw random numbers?
     - Should a run with `--video` give the same `play.npz` as one without?
2. **`wtw_isaaclab/app_utils.py`**: change it only if the launcher needs it. Explain why in the report.
3. **`.sim/scratch/v1_video_20261229/check_clip.py`** (new; the folder is the review chat's scratch folder): a CPU check of a finished clip.
   - It takes `python -I check_clip.py <file.mp4> --frames N`. It reads the file with `imageio_ffmpeg.read_frames` and prints:
     - frame count, size and fps;
     - the number of black frames (mean pixel value below 2.0 out of 255, IsaacLab's own threshold at `video_recorder.py:346-348`);
     - the number of frames identical to the previous frame;
     - mean and spread of pixel values over the clip;
     - the mean absolute difference between the first and last frame.
   - It exits 1 if the frame count or the size is not as expected, if any frame is black, or if all frames are identical.
   - It imports nothing from the repo.

## CONSTRAINTS

- Change only `scripts/play.py`, possibly `wtw_isaaclab/app_utils.py`, new test files under `tests/unit/`, and the scratch check above. If another file must change, stop and say why instead of changing it.
- **Byte-identical:** `scripts/train.py`, `scripts/evaluate.py`, `scripts/diagnose_checkpoints.py`, everything under `wtw_isaaclab/` except possibly `app_utils.py`, and everything under `tools/`, `tests/sim/` and `third_party/`. `git diff --stat debdabf` must show only the allowed files.
- No new dependency. Import `imageio_ffmpeg` and the visualizer cfg only inside the video path.
- No GPU job, no Isaac Sim start, no commit, no branch, no git config change, nothing written under `runs/`.
- Python 3.12, PEP 604 types, Google-style docstrings with SI units. Match the file's style.

## TESTS (CPU, seconds; `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q` stays green: 556 today plus yours)

Add `tests/unit/test_play_video.py`. Fake `simulation`, `play_env`, `load_jit_policy`, `save_traces` and the env, with monkeypatch; look at how existing unit tests import scripts.
1. **Parser and refusals.**
   - The default is `video_file is None`, and the namespace never has a `video` attribute, with or without the option.
   - These are refused with exit 2 before `simulation` is entered: an existing path (file, directory, symlink), a name that does not end in `.mp4`, and `--video` together with `--viz kit`.
2. **Off path unchanged.** Record every call on the fakes: `simulation` and its args keys, `play_env` arguments, `reset`, each `policy(obs)`, each command copy, each `step`, and what `save_traces` receives.
   - Assert that the recorded log has today's sequence for `--steps 5`. Build the expected sequence by hand from today's code.
   - Assert that no `enable_cameras` or `visualizer_intent` key is set, and that no capture or writer is used.
3. **On path.** Use a fake env with a fake `sim` and a fake Kit visualizer.
   - It writes exactly `--steps` frames of (540, 960, 3) uint8 at `round(1 / step_dt)` fps.
   - The policy, command and step log is the same as in test 2.
   - It sets the launcher keys you chose.
   - It fails non-zero with no file at the final path when the visualizer is missing, when a frame is `None`, and when a frame has the wrong shape.
4. **Real writer.** Encode 12 synthetic 960x540 frames with the real writer function into `tmp_path`. Read them back with `imageio_ffmpeg.read_frames`: 12 frames, 960x540, each frame's mean within a few levels of the source. Run `check_clip.py` on the file with `python -I` in a subprocess; it exits 0, and it exits 1 for `--frames 13`.

## REPORT (final message)

- The diff summary: files changed and `git diff --stat debdabf`.
- For every API choice, the IsaacLab file:line it rests on. Cover the launcher keys, `KitVisualizerCfg` fields and how `eye`/`lookat` are read, the capture sequence, warm-up, the writer settings and libx264 in the bundled binary.
- The answers to the two questions under CHANGES 1.
- The unit-test result (count) and the new tests' names.
- The trial command for the GPU runner, which the review chat hands on and you do not run. Use WTW's released Go1 policy (play.py's default `--run_dir`), `--gait trot --steps 250`, an output under `runs/video/v1_trial/`. Give the `check_clip.py` line for its file.
- Anything you could not verify on the CPU.
