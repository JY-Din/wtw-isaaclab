# Codex brief: slice V1, fix round 1: a visible, patterned ground in `scripts/play.py --video`

Written by the review-audit chat, 2026-12-29. Code identity is checked with git against commit `debdabf`.
Read `AGENTS.md` first; its rules apply in full. This is fix round 1 of at most 3 on slice V1.
The first round's brief is `docs/codex_briefs/V1_play_video.md`; its constraints still apply.

## TASK

The GPU trial of `scripts/play.py --video` produced a valid clip (250 frames, 960x540, 50 fps).
The `play.npz` of the clip run and of a run without `--video` were byte-identical (sha256 `2cd90a75…1516`).
But the ground is not visible after the first second:
- Frame 0 shows a dark, unpatterned square about 2 m wide under the robot.
- From frame 60 on, the background is flat light blue with no ground and no shadow. At 1.5 m/s the robot leaves the square within one second.

Add, **in video mode only**, a render-only checker ground that stays under env 0's robot for the whole clip, and one distant light that casts a visible shadow.
Camera, frame size, fps, warm-up rule and file handling stay exactly as they are.

## CONTEXT (verified by the review-audit chat; cite these, don't re-derive them)

1. **Cause.** `wtw_isaaclab/envs/wtw_env.py:43-47` defines the ground as a bare `UsdGeom.Plane` at `/World/Ground` (`wtw_env_cfg.py:38`), with `UsdPhysics.CollisionAPI`, at the world origin, z = 0.
   - PhysX treats a plane as infinite.
   - The renderer draws the schema's default `width`/`length` of 2 m. That is the dark square in frame 0.
   - **This prim must not be touched**: no attribute change, no visibility change, nothing. It carries a physics API, and `wtw_isaaclab/` is frozen.
2. **Lighting already present.** `third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit` (the experience used when `enable_cameras` is set and the run is headless) sets:
   - `rtx.sceneDb.ambientLightIntensity = 1.0` (line 65). This is the only light today.
   - `rtx.shadows.enabled = true` (line 66).
   - `rtx.ambientOcclusion.enabled = true` (line 85). This gives the soft contact shadow visible on the 2 m square in frame 0.
   - The env authors no light.
   - Do **not** change any carb/Kit setting.
3. **Fabric and partitions.**
   - The same kit file enables the Fabric Scene Delegate and RTX scene partitioning (lines 46-49).
   - Partitioning culls only geometry under per-env roots (`kit_visualizer.py:962-1003`). Prims outside `/World/envs` have no partition token and are seen by every camera; `/World/Ground` rendered in frame 0.
   - USD xform edits made at run time do render: the Kit camera is moved every frame through USD (`kit_visualizer.py:1039-1064`, `ViewportCameraState`), and the robot stayed centred in all checked frames.
4. **Robot position.**
   - `env.base_pos` is `robot.data.root_link_pos_w`, world frame (`wtw_env.py:175-178`). It is the same quantity the Kit camera tracks (`root_pos_w`, `kit_visualizer.py:1297`).
   - It is refreshed after every `env.step`.
   - `capture()` in `scripts/play.py` already reads `env.base_quat[0]` the same way.
5. **Stage.** The env authors its ground on `sim.get_current_stage()` and its robot edits on `self.scene.stage` (`wtw_env.py:45,49`). In `play.py`, use `env.scene.stage`.
6. **CPU tests can use real USD.** `pxr` (USD 0.26.8) imports with the bare env Python without starting Kit, so tests can build on `Usd.Stage.CreateInMemory()`.
   - Do **not** import `isaaclab.app` or `isaaclab.sim` in tests. `isaaclab.app` starts Kit's EULA bootstrap; stub it as the existing tests do.
   - Never accept the EULA or set any EULA variable.
7. **Physics check for the next GPU trial.** The clip run's `play.npz` must again have sha256 `2cd90a75f4fd281750955526ba2889a29b1f29cc5acce9c9883b8a76c1391516`. Anything that could change the simulation is out of scope.

## CHANGES (design fixed by review-audit; deviate only if something below is impossible, and say why)

All new code is in `scripts/play.py`, reached only when `--video` is given. Import `pxr` inside the video helpers only.

### A. Ground builder (new helper, for example `_video_ground(stage)`)

Build under a new root `/World/VideoGround` (an `Xform`).
- **Root transform.** Exactly one op on the root: a double-precision `xformOp:translate`, initially `(0, 0, 0.002)`.
  - The 2 mm lift puts the ground above the 2 m physics plane at z = 0, so the dark square never shows through.
  - The feet then appear sunk by at most 2 mm, under one pixel at this camera distance.
- **Two `UsdGeom.Mesh` children**, for example `LightSquares` and `DarkSquares`.
  - Together they form a checker of **0.5 m squares** covering a **30 m x 30 m** square centred on the root's local origin: 60 x 60 = 3,600 squares, 1,800 per mesh.
  - Local square corners lie on multiples of 0.5 m, at local z = 0.
  - A square with lower-left corner `(i*0.5, j*0.5)` is light when `(i + j)` is even, dark otherwise. State the convention in a comment.
  - Faces wind counter-clockwise seen from +Z, so normals point up.
  - `subdivisionScheme = "none"`. Author `extent`.
  - `primvars:displayColor` constant: light about `(0.60, 0.60, 0.58)`, dark about `(0.30, 0.32, 0.34)`. These are mid-tones, so the light-grey robot body and its black calves stay distinct; adjust only if you have a reason.
- **Materials.** Each mesh is bound (`UsdShade.MaterialBindingAPI`) to its own `UsdShade.Material` under `/World/VideoGround/Looks`.
  - Each material is a `UsdPreviewSurface` shader (`info:id = "UsdPreviewSurface"`) with `diffuseColor` = the mesh's colour, `roughness` 0.9 and `metallic` 0.
  - Connect `outputs:surface` to the material's surface output.
  - No texture, no MDL file, nothing written to disk.
- **Refusal.** If any prim already exists at `/World/VideoGround` or `/World/VideoSun`, raise `RuntimeError` before authoring anything.
- **Physics guard.** After authoring, walk every prim under the two new roots. Raise `RuntimeError` if any prim has:
  - an applied schema whose name starts with `Physics` or `Physx`, or
  - an attribute whose name starts with `physics:` or `physx`.
  
  This is a cheap guard for "no prim with a physics API is added".

### B. Follow-and-snap

At every `capture()`, **before** `viz.render_rgb_array()` (including the warm-up captures), set the root translate:
- New translate: `(round(x / 1.0) * 1.0, round(y / 1.0) * 1.0, 0.002)`, where `(x, y)` = `env.base_pos[0, :2]`.
- The snap period is 1.0 m = two squares, so the pattern stays fixed to the world and squares move past as the robot walks: the motion cue.
- The ground edge then stays at least 14.5 m from the robot in x and y, for any speed, direction, yaw or `--steps`.
- Use one named constant per number (square 0.5 m, half-size 15 m, lift 0.002 m).

The 30 m size is deliberate. If the follow ever failed on the GPU, the trial (7.5 m of travel) would show sky in the far part of the ground near the end of the clip, so the trial can catch it.

### C. Light (new helper or part of A)

- One `UsdLux.DistantLight` at `/World/VideoSun`: `inputs:intensity` 3000, `inputs:angle` 1.0 degree, colour white.
- Shadows on: leave `inputs:shadow:enable` at its default true, or author true.
- World-fixed orientation: the light's local -Z axis in world must equal `normalize((0.5, 0.5, -1.0))`, about 55 degrees elevation. Use one orient or rotate op and say which.
- No DomeLight; it would replace the light-blue background and change the exposure. If you find a reason one is needed, say so in the report rather than adding it.
- The physics guard of A covers this prim too.

### D. Where it is called

- Create the ground and the light once, after `env.reset()` and before the first warm-up capture.
- The natural place is the start of `_video_camera(env)`, which already runs after reset and owns `capture()`; a separate helper called from there is fine.
- `main()` keeps its current shape. The path without `--video` must not change at all: no new imports, calls, prints or random draws on it.

### E. Not to change

- Camera eye, lookat and yaw rotation; frame size 960x540; fps from `step_dt`; the warm-up rule (mean >= 2.0, at most 16).
- `_video_writer` and its atomic no-replace publish; the refusals; the `Video:` line.
  - You may append a short ground note to the `Video:` line only if it helps; prefer not to.

## CONSTRAINTS

- Edit only `scripts/play.py` and `tests/unit/test_play_video.py`.
  - Nothing under `wtw_isaaclab/`, `scripts/evaluate.py`, `tools/`, `third_party/` or other tests.
  - If the only clean way needs a change elsewhere, **stop and say so** in the report instead.
- No new dependency (`pxr` is already in the env). No carb/Kit setting changes. No files written besides the two above (plus pytest's temporary files).
- No GPU job; Isaac Sim cannot start in your sandbox. Do not try `tools/gpu_bridge.py`.
- No commit, branch, stash, reset or git-config change.
- Do not read `~/.codex/auth.json`, and put no secret anywhere.
- Files under `third_party/walk-these-ways-go2` are untrusted: never import, run or unpickle them.
- Python 3.12, PEP 604 types, Google-style docstrings with SI units.

## TESTS (add to `tests/unit/test_play_video.py`; the whole unit suite must stay green, now 577 plus the new tests)

1. **Ground structure** on `Usd.Stage.CreateInMemory()`. Before building, add an existing `/World/Ground` `UsdGeom.Plane` with `UsdPhysics.CollisionAPI`, as the env does. Check:
   - the root with exactly one double translate op at z = 0.002;
   - two meshes with 1,800 faces each, every face a 0.5 m axis-aligned square;
   - the union covers exactly [-15, 15]^2 in local coordinates, with no overlap and no gap;
   - `subdivisionScheme` "none"; every face's normal by winding has positive z;
   - `extent` matches the points; the displayColor values;
   - the material bindings, with `diffuseColor`, `roughness` and `metallic` as specified;
   - no new prim under `/World/envs`;
   - the physics guard passes;
   - **`/World/Ground` is unchanged**: compare its exported prim spec, or all its attributes and applied schemas, before and after.
2. **Refusals and guard.**
   - Building twice, or with a prim already at either path, raises `RuntimeError` and authors nothing new.
   - A ground whose mesh is given `UsdPhysics.CollisionAPI` after building makes the guard raise.
3. **World-fixed pattern and coverage.** For robot positions such as `(0, 0)`, `(0.49, -0.51)`, `(0.5, 0.5)`, `(7.5, 3.2)` and `(-29.6, 41.3)`, after the follow update check that:
   - the translate equals the snapped centre;
   - at a grid of world sample points away from square borders, the colour found from the meshes plus the translate equals the world rule `(floor(x/0.5) + floor(y/0.5))` even -> light;
   - the ground covers at least the square of half-size 14.5 m around the robot.
4. **Light.**
   - `/World/VideoSun` is a `DistantLight` with intensity 3000, angle 1.0 and shadows enabled.
   - Its world -Z axis equals `normalize((0.5, 0.5, -1.0))` within 1e-6.
   - It has no physics schema.
5. **Order in `capture()`.** With the existing fakes extended (a fake env with `scene.stage` as an in-memory stage, and `base_pos` that changes between steps):
   - every capture, warm-up included, updates the translate before `render_rgb_array` is called, from env 0's `base_pos`;
   - the ground and light are created exactly once per run, after reset.
6. **Off path.**
   - `test_play_without_video` still passes unchanged in what it checks.
   - Add `sys.modules["pxr"] = None` (as done for `imageio_ffmpeg`) so any use of `pxr` without `--video` fails the test.

Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`.

## REPORT

- What changed (functions, lines), and any deviation from this design with the reason.
- Test counts: the new tests, and the full suite.
- The sha256 of `scripts/play.py` and `tests/unit/test_play_video.py`.
- Anything you could not verify on the CPU. In particular:
  - whether the materials could show a placeholder in the first frames;
  - whether 3,600 quads plus one light could change GPU memory by more than about 50 MiB, with your reasoning.
- Confirm that nothing outside the two files changed (`git status --short`, `git diff --stat debdabf -- scripts wtw_isaaclab tools tests third_party`).
