# S4c: audit fixes in the learner, training CLI and evaluation

TASK: Implement the accepted S4b audit findings B-01, A-01 = B-02, B-03, B-04, B-05, B-07, B-08, B-11, B-12, B-13, B-14 and B-16. Each finding's full write-up (evidence, WTW file:line, proposed fix) is in `docs/audits/2026-12-14_gpt-6.3-astra_A.md` and `..._B.md`. The verdicts, including where a fix is reduced, are in `docs/audits/2026-12-14_triage.md`. Read those three files first, plus `AGENTS.md`.

## CONTEXT
- Port of Walk-These-Ways (`third_party/walk-these-ways` @ `0e7236b`, read-only, the spec) to IsaacLab 3.0. Python 3.12, torch 2.11.
- `wtw_isaaclab/learn/vec_env.py`: `WtwVecEnv`, the adapter between our IsaacLab env and the PPO runner (WTW's `HistoryWrapper` role). `wtw_isaaclab/learn/runner.py`: WTW's runner. `scripts/train.py`: training CLI. `wtw_isaaclab/eval/*` and `scripts/evaluate.py`: the ACCEPTANCE §2 evaluation.
- Another Codex run (S4d) is changing `wtw_isaaclab/envs/*`, `wtw_isaaclab/assets/*`, `wtw_isaaclab/config/wtw_cfg.py`, `tools/gpu_bridge.py` and their tests at the same time. Stay inside the files listed under CONSTRAINTS.

## CHANGES
1. **B-01 (`# WTW-QUIRK:`).** In WTW the runner's `init_at_random_ep_len` assignment lands on the `gym.Wrapper` and never reaches the simulator (verified: `go1_gym_learn/ppo_cse/__init__.py:114–116`, gym 0.23.1 `Wrapper` has no `__setattr__`). Make `WtwVecEnv.episode_length_buf` behave the same way: assigning stores a wrapper-local tensor and leaves the env's live counters untouched, and reading returns the wrapper-local tensor once assigned, else the env's. The runner must still draw the random tensor, so RNG consumption is unchanged. This reverses the S3a write-through decision.
2. **A-01 = B-02 (`# WTW-QUIRK:`).** WTW publishes `extras["time_outs"]` only on steps where at least one env resets, and otherwise PPO sees the previous published mask (`legged_robot.py:158–161, 233–234, 1161`; `ppo.py:83–86`). In `WtwVecEnv.step`, reproduce this for the learner:
   - the key is absent until the first step with any reset (terminated or timed out);
   - from then on it holds a separate copy of the mask published at the most recent step that had a reset.
   
   Evaluation needs the live per-step mask. Expose it (for example as `extras["time_outs_live"]` or an adapter attribute; your choice, documented), and switch `eval/rollout.py` and `scripts/play.py`, if it uses timeouts, to it.
3. **B-03.** `scripts/train.py --resume <run>`: by default rebuild the config from the parent run's saved `wtw_cfg.yaml` (via `yaml.safe_load` + `apply_params`) and its robot from `run_info.json`. A `--robot` that differs from the parent's is an error. `--wtw_params` given together with `--resume` applies on top; print and record the changed keys in the new `run_info.json`.
4. **B-04.** Resuming from a numbered checkpoint `ac_weights_<n>.pt` uses the latest curriculum distribution record at or before iteration n. If none exists, warn and start from the env's initial curriculum. Keep the current behavior for a run directory, `_last` and WTW's unnumbered exports.
5. **B-05.** Store the exact cumulative timesteps and the iteration with each saved checkpoint, for example in a small JSON beside the weights. Restore them on resume. If missing (WTW exports, older runs), fall back to the current estimate and print that it is an estimate.
6. **B-07.** `eval/config.py::evaluation_cfg` forces `env.send_timeouts = True` and records it in the overrides it returns.
7. **B-08 (reduced).** `scripts/evaluate.py`: read each jit file's bytes once, then hash those bytes and load the module from them (`torch.jit.load(io.BytesIO(...))`), so the reported hashes identify exactly what was evaluated. No export manifest.
8. **B-11.** The acceptance metrics `r_vxy` and `r_wz` use σ = 0.25 as fixed by `docs/ACCEPTANCE_METRICS.md` §2, independent of the run's `tracking_sigma*`.
9. **B-12.** `Runner.load` resets both optimizers' state and the adaptive learning rate to their initial values, so loading into a used runner equals a freshly constructed resume.
10. **B-13.** Add a reasoned `# DEVIATION:` where WTW's `Normal.set_default_validate_args = False` is deliberately not reproduced.

## TESTS
- B-01: with WTW's real `HistoryWrapper` (load it with `isaacgym` stubbed, as `tests/unit/wtw_ref.py` does, but in your own test file) and our adapter around equivalent fakes, the same assignment leaves the underlying counters equal in both. Update `tests/unit/test_vec_env.py`'s write-through assertion, which encoded the old decision, and say so in your report.
- A-01 = B-02: the sequence timeout → step with no reset → a different env resets, checked against a direct transcription of WTW's publishing logic. Also check the PPO transition reward on the quiet step (γV is added again, as in WTW). Evaluation sees the live mask.
- B-03: CPU test that a saved run with gravity ±2 m/s² rebuilds as ±2 on resume, and that a robot mismatch errors.
- B-04, B-05, B-12: CPU tests as described in the audit (B-12: the next update after `load` is identical for a used runner and a fresh one on identical data).
- B-11: a config with a non-default `tracking_sigma` gives the same acceptance values as the default.
- B-14: golden PPO inputs whose old log-probs and old values fall outside both clip bands, with both advantage signs. Assert the clipped loss differs from the unclipped one before comparing with WTW.
- B-16: an independent fixture transcribed by hand from `docs/ACCEPTANCE_METRICS.md` §2 and §5: exact suite command vectors and the set of (suite, metric, operator, threshold). The test must fail if a threshold or operator in `eval/acceptance.py` changes.
- Run `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`. It must pass. Do NOT submit GPU jobs: a long training run occupies the GPU runner. Write or update sim tests (`tests/sim/test_train.py`, `test_eval.py`) where the change needs them, carefully, without running them; Claude runs them later.

## CONSTRAINTS
- Files you may change: `wtw_isaaclab/learn/{vec_env,runner,ppo,actor_critic,logger}.py`, `wtw_isaaclab/eval/*`, `scripts/{train,evaluate,play,eval_pretrained_wtw}.py`, `tests/unit/{test_vec_env,test_runner,test_ppo,test_eval,test_actor_critic}.py`, `tests/sim/{test_train,test_eval,test_released_policy}.py`, plus new test files under `tests/unit/` or `tests/sim/`. Do not touch `wtw_isaaclab/envs/*`, `wtw_isaaclab/assets/*`, `wtw_isaaclab/config/*`, `tests/unit/wtw_ref.py`, `tools/*` or docs.
- Follow AGENTS.md: mark reproduced quirks `# WTW-QUIRK:` with the WTW file:line, deviations `# DEVIATION:` with the reason; no `isaaclab`/`isaacsim` imports in `learn/` or unit tests; no new dependencies; Google docstrings; PEP 604.
- Keep existing behavior except where CHANGES says otherwise. Don't delete, skip or weaken tests except the write-through assertion named above.
- Don't commit, push, create branches or edit git config. Never modify `third_party/`.
- Do not stop to ask questions; make reasonable assumptions and note them in the report.

## DONE WHEN
- Every CHANGES item is implemented with the tests above, and the unit suite passes.

## REPORT BACK
Files changed; for each finding, what you did and which test covers it; the unit-test command and result; sim tests you wrote or changed but could not run; anything you were unsure about.
