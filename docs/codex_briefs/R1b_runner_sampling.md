TASK: Fix two problems in the GPU runner's resource sampling, found in review of slice R1: a failed `nvidia-smi` query can start a job with no memory check, and the server polls `nvidia-smi` and rewrites its heartbeat far more often than it needs to.

CONTEXT:
- Repo: port of Walk-These-Ways to IsaacLab. Read `AGENTS.md` first; its rules apply (no new dependencies, never touch `third_party/`, no git commits/branches).
- `tools/gpu_bridge.py` is a file-queue job runner. `serve` runs outside the sandbox and starts jobs in a bwrap jail; `run` is the client. Slice R1 (already in the working tree, uncommitted) added `--slots`, `--gpu-mem`, memory-aware admission (`choose_job`), per-job accounting (`RunningJob.sample`) and the heartbeat fields `slots`, `gpu_free_mib`, `jobs`. Read the whole file before changing it.
- The GPU is shared with other projects' training jobs that this runner must never disturb. The admission rule is: start a job only when `free - reserved - GPU_MARGIN_MIB >= declared`.
- Today's server loop (`Server.serve`), every `POLL_S` = 0.5 s: reap, list pending requests, sample running jobs when `SAMPLE_PERIOD_S` = 2 s has passed, call `_refresh_free_memory()` when there are pending requests *or* a sample is due, admit, then write the heartbeat.
- **A long training job is running on an older server process. Do not start, stop or signal any server, do not submit jobs, and do not read or write anything under `.sim/`.** Work with unit tests only.

PROBLEMS:
1. `_refresh_free_memory` stores None when the query fails for any reason, and `choose_job` treats None as "cannot measure: run one job at a time", returning the oldest job when nothing of ours is running. `_nvidia_smi` has a 1 s timeout. So one slow `nvidia-smi` call on a busy GPU, which is when memory is tight, starts a job without any memory check.
2. An idle server (nothing running, nothing queued) runs `nvidia-smi` every 2 s forever and rewrites `server.json` every 0.5 s. With a request waiting for memory, it runs `nvidia-smi` every 0.5 s for as long as the wait lasts, which can be hours behind a training run.

CHANGES (only `tools/gpu_bridge.py` and `tests/unit/test_gpu_bridge.py`):
1. Tell "there is no `nvidia-smi` on this machine" apart from "the query failed".
   - No executable (`FileNotFoundError` from the subprocess call, or `shutil.which` finds none): keep today's behaviour. Warn once, admit one job at a time without a memory check, measurements stay None.
   - Any other failure (timeout, nonzero exit, unparsable output): the reading is unknown. Publish `gpu_free_mib: null` in the heartbeat and admit **nothing** on that pass; try again at the next due sample. Print one warning per streak of failures (not one per pass, and not only once per server lifetime), so a later streak is visible too.
   - Keep `choose_job` pure. The server decides whether to call `_admit`; `choose_job(free_mib=None)` keeps its current meaning for the no-executable case.
2. Raise the `nvidia-smi` timeout from 1 s to 3 s.
3. Sampling cadence. One sample is: the process table and per-PID GPU use (only when jobs are running) plus free GPU memory.
   - While any job is running or any request is pending: at most one sample per `SAMPLE_PERIOD_S` (2 s). A request that arrives after an idle period must still be admitted on a reading no older than `SAMPLE_PERIOD_S`, so sample on the first pass that sees it if the last sample is older than that.
   - While idle: at most one free-memory reading per 30 s (new constant, for `status`), no process-table scan.
   - Several admissions in one pass keep relying on reservations, as now.
4. Heartbeat cadence: write `server.json` on the pass in which a job starts or finishes, and otherwise at most once per `SAMPLE_PERIOD_S`. `HEARTBEAT_STALE_S` stays 15 s.

CONSTRAINTS:
- Do not change `jail_argv`, `validate_request`, `python_argv`, the request, result or heartbeat formats, the CLI, or the client (`cmd_run`, `cmd_status`).
- Do not weaken or remove an existing test. If a test encodes the old cadence, change only the cadence it expects and say so in your report.
- Python 3.10-compatible syntax (the client runs under the system `python3`).
- No new dependencies. Don't commit, push or create branches. Don't edit files under `docs/`.

TESTS (fake clock and fake samplers, as the existing tests do):
- With nothing running, a failed free-memory query (timeout) admits nothing; the next successful sample admits the job. The warning is printed once for the streak and again for a second streak after a success.
- With no `nvidia-smi` executable, one job at a time is still admitted, with a single warning.
- A request blocked on memory for 20 s of fake time causes at most 11 free-memory queries.
- An idle server for 120 s of fake time makes at most 5 free-memory queries, no process-table scan, and at most 61 heartbeat writes.
- A request arriving after a long idle period is admitted on a reading taken in that same pass.
- The heartbeat is written on the pass a job starts and on the pass it finishes.
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit/test_gpu_bridge.py -q`, then `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`. Both must pass. Another agent is editing other files in this repo at the same time; if a failure is outside `test_gpu_bridge.py`, report it and do not touch those files.

DONE WHEN:
- A failed query can no longer start a job, and the cadence limits above hold in tests.
- All unit tests pass.

REPORT BACK: what you changed, the commands you ran with results, any existing test whose expectation you changed and why, and anything skipped or uncertain.
