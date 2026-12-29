TASK: Let the GPU job runner (`tools/gpu_bridge.py`) run more than one job at a time, admitted by measured free GPU memory, with per-job resource accounting. Also fix finding B8 of `docs/audits/2026-12-14_independent_review.md`: a client that gives up because the server stopped leaves its unclaimed request in the queue, where a restarted server would run it later.

CONTEXT:
- Repo: port of Walk-These-Ways to IsaacLab; read `AGENTS.md` first. `tools/gpu_bridge.py` is a stdlib-only file-queue runner: `serve` (outside the coding agent's sandbox) claims requests from `.sim/bridge/requests/` by renaming them into `.sim/bridge/running/`, runs each inside a bubblewrap jail that exposes the GPU, streams output to `.sim/bridge/results/<id>.log` and writes `.sim/bridge/results/<id>.json`; `run` (inside the sandbox) submits a request and tails the log; `status` reads the heartbeat file `server.json`. Read the whole file and its tests (`tests/unit/test_gpu_bridge.py`) before changing anything.
- The design and the measured budgets are in `docs/MIGRATION_PLAN.md` §7 (row R1) and §11: one RTX 5080 with 16.3 GB, shared with other projects' trainings that this runner does not control; a 4000-env training needs about 6.1 GB, a short Isaac Sim job about 3.5 GB.
- Today `Server.serve` runs one job at a time and blocks inside `Server.run_job`. Jobs left in `running/` by a dead server are failed at the next start (`cmd_serve`).
- **A server started from an older copy of this file is running right now with a 10-hour training job. Do not start, stop or signal any server, do not submit any job, and do not touch `.sim/`.** All tests must use temporary directories and fakes. After this change, a new client must still work against that old server (which ignores unknown request keys and writes only the result fields it writes today), and a new server must accept requests from old clients (no `gpu_mem_mib` key).
- Other agents are editing other files in this working tree at the same time. Change only the two files named under CONSTRAINTS.

CHANGES:

1. **Slots.** `serve --slots N` (default 1, so behavior is unchanged unless asked). The server loop no longer blocks on one job: each pass it reaps finished jobs (writing their results exactly as today), enforces each job's timeout (SIGTERM, 20 s grace, then kill, exit code 124), writes the heartbeat, samples resource use and tries to admit queued jobs while a slot is free. Stopping the server kills every running job, as today.

2. **Requests declare GPU memory.** `run --gpu-mem MIB` (default 4000, integer in [1, 64000]) is sent as request key `gpu_mem_mib`. `validate_request` accepts a missing key (default 4000) and rejects a malformed one. `Job` gains the field.

3. **Admission by measured memory.** Free GPU memory comes from `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits` (first GPU, MiB), behind a function that tests replace. A job may start only if `free - reserved - 1024 >= job.gpu_mem_mib`, where `reserved` is, summed over running jobs, the part of each job's declared need that its measured use has not reached yet (`max(0, declared - measured)`); this stops two jobs that are both still loading from being admitted into the same free memory. If free memory cannot be read, admit a job only when no other job of ours is running, and print one warning.

4. **Order.** Oldest request first. If the oldest cannot start for lack of memory, a later request may start ahead of it only if that later job is short (`timeout_s <= 3600`), fits by rule 3, and the blocked oldest request has waited less than 30 minutes since it was submitted. Put the decision in one pure function (queue, running jobs, free memory, time, slots in; the request to start, or none, out) so it can be unit-tested without processes.

5. **Per-job accounting.** While a job runs, sample about every 2 s: its GPU memory (sum of `used_memory` over the job's processes from `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`; the job's processes are the descendants of the jail process, found through `/proc`, since the jail's PID namespace does not change host PIDs), its resident memory (sum of `VmRSS` over the same processes) and its CPU time (utime + stime over the same processes). The result JSON keeps today's fields and adds `gpu_mem_declared_mib`, `gpu_mem_peak_mib`, `rss_peak_mib` and `cpu_mean_cores` (CPU seconds divided by wall seconds; None when not measurable). Sampling failures must never fail a job. Keep the readers behind small functions that tests replace.

6. **Heartbeat and status.** `server.json` keeps `current_job` (the oldest running job's id, or None) for old clients and adds `slots`, `gpu_free_mib` and `jobs` (for each running job: id, argv, start time, declared and measured GPU memory). `status` prints the slots, each running job with its memory and runtime, the number of queued requests with their declared needs, and free GPU memory. It must still work against an old server's `server.json`.

7. **B8.** In `cmd_run`, when the server's heartbeat stays stale and the client gives up (exit code 3), first try to unlink its own request from `requests/`. If that succeeds, say that the unclaimed job was withdrawn. If the request was already claimed, say that the job was claimed and that a restarted server will mark it failed, not rerun it. Never unlink anything else.

CONSTRAINTS:
- Change only `tools/gpu_bridge.py` and `tests/unit/test_gpu_bridge.py`.
- Standard library only; the file must keep running under any `python3` ≥ 3.10.
- Keep the jail (`jail_argv`), the accepted commands (`pytest ...`, `<script>.py ...` inside the project) and the file-queue protocol. With `--slots 1` and a readable GPU, a single job behaves as it does today.
- Do not weaken or remove an existing test.
- Don't commit, push, create branches or edit git config. Never modify `third_party/`. Don't edit files under `docs/`.

TESTS (`tests/unit/test_gpu_bridge.py`, CPU, seconds, temporary directories only):
- validation: `gpu_mem_mib` default, bounds, wrong type; a request without the key (old client) is accepted;
- admission function: fits / does not fit with the 1024 MiB margin; reservation (a running job that has claimed none of its 6500 MiB blocks a second 6500 MiB job on a 16,000 MiB card but not a 4000 MiB one, and stops blocking once its measured use reaches its need); slots limit; oldest first; backfill by a short job; no backfill by a long job; no backfill once the oldest has waited 30 minutes; unreadable free memory admits only when nothing is running;
- accounting: descendants found from a fake `/proc` reader; peak GPU memory, peak RSS and mean CPU from fake samples; a failing sampler leaves the fields None and the job's result intact;
- server loop with fake processes (no real jail): two jobs run at once with `--slots 2` and both results are written; a timeout in one does not disturb the other; stopping kills both;
- heartbeat contents with zero, one and two jobs; `status` output against a new and an old-style `server.json`;
- B8: with a stale heartbeat, an unclaimed request is unlinked and exit code 3 returned; a claimed request is left alone;
- compatibility: a request written by the new client validates under the old rules (extra key ignored), and the new client finishes correctly when the result JSON has only today's fields.
- Run: `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit/test_gpu_bridge.py -q`, then the whole unit suite `~/miniconda3/envs/wtw-isaaclab/bin/python -m pytest tests/unit -q`. If a test outside your two files fails, rerun once (other agents are editing those areas); if it still fails, report it and do not fix it.

DONE WHEN:
- The unit tests pass, with no real server, jail, GPU query or `.sim/` access in any test.
- `python3 tools/gpu_bridge.py serve --help`, `run --help` and `status` (against the running old server; read-only) work.

REPORT BACK: files changed; commands run with results; how you find a job's processes and what happens when `nvidia-smi` is missing; any behavior that differs from today with `--slots 1`; anything skipped or uncertain.
