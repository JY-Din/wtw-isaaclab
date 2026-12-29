#!/usr/bin/env python3
"""GPU job bridge: lets a sandboxed coding agent run GPU commands (Isaac Sim tests, smoke runs).

Why this exists: Codex runs its shell commands inside a bubblewrap sandbox that replaces /dev
with a minimal copy, so the NVIDIA device nodes are missing and Isaac Sim cannot start there.
Codex can still write files inside the project folder, so the bridge uses a folder as a job queue:

* ``serve`` runs *outside* Codex's sandbox (started by Claude or by you). It picks up job requests
  from ``.sim/bridge/requests/`` as slots and GPU memory permit (one slot by default), streams each
  job's output to a log file, and writes the exit code and resource usage back.
* ``run`` is the client. Codex calls it from inside its sandbox; it submits a job, prints the log
  as it grows, and exits with the job's exit code, so it behaves like running the command locally.

Each job runs inside its own bubblewrap jail that *does* expose the GPU:

* the whole host filesystem is mounted read-only;
* the project folder is writable, except ``.git/`` and ``third_party/``, which stay read-only;
* Isaac Sim's own ``kit/cache``, ``kit/data`` and ``kit/logs`` folders inside the conda env are writable
  (the pip build keeps its caches and settings there);
* ``HOME`` points at ``.sim/home/``, so Isaac Sim, warp, and CUDA caches are kept in the project
  folder instead of the real home directory;
* ``/tmp`` is private, and there is no network access unless the server is started with
  ``--allow-net``.

Only two kinds of command are accepted: ``pytest ...`` and ``<path>.py ...``, where the script lives
inside the project folder (not under ``third_party/`` or ``.git/``). Both run with the conda env's
Python via ``conda run``, so the env's activation scripts and env vars apply.

Examples:
    python3 tools/gpu_bridge.py serve --env wtw-isaaclab
    python3 tools/gpu_bridge.py run -- pytest tests/sim -m sim -q
    python3 tools/gpu_bridge.py run --timeout 900 -- scripts/smoke_test.py --robot go1 --num_envs 64
    python3 tools/gpu_bridge.py status

The file uses only the Python standard library so it runs with any ``python3`` (3.10+).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, TypeVar
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_DIR = ROOT / ".sim" / "bridge"
REQUESTS = BRIDGE_DIR / "requests"
RUNNING = BRIDGE_DIR / "running"
RESULTS = BRIDGE_DIR / "results"
SERVER_FILE = BRIDGE_DIR / "server.json"
LOCK_FILE = BRIDGE_DIR / "server.lock"
JAIL_HOME = ROOT / ".sim" / "home"

SAMPLE_PERIOD_S = 2.0
IDLE_SAMPLE_PERIOD_S = 30.0
HEARTBEAT_STALE_S = 15.0
POLL_S = 0.5
DEFAULT_TIMEOUT_S = 1800
MAX_TIMEOUT_S = 14 * 3600  # S5 full training runs take ~8 h
TERMINATE_GRACE_S = 20
DEFAULT_GPU_MEM_MIB = 4000
GPU_MARGIN_MIB = 1024
BACKFILL_WINDOW_S = 30 * 60
SHORT_JOB_S = 3600
READ_ONLY_SUBDIRS = (".git", "third_party")


class RequestError(ValueError):
    """Raised when a job request is malformed or not allowed."""


@dataclass(frozen=True)
class Job:
    """A validated job request.

    Attributes:
        job_id: Unique id; also the stem of the request, log, and result files.
        argv: The command as submitted (``pytest ...`` or ``<script>.py ...``).
        timeout_s: Wall-clock limit for the job, in seconds.
        gpu_mem_mib: Declared GPU memory requirement in MiB.
    """

    job_id: str
    argv: tuple[str, ...]
    timeout_s: int
    gpu_mem_mib: int = DEFAULT_GPU_MEM_MIB


# ----------------------------------------------------------------------------------------------
# Validation and command construction (pure functions; unit-tested in tests/unit).
# ----------------------------------------------------------------------------------------------


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _declared_mib(data: dict) -> int:
    mib = data.get("gpu_mem_mib", DEFAULT_GPU_MEM_MIB)
    if type(mib) is not int or not 1 <= mib <= 64000:
        raise RequestError("request 'gpu_mem_mib' must be an integer in [1, 64000]")
    return mib


def validate_request(data: object, root: Path = ROOT, max_timeout_s: int = MAX_TIMEOUT_S) -> Job:
    """Check a decoded request and turn it into a :class:`Job`.

    Args:
        data: Decoded JSON with id, argv and optional timeout_s and gpu_mem_mib.
        root: Project root; scripts must resolve inside it.
        max_timeout_s: Largest timeout the server accepts, in seconds.

    Returns:
        The validated job.

    Raises:
        RequestError: If the request is malformed or the command is not allowed.
    """
    if not isinstance(data, dict):
        raise RequestError("request must be a JSON object")
    job_id = data.get("id")
    if not isinstance(job_id, str) or not job_id or not all(c.isalnum() or c in "-_" for c in job_id):
        raise RequestError("request 'id' must be a non-empty string of letters, digits, '-' or '_'")
    argv = data.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
        raise RequestError("request 'argv' must be a non-empty list of strings")
    timeout_s = data.get("timeout_s", DEFAULT_TIMEOUT_S)
    if not isinstance(timeout_s, int) or isinstance(timeout_s, bool) or not 1 <= timeout_s <= max_timeout_s:
        raise RequestError(f"request 'timeout_s' must be an integer in [1, {max_timeout_s}]")
    gpu_mem_mib = _declared_mib(data)

    program = argv[0]
    if program != "pytest":
        if not program.endswith(".py"):
            raise RequestError(f"command must be 'pytest ...' or '<script>.py ...', got {program!r}")
        script = (root / program).resolve()
        root_resolved = root.resolve()
        if not _inside(script, root_resolved):
            raise RequestError(f"script {program!r} is outside the project folder")
        for sub in READ_ONLY_SUBDIRS:
            if _inside(script, root_resolved / sub):
                raise RequestError(f"script {program!r} is under {sub}/, which jobs may not run")
        if not script.is_file():
            raise RequestError(f"script {program!r} does not exist")
    return Job(job_id=job_id, argv=tuple(argv), timeout_s=timeout_s, gpu_mem_mib=gpu_mem_mib)


def choose_job(
    queue: list[tuple[Job, float]],
    running: list[tuple[Job, int | None]],
    free_mib: int | None,
    now: float,
    slots: int,
) -> Job | None:
    """Select a job without claiming it.

    Args:
        queue: Jobs paired with submission times (request mtimes, Unix seconds).
        running: Jobs paired with the latest measured GPU use in MiB, if known.
        free_mib: Free memory on the GPU in MiB, or None if nvidia-smi is absent.
        now: Current Unix time in seconds.
        slots: Maximum number of simultaneous jobs.
    """
    if not queue or len(running) >= slots:
        return None
    ordered = sorted(queue, key=lambda item: item[1])
    oldest, submitted = ordered[0]
    if free_mib is None:
        return None if running else oldest

    # Free memory already excludes current allocations. Reserve only what's still loading.
    reserved = sum(max(0, job.gpu_mem_mib - (used or 0)) for job, used in running)
    available = free_mib - reserved - GPU_MARGIN_MIB
    if oldest.gpu_mem_mib <= available:
        return oldest
    if now - submitted < BACKFILL_WINDOW_S:
        for job, _ in ordered[1:]:
            if job.timeout_s <= SHORT_JOB_S and job.gpu_mem_mib <= available:
                return job
    return None


def python_argv(job: Job) -> list[str]:
    """Map a job's argv to the Python command line run inside the conda env."""
    if job.argv[0] == "pytest":
        return ["python", "-m", "pytest", *job.argv[1:]]
    return ["python", *job.argv]


def jail_argv(
    inner: list[str],
    root: Path,
    home: Path,
    allow_net: bool = False,
    bwrap: str = "bwrap",
    extra_writable: tuple[Path, ...] = (),
) -> list[str]:
    """Wrap a command in a bubblewrap jail that exposes the GPU but little else.

    Args:
        inner: The command to run inside the jail.
        root: Project root, mounted writable (minus ``.git/`` and ``third_party/``).
        home: Directory used as ``HOME`` inside the jail; must be inside ``root``.
        allow_net: Keep the host network namespace if True.
        bwrap: The bubblewrap executable.
        extra_writable: Directories outside ``root`` that jobs may write (for example Isaac Sim's
            ``kit/cache``, ``kit/data`` and ``kit/logs`` inside the conda env).

    Returns:
        The full argv to execute.
    """
    cmd = [
        bwrap,
        "--ro-bind", "/", "/",
        "--dev-bind", "/dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--bind", str(root), str(root),
    ]
    for sub in READ_ONLY_SUBDIRS:
        path = root / sub
        if path.exists():
            cmd += ["--ro-bind", str(path), str(path)]
    for path in extra_writable:
        cmd += ["--bind", str(path), str(path)]
    cmd += [
        "--setenv", "HOME", str(home),
        "--setenv", "PYTHONUNBUFFERED", "1",
        "--setenv", "WTW_GPU_BRIDGE", "1",
        "--unshare-pid",
        "--die-with-parent",
        "--new-session",
        "--chdir", str(root),
    ]
    if not allow_net:
        cmd.append("--unshare-net")
    return [*cmd, "--", *inner]


# ----------------------------------------------------------------------------------------------
# Host resource sampling
# ----------------------------------------------------------------------------------------------


def _nvidia_smi(query: str) -> list[str]:
    """Bound each query so a stalled driver cannot hold up the server indefinitely."""
    return subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        stderr=subprocess.DEVNULL, text=True, timeout=3,
    ).splitlines()


def gpu_free_mib() -> int:
    """Read free memory on the first GPU in MiB."""
    return int(_nvidia_smi("--query-gpu=memory.free")[0])


def gpu_usage_mib() -> dict[int, int]:
    """Read GPU memory in MiB by host PID."""
    usage: dict[int, int] = {}
    for row in _nvidia_smi("--query-compute-apps=pid,used_memory"):
        pid, used = map(int, row.split(","))
        usage[pid] = usage.get(pid, 0) + used
    return usage


@dataclass(frozen=True)
class ProcStat:
    """Host process parent, start time in clock ticks since boot, and CPU time in seconds."""

    ppid: int
    start_ticks: int
    cpu_s: float


def read_processes(proc: Path = Path("/proc")) -> dict[int, ProcStat]:
    """Read one host process table for all jails, skipping processes that disappear."""
    ticks_per_s = os.sysconf("SC_CLK_TCK")
    processes = {}
    for path in proc.glob("[0-9]*/stat"):
        try:
            # comm (field 2) may contain spaces and parentheses. The tail starts at field 3.
            tail = path.read_text(errors="replace").rsplit(")", 1)[1].split()
            cpu_s = (int(tail[11]) + int(tail[12])) / ticks_per_s
            processes[int(path.parent.name)] = ProcStat(int(tail[1]), int(tail[19]), cpu_s)
        except (OSError, ValueError, IndexError):
            continue
    return processes


def descendants(pid: int, processes: dict[int, ProcStat]) -> set[int]:
    """Find the jail's descendants by following host parent links across PID namespaces."""
    children: dict[int, list[int]] = {}
    for child, stat in processes.items():
        children.setdefault(stat.ppid, []).append(child)
    found = {pid}
    todo = [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found - {pid}


def rss_mib(pids: set[int], proc: Path = Path("/proc")) -> float | None:
    """Sum available resident set sizes in MiB (Linux reports VmRSS in KiB)."""
    sizes = []
    for pid in pids:
        try:
            for line in (proc / str(pid) / "status").read_text(errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    sizes.append(int(line.split()[1]))
                    break
        except (OSError, ValueError, IndexError):
            continue
    return sum(sizes) / 1024 if sizes else None


T = TypeVar("T")


def _try_sample(reader: Callable[[], T]) -> T | None:
    """Keep failed measurements independent of each other and of job execution."""
    try:
        return reader()
    except Exception:
        return None


@dataclass
class RunningJob:
    """A live jail, its independent timeout, and its resource usage so far."""

    job: Job
    proc: subprocess.Popen
    started: float  # Unix seconds for status
    start_mono: float  # monotonic seconds for elapsed time
    term_sent: float | None = None
    gpu_mem_measured_mib: int | None = None
    gpu_mem_peak_mib: int | None = None
    rss_peak_mib: float | None = None
    cpu_seconds: dict[tuple[int, int], float] = field(default_factory=dict)

    def sample(self, processes: dict[int, ProcStat], gpu: dict[int, int] | None) -> None:
        """Update peaks and cumulative CPU time from a shared snapshot."""
        pids = descendants(self.proc.pid, processes)
        self.gpu_mem_measured_mib = None
        if not pids:
            return
        if gpu is not None:
            self.gpu_mem_measured_mib = sum(gpu.get(pid, 0) for pid in pids)
            self.gpu_mem_peak_mib = max(self.gpu_mem_peak_mib or 0, self.gpu_mem_measured_mib)
        rss = _try_sample(lambda: rss_mib(pids))
        if rss is not None:
            self.rss_peak_mib = max(self.rss_peak_mib or 0, rss)
        # Counters are cumulative. Keep the last reading even after a child exits,
        # and distinguish later processes that reuse its PID.
        for pid in pids:
            stat = processes[pid]
            self.cpu_seconds[pid, stat.start_ticks] = stat.cpu_s


# ----------------------------------------------------------------------------------------------
# Server
# ----------------------------------------------------------------------------------------------


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def _read_declaration(path: Path) -> int | None:
    """Read just the memory declaration for status and failed requests."""
    try:
        data = json.loads(path.read_text())
        return _declared_mib(data) if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write_failure(job_id: str, message: str) -> None:
    """Record a job that was rejected or lost, so a waiting client sees it at once."""
    (RESULTS / f"{job_id}.log").write_text(f"[gpu-bridge] rejected: {message}\n")
    _write_json_atomic(
        RESULTS / f"{job_id}.json",
        {
            "id": job_id,
            "exit_code": 2,
            "duration_s": 0.0,
            "timed_out": False,
            "error": message,
            "gpu_mem_declared_mib": _read_declaration(RUNNING / f"{job_id}.json"),
            "gpu_mem_peak_mib": None,
            "rss_peak_mib": None,
            "cpu_mean_cores": None,
        },
    )


def kit_writable_dirs(conda: str, env: str) -> tuple[Path, ...]:
    """Find the folders Isaac Sim (pip build) writes inside the conda env.

    The pip build of Isaac Sim keeps its caches, settings, and logs in ``isaacsim/kit/{cache,data,logs}``
    inside the env's site-packages, not in ``HOME``. Jobs need write access there.

    Args:
        conda: Path to the conda executable (``<conda root>/bin/conda``).
        env: Name of the conda env.

    Returns:
        The existing folders, possibly empty.
    """
    conda_root = Path(conda).resolve().parents[1]
    prefix = conda_root if env == "base" else conda_root / "envs" / env
    found: list[Path] = []
    # Resolve and de-duplicate: conda envs ship a lib/python3.1 -> python3.12 symlink.
    for kit in sorted({k.resolve() for k in prefix.glob("lib/python3*/site-packages/isaacsim/kit")}):
        for name in ("cache", "data", "logs"):
            (kit / name).mkdir(exist_ok=True)
            found.append(kit / name)
    return tuple(found)


def _find_conda() -> str:
    for candidate in (os.environ.get("CONDA_EXE"), shutil.which("conda"), str(Path.home() / "miniconda3/bin/conda")):
        if candidate and Path(candidate).is_file():
            return candidate
    raise SystemExit("gpu_bridge: cannot find the conda executable; pass --conda")


def _claim(request: Path) -> bool:
    """Atomically compete with the client's withdrawal of an unclaimed request."""
    try:
        os.replace(request, RUNNING / request.name)
    except FileNotFoundError:
        return False
    return True


def _pending_jobs(max_timeout_s: int) -> list[tuple[Job, float]]:
    """Leave waiting jobs in requests/ so clients can still withdraw them."""
    pending = []
    for path in REQUESTS.glob("*.json"):
        try:
            submitted = path.stat().st_mtime
            job = validate_request(json.loads(path.read_text()), ROOT, max_timeout_s)
            if job.job_id != path.stem:
                raise RequestError("request id does not match its file name")
        except FileNotFoundError:
            continue
        except (ValueError, OSError) as exc:
            if _claim(path):
                _write_failure(path.stem, str(exc))
                (RUNNING / path.name).unlink(missing_ok=True)
                print(f"[gpu-bridge] rejected {path.stem}: {exc}", flush=True)
            continue
        pending.append((job, submitted))
    return pending


class Server:
    """Poll independent GPU jails and fill available slots from the file queue."""

    def __init__(self, env: str, conda: str, allow_net: bool, max_timeout_s: int, slots: int = 1) -> None:
        self.env = env
        self.conda = conda
        self.allow_net = allow_net
        self.extra_writable = kit_writable_dirs(conda, env)
        self.max_timeout_s = max_timeout_s
        self.slots = slots
        self.started = time.time()
        self.running: list[RunningJob] = []  # Start order, including jobs in the SIGTERM grace period.
        self.stopping = False
        self.gpu_free_mib: int | None = None
        self._warned_missing_smi = False
        self._free_query_failed = False
        self._last_sample = -float("inf")
        self._last_heartbeat = -float("inf")

    def heartbeat(self) -> None:
        _write_json_atomic(
            SERVER_FILE,
            {
                "pid": os.getpid(),
                "env": self.env,
                "allow_net": self.allow_net,
                "started": self.started,
                "heartbeat": time.time(),
                "current_job": self.running[0].job.job_id if self.running else None,
                "slots": self.slots,
                "gpu_free_mib": self.gpu_free_mib,
                "jobs": [
                    {
                        "id": run.job.job_id,
                        "argv": run.job.argv,
                        "started": run.started,
                        "gpu_mem_declared_mib": run.job.gpu_mem_mib,
                        "gpu_mem_measured_mib": run.gpu_mem_measured_mib,
                    }
                    for run in self.running
                ],
            },
        )

    def _sample_jobs(self) -> None:
        """Share one process snapshot across all running jobs."""
        processes = _try_sample(read_processes)
        gpu = _try_sample(gpu_usage_mib)
        for run in self.running:
            try:
                run.sample(processes or {}, gpu)
            except Exception:
                # A failed sample must neither stop other jails nor free this job's reservation.
                run.gpu_mem_measured_mib = None

    def _refresh_free_memory(self) -> None:
        """Only a missing executable permits admission without a memory reading."""
        self.gpu_free_mib = None
        try:
            self.gpu_free_mib = gpu_free_mib()
        except FileNotFoundError:
            if not self._warned_missing_smi:
                print("[gpu-bridge] warning: nvidia-smi not found, limiting to one job", file=sys.stderr, flush=True)
                self._warned_missing_smi = True
        except Exception as exc:
            if not self._free_query_failed:
                print(
                    f"[gpu-bridge] warning: nvidia-smi free memory query failed, pausing admission: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            self._free_query_failed = True
            return
        self._free_query_failed = False

    def _start(self, job: Job) -> None:
        log_path = RESULTS / f"{job.job_id}.log"
        inner = [self.conda, "run", "-n", self.env, "--no-capture-output", *python_argv(job)]
        argv = jail_argv(inner, ROOT, JAIL_HOME, allow_net=self.allow_net, extra_writable=self.extra_writable)
        print(f"[gpu-bridge] {job.job_id} start: {' '.join(job.argv)}", flush=True)
        started, start_mono = time.time(), time.monotonic()
        # The child keeps the log descriptor while the parent returns to polling.
        with log_path.open("w", buffering=1) as log:
            log.write(f"[gpu-bridge] job {job.job_id}: {' '.join(job.argv)}\n")
            log.write(f"[gpu-bridge] env={self.env} timeout={job.timeout_s}s net={'on' if self.allow_net else 'off'}\n")
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT)
        self.running.append(RunningJob(job, proc, started, start_mono))

    def _admit(self, pending: list[tuple[Job, float]]) -> None:
        while pending and len(self.running) < self.slots and not self.stopping:
            usage = [(run.job, run.gpu_mem_measured_mib) for run in self.running]
            job = choose_job(pending, usage, self.gpu_free_mib, time.time(), self.slots)
            if job is None:
                break
            pending = [item for item in pending if item[0] != job]
            request = REQUESTS / f"{job.job_id}.json"
            if not _claim(request):
                continue
            try:
                self._start(job)
            except (OSError, ValueError) as exc:
                _write_failure(job.job_id, str(exc))
                (RUNNING / request.name).unlink(missing_ok=True)

    def _finish(self, run: RunningJob, exit_code: int) -> None:
        duration = time.monotonic() - run.start_mono
        timed_out = run.term_sent is not None
        if timed_out:
            exit_code = 124
        job = run.job
        _write_json_atomic(
            RESULTS / f"{job.job_id}.json",
            {
                "id": job.job_id,
                "exit_code": exit_code,
                "duration_s": round(duration, 1),
                "timed_out": timed_out,
                "error": None,
                "gpu_mem_declared_mib": job.gpu_mem_mib,
                "gpu_mem_peak_mib": run.gpu_mem_peak_mib,
                "rss_peak_mib": run.rss_peak_mib,
                "cpu_mean_cores": sum(run.cpu_seconds.values()) / duration if run.cpu_seconds and duration else None,
            },
        )
        (RUNNING / f"{job.job_id}.json").unlink(missing_ok=True)
        self.running.remove(run)
        print(f"[gpu-bridge] {job.job_id} exit={exit_code} {duration:.0f}s{' TIMEOUT' if timed_out else ''}", flush=True)

    def _reap(self) -> None:
        """Enforce deadlines without waiting on any one jail's termination."""
        now = time.monotonic()
        for run in self.running.copy():
            code = run.proc.poll()
            if code is not None:
                self._finish(run, code)
            elif run.term_sent is not None:
                if now - run.term_sent >= TERMINATE_GRACE_S:
                    run.proc.kill()
            elif now - run.start_mono >= run.job.timeout_s:
                run.proc.send_signal(signal.SIGTERM)
                run.term_sent = now

    def serve(self) -> None:
        print(f"[gpu-bridge] serving {ROOT} with env {self.env!r} (pid {os.getpid()})", flush=True)
        for path in self.extra_writable:
            print(f"[gpu-bridge] also writable in jobs: {path}", flush=True)
        try:
            while not self.stopping:
                before_reap = len(self.running)
                self._reap()
                finished = len(self.running) < before_reap
                pending = _pending_jobs(self.max_timeout_s) if len(self.running) < self.slots else []
                period = SAMPLE_PERIOD_S if self.running or pending else IDLE_SAMPLE_PERIOD_S
                if time.monotonic() - self._last_sample >= period:
                    if self.running:
                        self._sample_jobs()
                    self._refresh_free_memory()
                    self._last_sample = time.monotonic()
                if pending and not self._free_query_failed:
                    self._admit(pending)

                # A finished job can be replaced in the same pass, leaving the count unchanged.
                jobs_changed = finished or len(self.running) > before_reap
                if jobs_changed or time.monotonic() - self._last_heartbeat >= SAMPLE_PERIOD_S:
                    self.heartbeat()
                    self._last_heartbeat = time.monotonic()
                time.sleep(POLL_S)
        finally:
            # Signal every jail before waiting for any of them.
            for run in self.running:
                if run.proc.poll() is None:
                    run.proc.kill()
            for run in self.running.copy():
                self._finish(run, run.proc.wait())


def cmd_serve(args: argparse.Namespace) -> int:
    if shutil.which("bwrap") is None:
        raise SystemExit("gpu_bridge: bubblewrap (bwrap) is not installed")
    for d in (REQUESTS, RUNNING, RESULTS, JAIL_HOME):
        d.mkdir(parents=True, exist_ok=True)
    lock = LOCK_FILE.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("gpu_bridge: another server is already running for this project")
    # Jobs left in running/ by a crashed server are failed, not re-run.
    for stale in RUNNING.glob("*.json"):
        _write_failure(stale.stem, "server restarted while this job was running")
        stale.unlink(missing_ok=True)
    server = Server(args.env, args.conda or _find_conda(), args.allow_net, args.max_timeout, args.slots)

    def _stop(signum: int, _frame: object) -> None:
        server.stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        server.serve()
    finally:
        SERVER_FILE.unlink(missing_ok=True)
        print("[gpu-bridge] stopped", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------
# Client
# ----------------------------------------------------------------------------------------------


def _server_state() -> dict | None:
    try:
        state = json.loads(SERVER_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if time.time() - float(state.get("heartbeat", 0)) > HEARTBEAT_STALE_S:
        return None
    return state


NOT_RUNNING = (
    "gpu_bridge: no GPU bridge server is running for this project.\n"
    "  Start one outside the sandbox with:  python3 tools/gpu_bridge.py serve --env wtw-isaaclab\n"
    "  (Codex: do not try to run Isaac Sim directly; report that the bridge is down.)"
)


def _job_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{uuid4().hex}"


def _publish_request(path: Path, request: dict) -> None:
    """Link a complete request into the queue without overwriting another client."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as stream:
        try:
            json.dump(request, stream)
            stream.flush()
            os.link(tmp, path)
        finally:
            tmp.unlink()


def cmd_run(args: argparse.Namespace) -> int:
    argv = list(args.command)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise SystemExit("gpu_bridge run: give a command after '--', e.g. run -- pytest tests/sim -m sim -q")
    if _server_state() is None:
        print(NOT_RUNNING, file=sys.stderr)
        return 3
    if args.queue_timeout < 0:
        print("gpu_bridge: --queue-timeout must be nonnegative", file=sys.stderr)
        return 2
    job_id = _job_id()
    request = {"id": job_id, "argv": argv, "timeout_s": args.timeout, "gpu_mem_mib": args.gpu_mem}
    try:
        validate_request(request)
    except RequestError as exc:
        print(f"gpu_bridge: {exc}", file=sys.stderr)
        return 2
    REQUESTS.mkdir(parents=True, exist_ok=True)
    queued = REQUESTS / f"{job_id}.json"
    try:
        _publish_request(queued, request)
    except FileExistsError:
        print(f"gpu_bridge: duplicate request {job_id}", file=sys.stderr)
        return 2
    print(f"[gpu-bridge] submitted {job_id}: {' '.join(argv)}", flush=True)

    log_path = RESULTS / f"{job_id}.log"
    result_path = RESULTS / f"{job_id}.json"
    offset = 0
    queue_deadline = time.monotonic() + args.queue_timeout
    execution_deadline: float | None = None
    stale_since: float | None = None
    while True:
        if log_path.exists():
            with log_path.open("rb") as f:
                f.seek(offset)
                chunk = f.read()
            if chunk:
                sys.stdout.write(chunk.decode(errors="replace"))
                sys.stdout.flush()
                offset += len(chunk)
        if result_path.exists():
            # Final flush: the server closes the log before writing the result.
            if log_path.exists():
                with log_path.open("rb") as f:
                    f.seek(offset)
                    rest = f.read()
                sys.stdout.write(rest.decode(errors="replace"))
            result = json.loads(result_path.read_text())
            code = int(result["exit_code"])
            note = " (timed out)" if result.get("timed_out") else ""
            print(f"\n[gpu-bridge] job {job_id} finished: exit={code} in {result['duration_s']}s{note}", flush=True)
            return code
        now = time.monotonic()
        if execution_deadline is None:
            # The server claims by renaming requests/ to running/. Only unlink
            # the source: if the rename won the race, keep waiting for results.
            if now >= queue_deadline:
                try:
                    queued.unlink()
                except FileNotFoundError:
                    pass
                else:
                    print(f"gpu_bridge: queue timeout, withdrew unclaimed job {job_id}", file=sys.stderr)
                    return 125
            if not queued.exists():
                # The server enforces timeout_s. Retain grace for termination and result delivery.
                execution_deadline = now + args.timeout + 120
        elif now >= execution_deadline:
            print(f"\ngpu_bridge: gave up waiting for job {job_id}", file=sys.stderr)
            return 124
        if _server_state() is None:
            if stale_since is None:
                stale_since = now
            elif now - stale_since > HEARTBEAT_STALE_S:
                try:
                    queued.unlink()
                except FileNotFoundError:
                    message = f"Job {job_id} was claimed. A restarted server will mark it failed and will not rerun it."
                except OSError as exc:
                    message = f"Could not withdraw job {job_id}: {exc}"
                else:
                    message = f"Unclaimed job {job_id} was withdrawn."
                print(f"\n{NOT_RUNNING}\n  {message}", file=sys.stderr)
                return 3
        else:
            stale_since = None
        time.sleep(POLL_S)


def _memory(mib: int | None) -> str:
    return "unknown" if mib is None else f"{mib} MiB"


def cmd_status(_args: argparse.Namespace) -> int:
    state = _server_state()
    if state is None:
        print(NOT_RUNNING)
        return 3
    queued = [(path.stem, _read_declaration(path)) for path in sorted(REQUESTS.glob("*.json"))]
    print(
        f"server pid {state['pid']} env={state['env']} net={'on' if state.get('allow_net') else 'off'} "
        f"current={state.get('current_job')} queued={len(queued)} slots={state.get('slots', 1)} "
        f"gpu_free={_memory(state.get('gpu_free_mib'))}"
    )
    for job in state.get("jobs", []):
        runtime = max(0, time.time() - job["started"])
        print(
            f"  running {job['id']} runtime={runtime:.0f}s gpu={_memory(job['gpu_mem_measured_mib'])} "
            f"declared={_memory(job['gpu_mem_declared_mib'])} {' '.join(job['argv'])}"
        )
    for job_id, need in queued:
        print(f"  queued {job_id} declared={_memory(need)}")
    return 0


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="run queued GPU jobs (start this outside the Codex sandbox)")
    p_serve.add_argument("--env", default="wtw-isaaclab", help="conda env to run jobs in")
    p_serve.add_argument("--conda", default=None, help="path to the conda executable")
    p_serve.add_argument("--allow-net", action="store_true", help="give jobs network access")
    p_serve.add_argument("--max-timeout", type=int, default=MAX_TIMEOUT_S, help="largest per-job timeout, s")
    p_serve.add_argument("--slots", type=_positive_int, default=1, metavar="N", help="maximum concurrent jobs (default 1)")
    p_serve.set_defaults(func=cmd_serve)

    p_run = sub.add_parser("run", help="submit a job and wait for it (used from inside the sandbox)")
    p_run.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="job time limit, s")
    p_run.add_argument(
        "--gpu-mem", type=int, default=DEFAULT_GPU_MEM_MIB, metavar="MIB",
        help="required GPU memory in MiB, 1 to 64000 (default %(default)s)",
    )
    p_run.add_argument("--queue-timeout", type=int, default=3600, help="maximum wait for claim, s (default 3600)")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="-- pytest ... | -- <script>.py ...")
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="show whether a server is running")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
