#!/usr/bin/env python3
"""GPU job bridge: lets a sandboxed coding agent run GPU commands (Isaac Sim tests, smoke runs).

Why this exists: Codex runs its shell commands inside a bubblewrap sandbox that replaces /dev
with a minimal copy, so the NVIDIA device nodes are missing and Isaac Sim cannot start there.
Codex can still write files inside the project folder, so the bridge uses a folder as a job queue:

* ``serve`` runs *outside* Codex's sandbox (started by Claude or by you). It picks up job requests
  from ``.sim/bridge/requests/``, runs them one at a time, streams the output to a log file, and
  writes the exit code back.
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
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_DIR = ROOT / ".sim" / "bridge"
REQUESTS = BRIDGE_DIR / "requests"
RUNNING = BRIDGE_DIR / "running"
RESULTS = BRIDGE_DIR / "results"
SERVER_FILE = BRIDGE_DIR / "server.json"
LOCK_FILE = BRIDGE_DIR / "server.lock"
JAIL_HOME = ROOT / ".sim" / "home"

HEARTBEAT_PERIOD_S = 2.0
HEARTBEAT_STALE_S = 15.0
POLL_S = 0.5
DEFAULT_TIMEOUT_S = 1800
MAX_TIMEOUT_S = 4 * 3600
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
    """

    job_id: str
    argv: tuple[str, ...]
    timeout_s: int


# ----------------------------------------------------------------------------------------------
# Validation and command construction (pure functions; unit-tested in tests/unit).
# ----------------------------------------------------------------------------------------------


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def validate_request(data: object, root: Path = ROOT, max_timeout_s: int = MAX_TIMEOUT_S) -> Job:
    """Check a decoded request and turn it into a :class:`Job`.

    Args:
        data: The decoded JSON request: ``{"id": str, "argv": [str, ...], "timeout_s": int}``.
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
    return Job(job_id=job_id, argv=tuple(argv), timeout_s=timeout_s)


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
# Server
# ----------------------------------------------------------------------------------------------


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def _write_failure(job_id: str, message: str) -> None:
    """Record a job that was rejected or lost, so a waiting client sees it at once."""
    (RESULTS / f"{job_id}.log").write_text(f"[gpu-bridge] rejected: {message}\n")
    _write_json_atomic(
        RESULTS / f"{job_id}.json",
        {"id": job_id, "exit_code": 2, "duration_s": 0.0, "timed_out": False, "error": message},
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


class Server:
    """Runs queued jobs one at a time inside the GPU jail."""

    def __init__(self, env: str, conda: str, allow_net: bool, max_timeout_s: int) -> None:
        self.env = env
        self.conda = conda
        self.allow_net = allow_net
        self.extra_writable = kit_writable_dirs(conda, env)
        self.max_timeout_s = max_timeout_s
        self.started = time.time()
        self.current: str | None = None
        self.stopping = False
        self._last_beat = 0.0

    def heartbeat(self) -> None:
        _write_json_atomic(
            SERVER_FILE,
            {
                "pid": os.getpid(),
                "env": self.env,
                "allow_net": self.allow_net,
                "started": self.started,
                "heartbeat": time.time(),
                "current_job": self.current,
            },
        )

    def run_job(self, job: Job) -> None:
        log_path = RESULTS / f"{job.job_id}.log"
        inner = [self.conda, "run", "-n", self.env, "--no-capture-output", *python_argv(job)]
        argv = jail_argv(inner, ROOT, JAIL_HOME, allow_net=self.allow_net, extra_writable=self.extra_writable)
        self.current = job.job_id
        self.heartbeat()
        start = time.time()
        timed_out = False
        with log_path.open("w", buffering=1) as log:
            log.write(f"[gpu-bridge] job {job.job_id}: {' '.join(job.argv)}\n")
            log.write(f"[gpu-bridge] env={self.env} timeout={job.timeout_s}s net={'on' if self.allow_net else 'off'}\n")
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT)
            while proc.poll() is None:
                if time.time() - start > job.timeout_s:
                    timed_out = True
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    break
                if self.stopping:
                    proc.kill()
                    break
                if time.time() - self._last_beat > HEARTBEAT_PERIOD_S:
                    self.heartbeat()
                    self._last_beat = time.time()
                time.sleep(POLL_S)
            exit_code = proc.wait()
        duration = time.time() - start
        if timed_out:
            exit_code = 124
        _write_json_atomic(
            RESULTS / f"{job.job_id}.json",
            {"id": job.job_id, "exit_code": exit_code, "duration_s": round(duration, 1), "timed_out": timed_out, "error": None},
        )
        (RUNNING / f"{job.job_id}.json").unlink(missing_ok=True)
        self.current = None
        print(f"[gpu-bridge] {job.job_id} exit={exit_code} {duration:.0f}s{' TIMEOUT' if timed_out else ''}", flush=True)

    def serve(self) -> None:
        print(f"[gpu-bridge] serving {ROOT} with env {self.env!r} (pid {os.getpid()})", flush=True)
        for path in self.extra_writable:
            print(f"[gpu-bridge] also writable in jobs: {path}", flush=True)
        while not self.stopping:
            if time.time() - self._last_beat > HEARTBEAT_PERIOD_S:
                self.heartbeat()
                self._last_beat = time.time()
            pending = sorted(REQUESTS.glob("*.json"), key=lambda p: p.stat().st_mtime)
            if not pending:
                time.sleep(POLL_S)
                continue
            req = pending[0]
            claimed = RUNNING / req.name
            try:
                os.replace(req, claimed)
            except FileNotFoundError:
                continue
            try:
                job = validate_request(json.loads(claimed.read_text()), ROOT, self.max_timeout_s)
            except (RequestError, json.JSONDecodeError) as exc:
                _write_failure(req.stem, str(exc))
                claimed.unlink(missing_ok=True)
                print(f"[gpu-bridge] rejected {req.stem}: {exc}", flush=True)
                continue
            if job.job_id != req.stem:
                _write_failure(req.stem, "request id does not match its file name")
                claimed.unlink(missing_ok=True)
                continue
            print(f"[gpu-bridge] {job.job_id} start: {' '.join(job.argv)}", flush=True)
            self.run_job(job)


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
    server = Server(args.env, args.conda or _find_conda(), args.allow_net, args.max_timeout)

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


def cmd_run(args: argparse.Namespace) -> int:
    argv = list(args.command)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise SystemExit("gpu_bridge run: give a command after '--', e.g. run -- pytest tests/sim -m sim -q")
    if _server_state() is None:
        print(NOT_RUNNING, file=sys.stderr)
        return 3
    job_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    request = {"id": job_id, "argv": argv, "timeout_s": args.timeout}
    try:
        validate_request(request)
    except RequestError as exc:
        print(f"gpu_bridge: {exc}", file=sys.stderr)
        return 2
    REQUESTS.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(REQUESTS / f"{job_id}.json", request)
    print(f"[gpu-bridge] submitted {job_id}: {' '.join(argv)}", flush=True)

    log_path = RESULTS / f"{job_id}.log"
    result_path = RESULTS / f"{job_id}.json"
    offset = 0
    deadline = time.time() + args.timeout + 120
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
        if time.time() > deadline:
            print(f"\ngpu_bridge: gave up waiting for job {job_id}", file=sys.stderr)
            return 124
        if _server_state() is None:
            stale_since = stale_since or time.time()
            if time.time() - stale_since > HEARTBEAT_STALE_S:
                print(f"\n{NOT_RUNNING}\n  (job {job_id} was submitted but the server stopped)", file=sys.stderr)
                return 3
        else:
            stale_since = None
        time.sleep(POLL_S)


def cmd_status(_args: argparse.Namespace) -> int:
    state = _server_state()
    if state is None:
        print(NOT_RUNNING)
        return 3
    queued = len(list(REQUESTS.glob("*.json")))
    print(
        f"server pid {state['pid']} env={state['env']} net={'on' if state.get('allow_net') else 'off'} "
        f"current={state.get('current_job')} queued={queued}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="run queued GPU jobs (start this outside the Codex sandbox)")
    p_serve.add_argument("--env", default="wtw-isaaclab", help="conda env to run jobs in")
    p_serve.add_argument("--conda", default=None, help="path to the conda executable")
    p_serve.add_argument("--allow-net", action="store_true", help="give jobs network access")
    p_serve.add_argument("--max-timeout", type=int, default=MAX_TIMEOUT_S, help="largest per-job timeout, s")
    p_serve.set_defaults(func=cmd_serve)

    p_run = sub.add_parser("run", help="submit a job and wait for it (used from inside the sandbox)")
    p_run.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="job time limit, s")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="-- pytest ... | -- <script>.py ...")
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="show whether a server is running")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
