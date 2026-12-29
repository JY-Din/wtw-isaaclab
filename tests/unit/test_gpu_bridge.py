"""GPU bridge tests using temporary queues, a fake clock and fake processes."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

_PATH = Path(__file__).resolve().parents[2] / "tools" / "gpu_bridge.py"
_spec = importlib.util.spec_from_file_location("gpu_bridge", _PATH)
gpu_bridge = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["gpu_bridge"] = gpu_bridge  # dataclasses resolve annotations via sys.modules
_spec.loader.exec_module(gpu_bridge)


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "smoke_test.py").write_text("print('hi')\n")
    (tmp_path / "third_party" / "walk-these-ways").mkdir(parents=True)
    (tmp_path / "third_party" / "walk-these-ways" / "evil.py").write_text("")
    (tmp_path / ".git").mkdir()
    return tmp_path


def _req(argv: list[str], **extra: object) -> dict:
    return {"id": "20260101-000000-1", "argv": argv, **extra}


def test_accepts_pytest_and_project_scripts(project: Path) -> None:
    job = gpu_bridge.validate_request(_req(["pytest", "tests/sim", "-m", "sim"]), project)
    assert gpu_bridge.python_argv(job) == ["python", "-m", "pytest", "tests/sim", "-m", "sim"]
    job = gpu_bridge.validate_request(_req(["scripts/smoke_test.py", "--num_envs", "64"], timeout_s=60), project)
    assert gpu_bridge.python_argv(job) == ["python", "scripts/smoke_test.py", "--num_envs", "64"]
    assert job.timeout_s == 60


def test_gpu_memory_default_for_old_requests_and_bounds(project: Path) -> None:
    assert gpu_bridge.validate_request(_req(["pytest"]), project).gpu_mem_mib == 4000
    for mib in (1, 64000):
        job = gpu_bridge.validate_request(_req(["pytest"], gpu_mem_mib=mib), project)
        assert job.gpu_mem_mib == mib


@pytest.mark.parametrize("mib", [0, -1, 64001, True, None, 4000.0, "4000"])
def test_rejects_invalid_gpu_memory(project: Path, mib: object) -> None:
    with pytest.raises(gpu_bridge.RequestError, match="gpu_mem_mib"):
        gpu_bridge.validate_request(_req(["pytest"], gpu_mem_mib=mib), project)


@pytest.mark.parametrize(
    "argv",
    [
        ["bash", "-c", "rm -rf ~"],
        ["python", "-c", "print(1)"],
        ["../outside.py"],
        ["/etc/passwd.py"],
        ["third_party/walk-these-ways/evil.py"],
        ["scripts/missing.py"],
        [],
    ],
)
def test_rejects_disallowed_commands(project: Path, argv: list[str]) -> None:
    with pytest.raises(gpu_bridge.RequestError):
        gpu_bridge.validate_request(_req(argv), project)


@pytest.mark.parametrize(
    "request_data",
    [
        "not a dict",
        {"argv": ["pytest"]},
        {"id": "../escape", "argv": ["pytest"]},
        {"id": "ok", "argv": "pytest"},
        {"id": "ok", "argv": ["pytest"], "timeout_s": 0},
        {"id": "ok", "argv": ["pytest"], "timeout_s": True},
        {"id": "ok", "argv": ["pytest"], "timeout_s": 10**9},
    ],
)
def test_rejects_malformed_requests(project: Path, request_data: object) -> None:
    with pytest.raises(gpu_bridge.RequestError):
        gpu_bridge.validate_request(request_data, project)


def test_jail_exposes_gpu_and_protects_git_and_third_party(project: Path) -> None:
    home = project / ".sim" / "home"
    argv = gpu_bridge.jail_argv(["python", "-V"], project, home)
    joined = " ".join(argv)
    assert argv[0] == "bwrap"
    assert "--ro-bind / /" in joined
    assert "--dev-bind /dev /dev" in joined
    assert f"--bind {project} {project}" in joined
    assert f"--ro-bind {project / '.git'} {project / '.git'}" in joined
    assert f"--ro-bind {project / 'third_party'} {project / 'third_party'}" in joined
    assert f"--setenv HOME {home}" in joined
    assert "--unshare-net" in argv
    assert argv[-3:] == ["--", "python", "-V"]
    assert "--unshare-net" not in gpu_bridge.jail_argv(["true"], project, home, allow_net=True)


def test_jail_binds_extra_writable_dirs(project: Path, tmp_path: Path) -> None:
    kit_cache = tmp_path / "env" / "kit" / "cache"
    argv = gpu_bridge.jail_argv(["true"], project, project / ".sim" / "home", extra_writable=(kit_cache,))
    assert f"--bind {kit_cache} {kit_cache}" in " ".join(argv)


def test_kit_writable_dirs_finds_isaacsim_kit(tmp_path: Path) -> None:
    conda = tmp_path / "miniconda3" / "bin" / "conda"
    conda.parent.mkdir(parents=True)
    conda.write_text("")
    kit = tmp_path / "miniconda3" / "envs" / "wtw" / "lib" / "python3.12" / "site-packages" / "isaacsim" / "kit"
    kit.mkdir(parents=True)
    (kit.parents[3] / "python3.1").symlink_to("python3.12")  # conda's alias; must not duplicate binds
    dirs = gpu_bridge.kit_writable_dirs(str(conda), "wtw")
    kit = kit.resolve()
    assert dirs == (kit / "cache", kit / "data", kit / "logs")
    assert all(d.is_dir() for d in dirs)
    assert gpu_bridge.kit_writable_dirs(str(conda), "missing-env") == ()


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_bridge, "ROOT", tmp_path)
    monkeypatch.setattr(gpu_bridge, "JAIL_HOME", tmp_path / "home")
    monkeypatch.setattr(gpu_bridge, "SERVER_FILE", tmp_path / "server.json")
    for name in ("REQUESTS", "RUNNING", "RESULTS"):
        directory = tmp_path / name
        directory.mkdir()
        monkeypatch.setattr(gpu_bridge, name, directory)
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(gpu_bridge, "time", SimpleNamespace(
        time=lambda: clock.now, monotonic=lambda: clock.now, strftime=lambda fmt: "20261214-000000",
        sleep=lambda seconds: setattr(clock, "now", clock.now + seconds),
    ))
    return clock


@pytest.fixture
def queue(bridge, monkeypatch):
    monkeypatch.setattr(gpu_bridge, "_server_state", lambda: {})
    return bridge


def test_queue_timeout(queue, capsys):
    assert gpu_bridge.main(["run", "--timeout", "1", "--", "pytest"]) == 125
    assert queue.now == 3600
    assert not list(gpu_bridge.REQUESTS.iterdir())
    assert "queue timeout" in capsys.readouterr().err


@pytest.mark.parametrize("claim_at", [199, 200])
def test_execution_deadline_after_claim(queue, claim_at, monkeypatch):
    def advance(seconds):
        queue.now += seconds
        if queue.now == claim_at:
            path, = gpu_bridge.REQUESTS.iterdir()
            request = json.loads(path.read_text())
            assert request == {"id": path.stem, "argv": ["pytest"], "timeout_s": 5, "gpu_mem_mib": 4000}
            path.rename(gpu_bridge.RUNNING / path.name)

    monkeypatch.setattr(gpu_bridge.time, "sleep", advance)
    assert gpu_bridge.main(["run", "--queue-timeout", "200", "--timeout", "5", "--", "pytest"]) == 124
    assert queue.now == claim_at + 5 + 120  # Includes the existing server shutdown grace.
    assert len(list(gpu_bridge.RUNNING.iterdir())) == 1


def test_unique_exclusive_requests(queue):
    ids = {gpu_bridge._job_id() for _ in range(100)}
    assert len(ids) == 100
    for job_id in ids:
        assert gpu_bridge.validate_request(_req(["pytest"], id=job_id)).job_id == job_id
    path = gpu_bridge.REQUESTS / "same.json"
    gpu_bridge._publish_request(path, _req(["pytest"]))
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        gpu_bridge._publish_request(path, _req(["pytest", "-q"]))
    assert path.read_bytes() == original
    assert list(gpu_bridge.REQUESTS.iterdir()) == [path]


def test_result_after_long_queue(queue, monkeypatch):
    def advance(seconds):
        queue.now += seconds
        if queue.now == 300:
            path, = gpu_bridge.REQUESTS.iterdir()
            path.rename(gpu_bridge.RUNNING / path.name)
        if queue.now == 304:
            path, = gpu_bridge.RUNNING.iterdir()
            (gpu_bridge.RESULTS / path.name).write_text(json.dumps({"exit_code": 0, "duration_s": 4}))
            path.unlink()

    monkeypatch.setattr(gpu_bridge.time, "sleep", advance)
    assert gpu_bridge.main(["run", "--timeout", "5", "--", "pytest"]) == 0
    assert queue.now == 304


def test_new_client_with_old_server(queue, monkeypatch, capsys):
    def old_server(seconds):
        queue.now += seconds
        path, = gpu_bridge.REQUESTS.iterdir()
        request = json.loads(path.read_text())
        # The old validator reads only these three fields and ignores the new key.
        assert request.pop("gpu_mem_mib") == 6500
        assert request == {"id": path.stem, "argv": ["pytest", "-q"], "timeout_s": 60}
        assert gpu_bridge.validate_request(request).job_id == path.stem
        claimed = path.rename(gpu_bridge.RUNNING / path.name)
        result = {"id": path.stem, "exit_code": 7, "duration_s": 0.5, "timed_out": False, "error": None}
        (gpu_bridge.RESULTS / path.name).write_text(json.dumps(result))
        claimed.unlink()

    monkeypatch.setattr(gpu_bridge.time, "sleep", old_server)
    assert gpu_bridge.main(["run", "--gpu-mem", "6500", "--timeout", "60", "--", "pytest", "-q"]) == 7
    assert "exit=7 in 0.5s" in capsys.readouterr().out


@pytest.mark.parametrize("claimed", [False, True])
def test_stale_heartbeat_withdraws_only_own_unclaimed_request(queue, monkeypatch, capsys, claimed):
    monkeypatch.setattr(gpu_bridge, "_job_id", lambda: "mine")
    other = gpu_bridge.REQUESTS / "other.json"
    other.write_text(json.dumps(_req(["pytest"], id="other")))
    queued = gpu_bridge.REQUESTS / "mine.json"
    running = gpu_bridge.RUNNING / queued.name

    def advance(seconds):
        if queue.now == 0:
            assert queued.exists()
            if claimed:
                queued.rename(running)
            monkeypatch.setattr(gpu_bridge, "_server_state", lambda: None)
        queue.now += seconds

    monkeypatch.setattr(gpu_bridge.time, "sleep", advance)
    assert gpu_bridge.main(["run", "--", "pytest"]) == 3
    assert queue.now >= gpu_bridge.HEARTBEAT_STALE_S
    assert list(gpu_bridge.REQUESTS.iterdir()) == [other]
    message = capsys.readouterr().err.lower()
    assert "mine" in message
    if claimed:
        assert json.loads(running.read_text())["id"] == "mine"
        assert all(word in message for word in ("claimed", "restart", "fail", "rerun"))
    else:
        assert not running.exists()
        assert "unclaimed" in message and "withdr" in message


def test_slot_argument(monkeypatch):
    monkeypatch.setattr(gpu_bridge, "cmd_serve", lambda args: args.slots)
    assert gpu_bridge.main(["serve"]) == 1
    assert gpu_bridge.main(["serve", "--slots", "2"]) == 2
    with pytest.raises(SystemExit) as exc:
        gpu_bridge.main(["serve", "--slots", "0"])
    assert exc.value.code == 2


def test_admission_margin_slots_and_unreadable_memory():
    choose = gpu_bridge.choose_job
    job = gpu_bridge.Job("new", ("pytest",), 20)
    queue = [(job, 0)]
    running = [(gpu_bridge.Job("active", ("pytest",), 10), 4000)]
    assert choose(queue, [], 5024, 0, 1) == job
    assert choose(queue, [], 5023, 0, 1) is None
    assert choose(queue, running, 16000, 0, 1) is None
    assert choose(queue, running, 5024, 0, 2) == job
    assert choose(queue, [], None, 0, 2) == job
    assert choose(queue, running, None, 0, 2) is None
    assert choose([], [], 16000, 0, 2) is None


def test_reserve_only_unallocated_gpu_memory():
    choose = gpu_bridge.choose_job
    active = gpu_bridge.Job("active", ("pytest",), 7200, 6500)
    training = gpu_bridge.Job("train", ("pytest",), 7200, 6500)
    short = gpu_bridge.Job("short", ("pytest",), 30, 4000)
    # A shared 16,000 MiB card with 4,000 MiB in use by other projects.
    free = 16000 - 4000
    for measured in (None, 0):
        assert choose([(training, 1)], [(active, measured)], free, 2, 2) is None
        assert choose([(short, 1)], [(active, measured)], free, 2, 2) == short
    assert choose([(training, 1)], [(active, 6500)], free, 2, 2) == training
    assert choose([(training, 1)], [(active, 0)], 16000, 2, 2) == training
    # Partial reservations add up. Overuse by one job cannot cancel another's reservation.
    running = [(active, 3000), (training, 5500)]
    assert choose([(short, 1)], running, 9523, 2, 3) is None
    assert choose([(short, 1)], running, 9524, 2, 3) == short
    assert choose([(short, 1)], [(active, 7000), (training, 5500)], 6023, 2, 3) is None


def test_oldest_first_and_bounded_backfill():
    choose = gpu_bridge.choose_job
    oldest = gpu_bridge.Job("oldest", ("pytest",), 7200, 6500)
    long = gpu_bridge.Job("long", ("pytest",), 3601, 4000)
    short = gpu_bridge.Job("short", ("pytest",), 3600, 4000)
    later = gpu_bridge.Job("later", ("pytest",), 60, 1000)
    queue = [(later, 40), (short, 30), (long, 20), (oldest, 10)]
    assert choose(queue, [], 7524, 100, 1) == oldest
    assert choose(queue, [], None, 100, 1) == oldest
    assert choose(queue, [], 5024, 1809, 1) == short
    assert choose(queue, [], 5023, 1809, 1) == later
    assert choose(queue[2:], [], 5024, 1809, 1) is None
    assert choose(queue, [], 5024, 1810, 1) is None


def test_process_tree_and_linux_units(tmp_path):
    ticks = os.sysconf("SC_CLK_TCK")
    for pid, parent in [(10, 1), (11, 10), (12, 11), (13, 10), (20, 1)]:
        path = tmp_path / str(pid)
        path.mkdir()
        # The process name can contain spaces and ')' as well.
        fields = ["S", parent, *([0] * 9), ticks, 2 * ticks, *([0] * 6), 123]
        (path / "stat").write_text(f"{pid} (name ) here) " + " ".join(map(str, fields)))
        (path / "status").write_text("Name:\tworker\nVmRSS:\t1536 kB\n")
    processes = gpu_bridge.read_processes(tmp_path)
    assert processes[12] == gpu_bridge.ProcStat(11, 123, 3.0)
    pids = gpu_bridge.descendants(10, processes)
    assert pids == {11, 12, 13}
    assert gpu_bridge.rss_mib(pids, tmp_path) == 4.5
    (tmp_path / "11" / "status").unlink()  # Exited since the tree scan.
    assert gpu_bridge.rss_mib(pids, tmp_path) == 3.0


def test_nvidia_smi_queries(monkeypatch):
    def output(argv, **kwargs):
        assert argv[0] == "nvidia-smi"
        assert argv[2:] == ["--format=csv,noheader,nounits"]
        assert 0 < kwargs["timeout"] < gpu_bridge.HEARTBEAT_STALE_S
        if argv[1] == "--query-gpu=memory.free":
            return "6200\n9000\n"
        assert argv[1] == "--query-compute-apps=pid,used_memory"
        return "123, 500\n456, 900\n123, 600\n"

    monkeypatch.setattr(gpu_bridge, "subprocess", SimpleNamespace(check_output=output, DEVNULL=-3))
    assert gpu_bridge.gpu_free_mib() == 6200
    assert gpu_bridge.gpu_usage_mib() == {123: 1100, 456: 900}


class FakeProcess:
    """A jail that ignores SIGTERM and exits on a scheduled event or kill."""

    def __init__(self, pid, clock):
        self.pid = pid
        self.clock = clock
        self.code = None
        self.signals = []

    def poll(self):
        return self.code

    def send_signal(self, sig):
        self.signals.append((self.clock.now, sig))

    def kill(self):
        self.send_signal(signal.SIGKILL)
        self.code = -signal.SIGKILL

    def wait(self):
        assert self.code is not None, "server blocked waiting for a live jail"
        return self.code


def _enqueue(name, submitted=0, **kwargs):
    path = gpu_bridge.REQUESTS / f"{name}.json"
    path.write_text(json.dumps(_req(["pytest", "-q"], id=name, **kwargs)))
    os.utime(path, (submitted, submitted))
    return path


def _result(name):
    return json.loads((gpu_bridge.RESULTS / f"{name}.json").read_text())


@pytest.fixture
def runner(bridge, monkeypatch, tmp_path):
    """Advance the real polling loop in virtual time, recording every heartbeat."""
    clock = bridge
    processes = {}
    history = {}

    def popen(argv, stdout, **kwargs):
        assert argv[0] == "bwrap"
        assert kwargs["cwd"] == tmp_path
        name = Path(stdout.name).stem
        assert name not in processes
        assert (gpu_bridge.RUNNING / f"{name}.json").exists()
        stdout.write(f"output of {name}\n")
        processes[name] = FakeProcess(10 * (len(processes) + 1), clock)
        return processes[name]

    def check_output(argv, **kwargs):
        return "16000\n" if argv[1] == "--query-gpu=memory.free" else ""

    monkeypatch.setattr(gpu_bridge, "subprocess", SimpleNamespace(
        Popen=popen, STDOUT=-2, DEVNULL=-3, check_output=check_output,
    ))
    monkeypatch.setattr(gpu_bridge, "read_processes", lambda: {})
    monkeypatch.setattr(gpu_bridge, "rss_mib", lambda pids: None)
    server = gpu_bridge.Server("wtw", str(tmp_path / "bin/conda"), False, gpu_bridge.MAX_TIMEOUT_S, slots=2)

    def run(until, exits=None, events=None):
        def advance(seconds):
            history[clock.now] = json.loads(gpu_bridge.SERVER_FILE.read_text())
            clock.now += seconds
            if events and clock.now in events:
                events[clock.now]()
            if exits and clock.now in exits:
                name, code = exits[clock.now]
                processes[name].code = code
            if clock.now > until:
                server.stopping = True

        monkeypatch.setattr(gpu_bridge.time, "sleep", advance)
        server.serve()

    return SimpleNamespace(run=run, processes=processes, history=history, clock=clock)


def test_concurrent_jobs_heartbeat_and_accounting(runner, monkeypatch):
    _enqueue("first", submitted=-1, gpu_mem_mib=6500)
    _enqueue("second")  # Legacy request.
    stat = gpu_bridge.ProcStat
    samples = []

    def read_processes():
        samples.append(runner.clock.now)
        if runner.clock.now == 2:
            return {11: stat(10, 1, 1), 12: stat(11, 2, 2), 21: stat(20, 3, 1), 99: stat(1, 4, 100)}
        # Child 12 has exited, and the unrelated process has reused its PID.
        return {11: stat(10, 1, 4), 12: stat(1, 5, 100), 21: stat(20, 3, 3)}

    monkeypatch.setattr(gpu_bridge, "read_processes", read_processes)
    monkeypatch.setattr(gpu_bridge, "gpu_usage_mib", lambda: {11: 2000, 12: 1000, 21: 800, 99: 9000})
    monkeypatch.setattr(gpu_bridge, "rss_mib", lambda pids: 500 if pids == {11} else 100 * len(pids))
    runner.run(6, exits={5: ("first", 7), 6: ("second", 0)})

    assert samples == [2, 4]
    both = runner.history[2]
    assert both["slots"] == 2 and both["gpu_free_mib"] == 16000
    assert both["current_job"] == "first"
    assert both["jobs"] == [
        {"id": "first", "argv": ["pytest", "-q"], "started": 0,
         "gpu_mem_declared_mib": 6500, "gpu_mem_measured_mib": 3000},
        {"id": "second", "argv": ["pytest", "-q"], "started": 0,
         "gpu_mem_declared_mib": 4000, "gpu_mem_measured_mib": 800},
    ]
    assert runner.history[4]["jobs"][0]["gpu_mem_measured_mib"] == 2000
    assert runner.history[5]["current_job"] == "second"
    assert runner.history[5]["jobs"] == both["jobs"][1:]
    assert runner.history[6]["current_job"] is None and runner.history[6]["jobs"] == []
    assert _result("first") == {
        "id": "first", "exit_code": 7, "duration_s": 5, "timed_out": False, "error": None,
        "gpu_mem_declared_mib": 6500, "gpu_mem_peak_mib": 3000, "rss_peak_mib": 500,
        "cpu_mean_cores": 6 / 5,
    }
    assert _result("second") == {
        "id": "second", "exit_code": 0, "duration_s": 6, "timed_out": False, "error": None,
        "gpu_mem_declared_mib": 4000, "gpu_mem_peak_mib": 800, "rss_peak_mib": 100,
        "cpu_mean_cores": 3 / 6,
    }
    for name in ("first", "second"):
        assert (gpu_bridge.RESULTS / f"{name}.log").read_text().endswith(f"output of {name}\n")
    assert not list(gpu_bridge.RUNNING.iterdir())


def test_timeout_grace_does_not_block_other_job(runner):
    _enqueue("slow", submitted=-1, timeout_s=1)
    _enqueue("other")
    runner.run(22, exits={4: ("other", 0)})
    assert runner.processes["slow"].signals == [(1, signal.SIGTERM), (21, signal.SIGKILL)]
    assert _result("slow")["exit_code"] == 124 and _result("slow")["timed_out"]
    assert not runner.processes["other"].signals
    assert _result("other")["exit_code"] == 0 and _result("other")["duration_s"] == 4
    assert [job["id"] for job in runner.history[4]["jobs"]] == ["slow"]


def test_exit_during_timeout_grace_still_returns_124(runner):
    _enqueue("slow", timeout_s=1)
    runner.run(3, exits={2: ("slow", 0)})
    assert runner.processes["slow"].signals == [(1, signal.SIGTERM)]
    assert _result("slow")["exit_code"] == 124 and _result("slow")["timed_out"]


def test_shutdown_kills_every_jail(runner):
    _enqueue("one", submitted=-1)
    _enqueue("two")
    runner.run(0)
    for name in ("one", "two"):
        assert runner.processes[name].signals == [(0.5, signal.SIGKILL)]
        assert _result(name)["exit_code"] == -signal.SIGKILL
        assert not _result(name)["timed_out"]
    assert not list(gpu_bridge.RUNNING.iterdir())


def test_unavailable_samplers_warn_once_serialize_and_preserve_results(runner, monkeypatch, capsys):
    def unavailable():
        raise FileNotFoundError

    for reader in ("gpu_free_mib", "gpu_usage_mib", "read_processes"):
        monkeypatch.setattr(gpu_bridge, reader, unavailable)
    _enqueue("one", submitted=-1)
    _enqueue("two")
    runner.run(6, exits={3: ("one", 0), 6: ("two", 5)})
    assert capsys.readouterr().err.count("warning") == 1
    assert runner.history[2]["gpu_free_mib"] is None
    assert [job["id"] for job in runner.history[2]["jobs"]] == ["one"]
    assert runner.history[3]["jobs"][0]["started"] == 3
    for name, code in (("one", 0), ("two", 5)):
        result = _result(name)
        assert result["exit_code"] == code and result["error"] is None
        assert result["gpu_mem_declared_mib"] == 4000
        for key in ("gpu_mem_peak_mib", "rss_peak_mib", "cpu_mean_cores"):
            assert result[key] is None


def test_failed_free_memory_queries_block_until_success_and_warn_per_streak(runner, monkeypatch, capsys):
    query = Mock(side_effect=[
        subprocess.TimeoutExpired("nvidia-smi", 3),
        subprocess.TimeoutExpired("nvidia-smi", 3),
        "16000\n",
        subprocess.CalledProcessError(1, "nvidia-smi"),
        "N/A\n",
        "16000\n",
    ])
    monkeypatch.setattr(gpu_bridge.subprocess, "check_output", query)

    def enqueue_second():
        assert capsys.readouterr().err.count("warning") == 1
        _enqueue("second")

    _enqueue("first")
    runner.run(10, exits={6: ("first", 0)}, events={6: enqueue_second})

    assert query.call_count == 6
    assert all(call.kwargs["timeout"] == 3 for call in query.call_args_list)
    assert capsys.readouterr().err.count("warning") == 1
    for when in (0, 2, 6, 8):
        assert runner.history[when]["gpu_free_mib"] is None
        assert runner.history[when]["jobs"] == []
    for when, name in ((4, "first"), (10, "second")):
        assert runner.history[when]["gpu_free_mib"] == 16000
        assert runner.history[when]["current_job"] == name
        assert runner.history[when]["jobs"][0]["started"] == when


def test_missing_nvidia_smi_allows_one_job_at_a_time(runner, monkeypatch, capsys):
    monkeypatch.setattr(gpu_bridge.subprocess, "check_output", Mock(side_effect=FileNotFoundError))
    monkeypatch.setattr(gpu_bridge, "read_processes", lambda: {11: gpu_bridge.ProcStat(10, 1, 1)})
    _enqueue("first", submitted=-1)
    _enqueue("second")
    runner.run(5, exits={3: ("first", 0), 5: ("second", 0)})

    assert capsys.readouterr().err.count("warning") == 1
    for when, name in ((2, "first"), (3, "second")):
        state = runner.history[when]
        assert state["gpu_free_mib"] is None
        assert [job["id"] for job in state["jobs"]] == [name]
        assert state["jobs"][0]["gpu_mem_measured_mib"] is None
    assert _result("first")["cpu_mean_cores"] == 1 / 3


def test_memory_blocked_request_samples_every_two_seconds(runner, monkeypatch):
    samples = []

    def free_memory():
        samples.append(runner.clock.now)
        return 5023

    monkeypatch.setattr(gpu_bridge, "gpu_free_mib", free_memory)
    waiting = _enqueue("waiting")
    runner.run(20)
    assert waiting.exists() and not runner.processes
    assert samples == list(range(0, 21, 2))


def test_idle_sampling_and_heartbeat_cadence(runner, monkeypatch):
    free = Mock(return_value=16000)
    processes = Mock(return_value={})
    usage = Mock(return_value={})
    write = Mock(wraps=gpu_bridge._write_json_atomic)
    monkeypatch.setattr(gpu_bridge, "gpu_free_mib", free)
    monkeypatch.setattr(gpu_bridge, "read_processes", processes)
    monkeypatch.setattr(gpu_bridge, "gpu_usage_mib", usage)
    monkeypatch.setattr(gpu_bridge, "_write_json_atomic", write)
    runner.run(120)

    assert free.call_count == 5
    processes.assert_not_called()
    usage.assert_not_called()
    assert [call.args[1]["heartbeat"] for call in write.call_args_list] == list(range(0, 121, 2))


def test_request_after_long_idle_starts_on_same_pass_with_fresh_reading(runner, monkeypatch):
    samples = []

    def free_memory():
        samples.append(runner.clock.now)
        return 5024 if runner.clock.now == 45.5 else 5023

    monkeypatch.setattr(gpu_bridge, "gpu_free_mib", free_memory)
    runner.run(45.5, events={45.5: lambda: _enqueue("new")})
    assert samples == [0, 30, 45.5]
    assert runner.history[45.5]["jobs"][0]["started"] == 45.5


def test_heartbeat_on_start_and_finish_between_periodic_writes(runner):
    runner.run(1.5, events={0.5: lambda: _enqueue("short")}, exits={1: ("short", 0)})
    assert runner.history[0.5]["heartbeat"] == 0.5
    assert runner.history[0.5]["current_job"] == "short"
    assert runner.history[1]["heartbeat"] == 1
    assert runner.history[1]["jobs"] == []
    assert runner.history[1.5]["heartbeat"] == 1


def test_status_and_blocked_jobs_stay_in_queue(runner, monkeypatch, capsys):
    monkeypatch.setattr(gpu_bridge, "gpu_free_mib", lambda: 12000)
    monkeypatch.setattr(gpu_bridge, "read_processes", lambda: {11: gpu_bridge.ProcStat(10, 1, 1)})
    monkeypatch.setattr(gpu_bridge, "gpu_usage_mib", lambda: {11: 2300})
    _enqueue("loading", submitted=-3, gpu_mem_mib=6500)
    blocked = _enqueue("blocked", submitted=-2, gpu_mem_mib=6500, timeout_s=7200)
    _enqueue("backfill", submitted=-1)
    legacy = _enqueue("legacy")
    runner.run(2)
    assert set(gpu_bridge.REQUESTS.iterdir()) == {blocked, legacy}
    runner.clock.now = 10
    assert gpu_bridge.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "slots=2" in out and "gpu_free=12000 MiB" in out
    assert "running loading runtime=10s gpu=2300 MiB declared=6500 MiB pytest -q" in out
    assert "running backfill runtime=10s gpu=unknown declared=4000 MiB pytest -q" in out
    assert "queued=2" in out and "queued blocked declared=6500 MiB" in out
    assert "queued legacy declared=4000 MiB" in out


def test_admission_refreshes_free_memory_after_idle(runner, monkeypatch):
    # Another project claims memory between the idle sample and the new request.
    monkeypatch.setattr(gpu_bridge, "gpu_free_mib", lambda: 16000 if runner.clock.now == 0 else 5023)
    runner.run(4, events={3.5: lambda: _enqueue("waiting")})
    assert not runner.processes
    assert (gpu_bridge.REQUESTS / "waiting.json").exists()
    assert runner.history[4]["gpu_free_mib"] == 5023


def test_client_withdraws_between_selection_and_claim(runner, monkeypatch):
    withdrawn = _enqueue("withdrawn", submitted=-1)
    _enqueue("next")
    claim = gpu_bridge._claim

    def race(path):
        if path == withdrawn:
            path.unlink()
        return claim(path)

    monkeypatch.setattr(gpu_bridge, "_claim", race)
    runner.run(1, exits={1: ("next", 0)})
    assert set(runner.processes) == {"next"}
    assert not (gpu_bridge.RESULTS / "withdrawn.json").exists()
    assert _result("next")["exit_code"] == 0


def test_rejected_request_does_not_block_others(runner):
    _enqueue("bad", gpu_mem_mib=True)
    _enqueue("good")
    runner.run(1, exits={1: ("good", 0)})
    assert set(runner.processes) == {"good"}
    assert _result("good")["exit_code"] == 0
    result = _result("bad")
    assert result["exit_code"] == 2 and "gpu_mem_mib" in result["error"]
    for key in ("gpu_mem_declared_mib", "gpu_mem_peak_mib", "rss_peak_mib", "cpu_mean_cores"):
        assert result[key] is None
    assert not list(gpu_bridge.RUNNING.iterdir())


def test_status_old_server(bridge, capsys):
    state = {"pid": 123, "env": "wtw", "allow_net": False, "started": 0, "heartbeat": 0, "current_job": "old"}
    gpu_bridge.SERVER_FILE.write_text(json.dumps(state))
    _enqueue("legacy")
    assert gpu_bridge.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "pid 123 env=wtw net=off current=old queued=1" in out
    assert "slots=1" in out and "gpu_free=unknown" in out
    assert "queued legacy declared=4000 MiB" in out
