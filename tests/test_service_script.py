"""Service management scripts stay relocatable and clean up detached processes."""
from __future__ import annotations

import http.client
import importlib.util
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_FILES = ("start.bat", "stop.bat", "start.sh", "stop.sh", "scripts/service.py")


def _load_service():
    spec = importlib.util.spec_from_file_location("luna_service", ROOT / "scripts" / "service.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


service = _load_service()


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=10)
    return proc.pid


@pytest.mark.parametrize("name", SCRIPT_FILES)
def test_service_scripts_have_no_absolute_paths(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]", text)
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#!"))
    assert not re.search(r"/(?:Users|home|opt|usr)/", body)


def test_state_records_are_scoped_to_the_checkout(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "STATE_DIR", tmp_path)
    state = tmp_path / "backend.pid"

    state.write_text(json.dumps({"pid": _dead_pid(), "root": str(ROOT), "marker": "industrial_server.py"}), encoding="utf-8")
    assert service._inspect("backend") is None
    assert not state.exists()

    state.write_text(json.dumps({"pid": 1, "root": str(tmp_path), "marker": "industrial_server.py"}), encoding="utf-8")
    assert service._inspect("backend") is None
    assert not state.exists()


def test_port_open_detects_listener():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        host, port = server.getsockname()
        assert service._port_open(host, port)
    assert not service._port_open(host, port)


def test_spawn_and_terminate_detached_process(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "STATE_DIR", tmp_path)
    proc = service._spawn([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, "helper")
    try:
        assert service._alive(proc.pid)
    finally:
        stopped = service._terminate(proc.pid)
        proc.wait(timeout=10)
    assert stopped
    assert not service._alive(proc.pid)
    assert (tmp_path / "helper.out.log").exists()

@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "STATE_DIR", tmp_path / "service")
    monkeypatch.setenv("LUNA_AUTO_START_SEARCH", "0")
    return tmp_path


def _managed_backend(monkeypatch):
    process = Mock()
    process.pid = 1234
    process.status.return_value = service.psutil.STATUS_RUNNING
    process.is_running.return_value = True
    process.exe.return_value = sys.executable
    process.create_time.return_value = 12345.0
    process.cmdline.return_value = [sys.executable, "-u", str(service._entry("backend"))]
    monkeypatch.setattr(service.psutil, "Process", lambda pid: process)
    service._write_state("backend", dict(
        kind="backend", root=str(ROOT), host="127.0.0.1", port=9000,
        data_dir=str(ROOT / "data"), instance="a" * 32, pid=process.pid,
        **service._identity("backend", process),
    ))
    return process


@pytest.mark.parametrize("case", ["missing", "denied", "reused", "other_root", "other_exe", "legacy"])
def test_unverified_identity_blocks_even_forced_stop(isolated, monkeypatch, case):
    process = _managed_backend(monkeypatch)
    if case == "missing":
        process.cmdline.return_value = []
    elif case == "denied":
        process.cmdline.side_effect = service.psutil.AccessDenied(process.pid)
    elif case == "reused":
        process.create_time.return_value += 1
    elif case == "other_root":
        process.cmdline.return_value[-1] = str(isolated / "industrial_server.py")
    elif case == "other_exe":
        process.exe.return_value = str(isolated / "other")
    else:
        service._write_state("backend", dict(root=str(ROOT), pid=process.pid, marker="industrial_server.py"))
    terminate = Mock()
    monkeypatch.setattr(service, "_terminate", terminate)
    assert service.main(["stop", "--force"]) == 1
    terminate.assert_not_called()
    assert service._state_path("backend").is_file()


def test_busy_backend_keeps_frontend_and_state(isolated, monkeypatch):
    _managed_backend(monkeypatch)
    monkeypatch.setattr(service, "STOP_TIMEOUT", 0)
    terminate = Mock(return_value=True)
    monkeypatch.setattr(service, "_terminate", terminate)
    monkeypatch.setattr(service, "_port_open", lambda *_: False)
    assert service.main(["stop"]) == 1
    terminate.assert_not_called()
    assert service._state_path("backend").exists()
    assert service.main(["stop", "--force", "--port", "8000"]) == 1
    terminate.assert_not_called()
    assert service.main(["stop", "--force", "--backend-only"]) == 0
    terminate.assert_called_once()
    assert not service._state_path("backend").exists()


def test_start_lock_config_and_failure_short_circuit(isolated, monkeypatch):
    start = Mock(return_value=False)
    monkeypatch.setattr(service, "_start", start)
    service.STATE_DIR.mkdir()
    with service.exclusive_run(service.STATE_DIR / "service.lock") as locked:
        assert locked and service.main(["start"]) == 1
    assert service.main(["start", "--port", "0"]) == 1
    assert service.main(["start", "--frontend-port", "8000"]) == 1
    start.assert_not_called()
    assert service.main(["start"]) == 1
    assert [call.args[0] for call in start.call_args_list] == ["backend"]


def test_data_directory_change_and_frontend_only_proxy(isolated, monkeypatch):
    _managed_backend(monkeypatch)
    monkeypatch.setattr(service, "_healthy", lambda _: True)
    assert service.main(["start", "--backend-only", "--port", "9000"]) == 0
    assert service.main(["start", "--backend-only", "--port", "9000", "--data-dir", "other"]) == 1
    start = Mock(return_value=True)
    monkeypatch.setattr(service, "_start", start)
    assert service.main(["start", "--frontend-only"]) == 0
    assert service._config(*start.call_args.args)["proxy"] == "http://127.0.0.1:9000"


def test_health_requires_service_payload_and_instance(isolated, monkeypatch):
    response = Mock(status=200)
    response.getheader.return_value = "wrong"
    response.read.return_value = b'{"service":"luna-industrial","ok":true}'
    conn = Mock()
    conn.getresponse.return_value = response
    monkeypatch.setattr(service.http.client, "HTTPConnection", lambda *a, **kw: conn)
    state = dict(host="localhost", port=9999, kind="backend", instance="expected")
    assert not service._healthy(state)
    response.getheader.return_value = "expected"
    assert service._healthy(state)
    response.read.return_value = b'{"ok":true}'
    assert not service._healthy(state)


def test_live_custom_ports_and_graceful_stop(isolated):
    if not service.shutil.which("node") or not service._entry("frontend").exists():
        pytest.skip("requires local Vite and Node.js")
    with socket.socket() as a, socket.socket() as b:
        a.bind(("127.0.0.1", 0))
        b.bind(("127.0.0.1", 0))
        back, front = a.getsockname()[1], b.getsockname()[1]
    args = ["--port", str(back), "--frontend-port", str(front), "--data-dir", str(isolated / "test data")]
    try:
        assert service.main(["start", *args]) == 0
        state = service._read_state("backend")
        assert service.main(["start", *args]) == 0
        assert service._read_state("backend") == state
        assert service.main(["status"]) == 0
        conn = http.client.HTTPConnection("127.0.0.1", front, timeout=5)
        try:
            conn.request("GET", "/api/health")
            response = conn.getresponse()
            assert response.status == 200
            assert response.getheader("X-Luna-Instance") == state["instance"]
        finally:
            conn.close()
        assert service.main(["stop"]) == 0
        assert not any(service._port_open("127.0.0.1", port) for port in (front, back))
    finally:
        for name in ("backend", "frontend"):
            if service._state_path(name).exists():
                service._stop(name, True)

def test_service_busy_covers_other_users_jobs(isolated):
    from luna_industrial.industrial.server import build_app

    app = build_app(data_dir=isolated / "data")
    jobs = app.state.agent.jobs
    release = threading.Event()
    try:
        assert not app.state.service_busy()
        job = jobs.submit(lambda ctx: release.wait(5), owner="another-user", kind="test")
        assert app.state.service_busy()
        release.set()
        assert jobs.wait(job.id, timeout=5).status == "succeeded"
        assert not app.state.service_busy()
    finally:
        release.set()
        jobs.shutdown(wait=True)


def test_python_selection_priority(isolated, monkeypatch):
    monkeypatch.setattr(service, "ROOT", isolated)
    monkeypatch.delenv("LUNA_SERVICE_PYTHON", raising=False)
    assert service._configured_python() == Path(sys.executable)
    config = isolated / "scripts" / "service.local.json"
    config.parent.mkdir()
    target = isolated / "local env" / "python"
    target.parent.mkdir()
    target.touch()
    config.write_text(json.dumps({"python": "local env/python"}), encoding="utf-8-sig")
    assert service._configured_python() == target
    target.unlink()
    with pytest.raises(ValueError, match="找不到 Python"):
        service._configured_python()
    monkeypatch.setenv("LUNA_SERVICE_PYTHON", sys.executable)
    assert service._configured_python() == Path(sys.executable)


def test_service_reexec_preserves_arguments_and_failure_code(isolated, monkeypatch):
    target = isolated / "python"
    target.touch()
    monkeypatch.setenv("LUNA_SERVICE_PYTHON", str(target))
    monkeypatch.setattr(sys, "argv", ["service.py", "start", "--data-dir", "test data"])
    launch = Mock(return_value=7)
    monkeypatch.setattr(service.subprocess, "call", launch)
    with pytest.raises(SystemExit) as exc:
        service._select_environment()
    assert exc.value.code == 7
    assert launch.call_args.args[0] == [str(target), str(ROOT / "scripts" / "service.py"), *sys.argv[1:]]
    assert launch.call_args.kwargs["env"]["_LUNA_SERVICE_REEXEC"] == "1"


def test_missing_backend_dependency_prevents_spawn(isolated, monkeypatch, capsys):
    monkeypatch.setattr(service.importlib.util, "find_spec", lambda name: None if name == "httpx" else True)
    monkeypatch.setattr(service, "_spawn", lambda *args, **kwargs: pytest.fail("unexpected spawn"))
    assert service.main(["start", "--backend-only"]) == 1
    error = capsys.readouterr().err
    assert sys.executable in error and "httpx" in error and "requirements.txt" in error
