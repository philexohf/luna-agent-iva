"""内置搜索服务托管：自动拉起、并发探活、随工作台退出与失败隔离。"""

from __future__ import annotations

import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from _fakes import FakeLLM
from luna_industrial.industrial.mcp.client import MCPServer
from luna_industrial.industrial.search_service import (
    PROJECT_ROOT,
    SearchService,
    probe_search,
    tavily_key_available,
)
from luna_industrial.industrial.server import build_app


class FakeProc:
    def __init__(self, *, exit_code: int | None = None, lines: tuple[str, ...] = ()):
        self.pid = 4321
        self._exit_code = exit_code
        self.stdout = io.StringIO("".join(f"{line}\n" for line in lines)) if lines else None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._exit_code

    def terminate(self) -> None:
        self.terminated = True
        if self._exit_code is None:
            self._exit_code = 0

    def kill(self) -> None:
        self.killed = True
        self._exit_code = -9

    def wait(self, timeout: float | None = None) -> int:
        return self._exit_code if self._exit_code is not None else 0


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("LUNA_AUTO_START_SEARCH", "TAVILY_API_KEY", "LUNA_SEARCH_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def _key_file(tmp_path: Path) -> Path:
    path = tmp_path / "api_key_tavily.json"
    path.write_text('{"keys":{"tavily":"tvly-file-test"}}', encoding="utf-8")
    return path


def test_external_instance_is_neither_spawned_nor_stopped(tmp_path):
    spawned: list[list[str]] = []
    ready: list[bool] = []
    svc = SearchService(
        probe=lambda: "ok",
        spawn=lambda cmd, cwd: spawned.append(cmd) or FakeProc(),
        key_file=tmp_path / "missing.json",
        on_ready=lambda: ready.append(True),
    )
    svc.auto_start()
    svc.wait(3)
    assert svc.status() == {"state": "external", "detail": "搜索服务已由外部启动", "pid": None}
    assert svc.diagnostic_snapshot() == {"supervisor_state": "external", "failure_code": ""}
    assert ready == [True]  # 外部实例就绪也要刷新 MCP 工具列表
    svc.stop()
    assert svc.status()["state"] == "external"
    assert not spawned


def test_external_offline_detected_by_status(tmp_path):
    state = {"online": True}
    svc = SearchService(
        probe=lambda: "ok" if state["online"] else None,
        spawn=lambda cmd, cwd: FakeProc(),
        key_file=_key_file(tmp_path),
        external_check_interval=0,
    )
    svc.auto_start()
    svc.wait(3)
    assert svc.status()["state"] == "external"
    state["online"] = False
    status = svc.status()
    assert status["state"] == "stopped"
    assert status["detail"] == "外部搜索服务已离线"


def test_occupied_port_reports_failure(tmp_path):
    spawned: list[list[str]] = []
    svc = SearchService(
        probe=lambda: "occupied",
        spawn=lambda cmd, cwd: spawned.append(cmd) or FakeProc(),
        key_file=_key_file(tmp_path),
    )
    svc.auto_start()
    svc.wait(3)
    status = svc.status()
    assert status["state"] == "failed" and "占用" in status["detail"]
    assert not spawned


def test_missing_key_prevents_spawn(tmp_path):
    spawned: list[list[str]] = []
    svc = SearchService(
        probe=lambda: None,
        spawn=lambda cmd, cwd: spawned.append(cmd) or FakeProc(),
        key_file=tmp_path / "missing.json",
    )
    svc.auto_start()
    svc.wait(3)
    status = svc.status()
    assert status["state"] == "failed" and "Tavily 密钥" in status["detail"]
    assert not spawned


def test_disabled_via_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("LUNA_AUTO_START_SEARCH", "0")
    spawned: list[list[str]] = []
    svc = SearchService(
        probe=lambda: None,
        spawn=lambda cmd, cwd: spawned.append(cmd) or FakeProc(),
        key_file=_key_file(tmp_path),
    )
    svc.auto_start()
    assert svc.status()["state"] == "disabled"
    assert not spawned


def test_auto_start_runs_owned_process_then_stop(monkeypatch, tmp_path):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env-test")
    calls = {"n": 0}

    def probe():
        calls["n"] += 1
        return None if calls["n"] == 1 else "ok"

    proc = FakeProc()
    spawned: list[tuple[list[str], Path]] = []
    ready: list[bool] = []
    svc = SearchService(
        probe=probe,
        spawn=lambda cmd, cwd: spawned.append((cmd, cwd)) or proc,
        ready_timeout=2,
        on_ready=lambda: ready.append(True),
    )
    svc.auto_start()
    svc.wait(3)
    assert svc.status() == {"state": "running", "detail": "已由工作台启动", "pid": 4321}
    assert spawned == [([sys.executable, str(PROJECT_ROOT / "luna-search-mcp" / "server.py")], PROJECT_ROOT)]
    assert ready == [True]
    svc.stop()
    assert proc.terminated
    assert svc.status() == {"state": "stopped", "detail": "搜索服务已停止", "pid": None}


def test_startup_timeout_terminates_process(tmp_path):
    proc = FakeProc()
    svc = SearchService(
        probe=lambda: None,
        spawn=lambda cmd, cwd: proc,
        key_file=_key_file(tmp_path),
        ready_timeout=0.3,
    )
    svc.auto_start()
    svc.wait(3)
    status = svc.status()
    assert status["state"] == "failed" and "超时" in status["detail"]
    assert svc.diagnostic_snapshot()["failure_code"] == "startup_timeout"
    assert proc.terminated


def test_process_exit_during_startup_reports_output(tmp_path):
    proc = FakeProc(exit_code=1, lines=("boom: missing token",))
    svc = SearchService(
        probe=lambda: None,
        spawn=lambda cmd, cwd: proc,
        key_file=_key_file(tmp_path),
        ready_timeout=2,
    )
    svc.auto_start()
    svc.wait(3)
    status = svc.status()
    assert status["state"] == "failed"
    assert "boom: missing token" in status["detail"]
    snapshot = svc.diagnostic_snapshot()
    assert snapshot["failure_code"] == "process_exited"
    assert "boom" not in str(snapshot)


def test_stop_during_spawn_terminates_new_process(tmp_path):
    entered = threading.Event()
    gate = threading.Event()
    proc = FakeProc()

    def spawn(cmd, cwd):
        entered.set()
        gate.wait(3)
        return proc

    svc = SearchService(
        probe=lambda: None,
        spawn=spawn,
        key_file=_key_file(tmp_path),
        ready_timeout=2,
    )
    svc.auto_start()
    assert entered.wait(2)
    stopper = threading.Thread(target=svc.stop, kwargs={"timeout": 3})
    stopper.start()
    time.sleep(0.05)
    gate.set()
    stopper.join(4)
    assert not stopper.is_alive()
    assert proc.terminated
    assert svc.status()["state"] == "stopped"


def test_restart_after_stop(tmp_path):
    seq = iter([None, "ok", None, "ok"])
    procs: list[FakeProc] = []

    def spawn(cmd, cwd):
        proc = FakeProc()
        procs.append(proc)
        return proc

    svc = SearchService(
        probe=lambda: next(seq),
        spawn=spawn,
        key_file=_key_file(tmp_path),
        ready_timeout=2,
    )
    svc.auto_start()
    svc.wait(3)
    assert svc.status()["state"] == "running"
    svc.stop()
    assert procs[0].terminated and svc.status()["state"] == "stopped"
    svc.auto_start()
    svc.wait(3)
    assert svc.status()["state"] == "running"
    assert len(procs) == 2
    svc.stop()
    assert procs[1].terminated


def test_unexpected_exit_marks_failed(tmp_path):
    calls = {"n": 0}

    def probe():
        calls["n"] += 1
        return None if calls["n"] == 1 else "ok"

    proc = FakeProc()
    svc = SearchService(
        probe=probe,
        spawn=lambda cmd, cwd: proc,
        key_file=_key_file(tmp_path),
        ready_timeout=2,
    )
    svc.auto_start()
    svc.wait(3)
    assert svc.status()["state"] == "running"
    proc._exit_code = 3
    status = svc.status()
    assert status["state"] == "failed" and status["pid"] is None
    assert status["detail"] == "搜索服务进程异常退出"


def test_tavily_key_precheck_never_echoes_secret(monkeypatch, tmp_path):
    path = tmp_path / "api_key_tavily.json"
    assert tavily_key_available(path) == (False, "未配置 Tavily 密钥：请设置 TAVILY_API_KEY 或创建 api_key_tavily.json")
    path.write_text('{"keys":{"tavily":""}}', encoding="utf-8")
    assert tavily_key_available(path)[0] is False
    path.write_text('{"keys":{"tavily":123}}', encoding="utf-8")
    assert tavily_key_available(path) == (False, "api_key_tavily.json 中 keys.tavily 缺失或为空")
    path.write_text("not json", encoding="utf-8")
    assert "格式错误" in tavily_key_available(path)[1]
    path.write_text('{"keys":{"tavily":"tvly-file-test"}}', encoding="utf-8")
    assert tavily_key_available(path) == (True, "")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-中文")
    ok, detail = tavily_key_available(path)
    assert ok is False and "TAVILY_API_KEY" in detail and "tvly-中文" not in detail
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env-test")
    assert tavily_key_available(path) == (True, "")


class _InitializeHandler(BaseHTTPRequestHandler):
    server_name = "luna-search-mcp"

    def do_POST(self):  # noqa: N802 - http.server hook
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        body = json.dumps({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"serverInfo": {"name": self.server_name}},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        return


def _serve(name: str) -> tuple[ThreadingHTTPServer, str]:
    handler = type("_Handler", (_InitializeHandler,), {"server_name": name})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/mcp"


def test_probe_search_recognizes_luna_service():
    server, url = _serve("luna-search-mcp")
    try:
        assert probe_search(url, timeout=1.0) == "ok"
    finally:
        server.shutdown()
        server.server_close()


def test_probe_search_flags_other_program():
    server, url = _serve("something-else")
    try:
        assert probe_search(url, timeout=1.0) == "occupied"
    finally:
        server.shutdown()
        server.server_close()


def test_mcp_endpoint_reports_search_service_status(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    client = TestClient(app)
    payload = client.get("/api/mcp").json()
    assert client.get("/api/mcp/search/status").json() == payload["service"]
    assert payload["servers"] == []
    assert payload["service"] == {"state": "stopped", "detail": "", "pid": None}


class _RecordingService:
    def __init__(self):
        self.started = 0
        self.stopped = 0

    def auto_start(self) -> None:
        self.started += 1

    def stop(self, timeout: float = 5.0) -> None:
        self.stopped += 1


def test_lifespan_starts_and_stops_search_service(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]), auto_start_search=True)
    app.state.agent.mcp.upsert(MCPServer("luna_search", "luna_search", "http://127.0.0.1:8765/mcp"))
    recording = _RecordingService()
    app.state.search_service = recording
    with TestClient(app):
        assert recording.started == 1
    assert recording.stopped == 1

    app2 = build_app(data_dir=tmp_path / "data2", llm=FakeLLM([]), auto_start_search=True)
    recording2 = _RecordingService()
    app2.state.search_service = recording2
    with TestClient(app2):
        assert recording2.started == 0
    assert recording2.stopped == 1

    app3 = build_app(data_dir=tmp_path / "data3", llm=FakeLLM([]), auto_start_search=True)
    app3.state.agent.mcp.upsert(MCPServer("luna_search", "luna_search", "http://192.168.1.10:9000/mcp"))
    recording3 = _RecordingService()
    app3.state.search_service = recording3
    with TestClient(app3):
        assert recording3.started == 0
    assert recording3.stopped == 1


def _recording_app(tmp_path: Path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]), auto_start_search=True)
    recording = _RecordingService()
    app.state.search_service = recording
    return app, recording


def test_upsert_local_search_starts_and_disable_stops(tmp_path):
    app, recording = _recording_app(tmp_path)
    client = TestClient(app)
    body = {"id": "luna_search", "name": "luna_search", "url": "http://127.0.0.1:8765/mcp",
            "transport": "streamable_http", "enabled": True}
    assert client.post("/api/mcp", json=body).status_code == 200
    assert recording.started == 1 and recording.stopped == 0
    body["enabled"] = False
    assert client.post("/api/mcp", json=body).status_code == 200
    assert recording.stopped == 1
    assert client.delete("/api/mcp/luna_search").status_code == 200
    assert recording.stopped == 2


def test_remote_search_config_never_starts_local_service(tmp_path):
    app, recording = _recording_app(tmp_path)
    client = TestClient(app)
    remote = {"id": "luna_search", "name": "luna_search", "url": "http://192.168.1.10:9000/mcp",
              "transport": "streamable_http", "enabled": True}
    assert client.post("/api/mcp", json=remote).status_code == 200
    assert recording.started == 0
    assert recording.stopped == 1


@pytest.mark.parametrize("body", [{"result": None}, {"result": {"serverInfo": []}}, [], {"result": 1}])
def test_probe_rejects_malformed_initialize(monkeypatch, body):
    import httpx
    monkeypatch.setattr(httpx.Client, "post", lambda *a, **kw: httpx.Response(200, json=body))
    assert probe_search() == "occupied"


def test_late_probe_cannot_resurrect_stopped_service(tmp_path):
    entered, resume = threading.Event(), threading.Event()
    calls, ready = [], []
    proc = FakeProc()

    def probe():
        calls.append(1)
        if len(calls) == 1:
            return None
        entered.set()
        resume.wait(3)
        return "ok"

    svc = SearchService(probe=probe, spawn=lambda *_: proc, key_file=_key_file(tmp_path),
                        on_ready=lambda: ready.append(True))
    svc.auto_start()
    assert entered.wait(2)
    svc.stop(timeout=0.01)
    resume.set()
    svc.wait(3)
    assert proc.terminated and not ready
    assert svc.status()["state"] == "stopped"
    svc.auto_start()
    svc.wait(3)
    assert svc.status()["state"] == "external" and ready == [True]
