"""托管内置联网搜索服务（luna-search-mcp）：随工作台自动拉起，退出时一并停止。

只管理内置本机服务（127.0.0.1:8765 / luna-search-mcp）：启动命令固定、不接受外部输入，
也不对公网暴露“启动进程”的接口。任何失败只记录状态与日志尾行，不抛出到主流程——
搜索只是可选增强，失败不影响对话、视觉、训练等主体功能。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from ..engine.process_guard import attach_kill_on_close, release_process_handle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "luna-search-mcp" / "server.py"
KEY_FILE = PROJECT_ROOT / "api_key_tavily.json"
URL = "http://127.0.0.1:8765/mcp"
READY_TIMEOUT = 10.0


def _valid_key(key: str) -> bool:
    """与 luna-search-mcp 一致：密钥必须能原样放进 ASCII HTTP 头。"""
    return all("!" <= ch <= "~" for ch in key)


def tavily_key_available(key_file: Path | None = None) -> tuple[bool, str]:
    """非交互拉起前的密钥预检；错误信息不回显密钥值。"""
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if key:
        if not _valid_key(key):
            return False, "TAVILY_API_KEY 含非法字符（非 ASCII、空白或控制字符）"
        return True, ""
    path = key_file or KEY_FILE
    if not path.is_file():
        return False, "未配置 Tavily 密钥：请设置 TAVILY_API_KEY 或创建 api_key_tavily.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))["keys"]["tavily"]
    except (OSError, ValueError, KeyError, TypeError):
        return False, "api_key_tavily.json 格式错误（需要 keys.tavily）"
    if not isinstance(value, str) or not value.strip():
        return False, "api_key_tavily.json 中 keys.tavily 缺失或为空"
    if not _valid_key(value.strip()):
        return False, "api_key_tavily.json 中的密钥含非法字符"
    return True, ""


def probe_search(url: str = URL, timeout: float = 0.8) -> str | None:
    """探测本机搜索服务：ok=是 luna-search-mcp，occupied=端口被其他程序占用，None=无服务。"""
    try:
        import httpx
    except ImportError:
        return None
    payload = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                          "clientInfo": {"name": "luna-iva", "version": "0.1.0"}}}
    headers = {"Accept": "application/json, text/event-stream"}
    token = os.getenv("LUNA_SEARCH_TOKEN", "")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            response = client.post(url, json=payload, headers=headers)
    except Exception:  # noqa: BLE001 - 连接被拒/超时都视为没有服务
        return None
    if response.status_code != 200:
        return "occupied"
    try:
        body = response.json()
    except ValueError:
        return "occupied"
    result = body.get("result") if isinstance(body, dict) else None
    info = result.get("serverInfo") if isinstance(result, dict) else None
    return "ok" if isinstance(info, dict) and info.get("name") == "luna-search-mcp" else "occupied"


class SearchService:
    """自动拉起并持有内置搜索子进程（最多一个）。

    状态：stopped / starting / running / external / failed / disabled。
    只有本实例拉起的子进程会被 stop() 终止；外部已在运行的实例只标记为 external。
    """

    def __init__(
        self,
        *,
        script: Path | None = None,
        url: str = URL,
        key_file: Path | None = None,
        probe: Callable[[], str | None] | None = None,
        spawn: Callable[[list[str], Path], Any] | None = None,
        ready_timeout: float = READY_TIMEOUT,
        on_ready: Callable[[], None] | None = None,
        external_check_interval: float = 5.0,
    ):
        self._script = script or SCRIPT
        self._url = url
        self._key_file = key_file
        self._probe = probe or (lambda: probe_search(self._url))
        self._spawn = spawn or self._default_spawn
        self._ready_timeout = ready_timeout
        self._on_ready = on_ready
        self._external_check_interval = max(0.0, float(external_check_interval))
        self._last_external_check = 0.0
        self._lock = threading.RLock()
        self._state = "stopped"
        self._failure_code = ""
        self._detail = ""
        self._proc: Any = None
        self._reader: threading.Thread | None = None
        self._tail: deque[str] = deque(maxlen=20)
        self._thread: threading.Thread | None = None
        # 每次 start/stop 递增；线程发现代号失效即放弃后续动作，避免与 stop() 竞态留下子进程
        self._generation = 0

    # ---------- 对外接口 ----------

    def auto_start(self) -> None:
        """工作台启动时调用：按环境变量开关异步拉起，不阻塞调用方。"""
        if os.getenv("LUNA_AUTO_START_SEARCH", "1").strip() == "0":
            self._set("disabled", "已通过 LUNA_AUTO_START_SEARCH=0 关闭自动启动")
            return
        self.start_async()

    def start_async(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            if self._state in ("running", "external"):
                return
            self._generation += 1
            generation = self._generation
            self._set("starting", "正在启动搜索服务")
            self._thread = threading.Thread(
                target=self._run, args=(generation,), name="luna-search-autostart", daemon=True
            )
            self._thread.start()

    def wait(self, timeout: float | None = None) -> None:
        """等待启动流程结束（测试与收尾用）。"""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def stop(self, timeout: float = 5.0) -> None:
        """只终止本实例拉起的子进程；外部实例不动。失败静默。可再次 start。"""
        with self._lock:
            self._generation += 1
            proc, self._proc = self._proc, None
            thread = self._thread
            if proc is not None or self._state == "starting":
                self._set("stopped", "搜索服务已停止")
        # 旧线程在 spawn 返回时自行清理尚未登记的进程，不能清理新一轮的进程。
        if proc is not None:
            self._terminate(proc, timeout)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    def observed_state(self) -> str:
        """Report the supervisor's view without probing the external service."""
        with self._lock:
            if self._state == "running" and self._proc is not None and self._proc.poll() is not None:
                return "failed"
            return self._state

    def diagnostic_snapshot(self) -> dict[str, Any]:
        """Local preflight and last failure, never logs, credentials or a network probe."""
        with self._lock:
            state = self.observed_state()
            code = "process_exited" if state != self._state else self._failure_code
        result = {"supervisor_state": state, "failure_code": code}
        if state != "external":
            result["script_present"] = Path(self._script).is_file()
            result["key_preflight"] = tavily_key_available(self._key_file)[0]
        return result

    def status(self) -> dict[str, Any]:
        with self._lock:
            generation = self._generation
            proc = self._proc
            if self._state == "running" and proc is not None and proc.poll() is not None:
                self._proc = None
                release_process_handle(proc)
                self._set("failed", self._exit_detail(), code="process_exited")
            check = self._state == "external" and self._external_check_due()
        if check and self._probe() != "ok":
            with self._lock:
                if self._generation == generation and self._state == "external":
                    self._set("stopped", "外部搜索服务已离线")
        with self._lock:
            return {
                "state": self._state,
                "detail": self._detail,
                "pid": getattr(self._proc, "pid", None) if self._state == "running" else None,
            }

    # ---------- 内部实现 ----------

    def _set(self, state: str, detail: str = "", *, code: str = "") -> None:
        with self._lock:
            self._state = state
            self._failure_code = code
            self._detail = detail

    def _current(self, generation: int) -> bool:
        with self._lock:
            return self._generation == generation

    def _external_check_due(self) -> bool:
        if self._external_check_interval <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            if now - self._last_external_check < self._external_check_interval:
                return False
            self._last_external_check = now
            return True

    def _default_spawn(self, cmd: list[str], cwd: Path) -> Any:
        kwargs: dict[str, Any] = dict(
            cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        if os.name == "nt":
            # 新进程组不接收控制台 Ctrl+C：退出统一由 stop() / Job 兜底负责
            kwargs["creationflags"] = (subprocess.CREATE_NO_WINDOW
                                       | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        proc = subprocess.Popen(cmd, **kwargs)
        attach_kill_on_close(proc)
        return proc

    def _read_output(self, proc: Any) -> None:
        stream = getattr(proc, "stdout", None)
        if stream is None:
            return
        try:
            for line in stream:
                text = str(line).strip()
                if text:
                    self._tail.append(text)
        except Exception:  # noqa: BLE001
            return

    def _exit_detail(self) -> str:
        reader = self._reader
        if reader is not None and reader.is_alive():
            reader.join(0.5)
        tail = [line for line in self._tail if line]
        if tail:
            return "搜索服务进程已退出：" + tail[-1][:200]
        return "搜索服务进程异常退出"

    def _run(self, generation: int) -> None:
        try:
            if not self._current(generation):
                return
            # 1) 已有服务在跑：只标记 external，不重复拉起、也不接管
            found = self._probe()
            with self._lock:
                if self._generation != generation:
                    return
                if found == "occupied":
                    self._set("failed", "端口 8765 被其他程序占用，无法启动搜索服务", code="port_occupied")
                    return
                if found == "ok":
                    self._set("external", "搜索服务已由外部启动")
                    self._last_external_check = time.monotonic()
            if found == "ok":
                self._notify_ready()
                return
            # 2) 密钥与脚本预检：缺失时不拉起子进程
            key_ok, key_detail = tavily_key_available(self._key_file)
            with self._lock:
                if self._generation != generation:
                    return
                if not key_ok or not Path(self._script).is_file():
                    self._set("failed", key_detail or "缺少 luna-search-mcp/server.py",
                              code="key_preflight_failed" if not key_ok else "script_missing")
                    return
            # 3) 拉起子进程并等待 MCP initialize 就绪
            proc = self._spawn([sys.executable, str(self._script)], PROJECT_ROOT)
            reader = threading.Thread(target=self._read_output, args=(proc,),
                                      name="luna-search-log", daemon=True)
            reader.start()
            with self._lock:
                current = self._generation == generation
                if current:
                    self._proc = proc
                    self._reader = reader
            if not current:  # stop() 在 spawn 期间接管：终止刚拉起的进程，不留孤儿
                self._terminate(proc)
                return
            deadline = time.monotonic() + self._ready_timeout
            while time.monotonic() < deadline:
                with self._lock:
                    owned = self._generation == generation and self._proc is proc
                if not owned:  # stop() 已接管清理
                    return
                if proc.poll() is not None:
                    with self._lock:
                        still_mine = self._generation == generation and self._proc is proc
                        if still_mine:
                            self._proc = None
                    if still_mine:
                        release_process_handle(proc)
                        with self._lock:
                            if self._generation == generation:
                                self._set("failed", self._exit_detail(), code="process_exited")
                    return
                if self._probe() == "ok":
                    with self._lock:
                        if self._generation != generation or self._proc is not proc:
                            return
                        self._set("running", "已由工作台启动")
                    self._notify_ready()
                    return
                time.sleep(0.25)
            with self._lock:
                if self._generation != generation or self._proc is not proc:
                    return
                self._proc = None
                self._set("failed", "搜索服务启动超时", code="startup_timeout")
            self._terminate(proc)
        except Exception as exc:  # noqa: BLE001 - 任何失败只记录状态，不影响主服务
            with self._lock:
                if self._generation != generation:
                    return
                owned_proc, self._proc = self._proc, None
                self._set("failed", f"{type(exc).__name__}: {exc}", code="startup_exception")
            if owned_proc is not None:
                self._terminate(owned_proc)

    def _terminate(self, proc: Any, timeout: float = 3.0) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=timeout)
                except Exception:  # noqa: BLE001
                    proc.kill()
        except Exception:  # noqa: BLE001
            pass
        finally:
            release_process_handle(proc)

    def _notify_ready(self) -> None:
        callback = self._on_ready
        if callback is None:
            return
        try:
            callback()
        except Exception:  # noqa: BLE001 - 刷新 MCP 失败不影响服务本身
            pass
