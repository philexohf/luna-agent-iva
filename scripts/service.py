#!/usr/bin/env python3
"""Start, stop and inspect the local backend and frontend services.

Every path is resolved from this file, so the checkout can be copied to
another directory or machine without editing the scripts. Runtime state and
logs are written to logs/service/ next to the repository root.
"""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _configured_python() -> Path:
    value = os.environ.get("LUNA_SERVICE_PYTHON")
    config = ROOT / "scripts" / "service.local.json"
    if not value and config.is_file():
        data = json.loads(config.read_text(encoding="utf-8-sig"))
        value = data.get("python") if isinstance(data, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("scripts/service.local.json 的 python 字段应为解释器路径")
    if not value:
        return Path(sys.executable)
    # Keep the venv executable path even when it is a symlink.
    path = ROOT / Path(value).expanduser()
    if not path.is_file():
        raise ValueError(f"找不到 Python：{path}，请检查 LUNA_SERVICE_PYTHON 或 scripts/service.local.json")
    return path


def _select_environment() -> None:
    try:
        python = _configured_python()
    except (ValueError, OSError) as exc:
        sys.exit(f"启停脚本配置错误：{exc}")
    if python == Path(sys.executable):
        return
    env = dict(os.environ, _LUNA_SERVICE_REEXEC="1")
    # Use the selected environment for child tools and Windows Conda DLLs too.
    dirs = [python.parent]
    if os.name == "nt":
        dirs.extend([python.parent / "Library" / "bin", python.parent / "Scripts"])
    env["PATH"] = os.pathsep.join([*map(str, dirs), env.get("PATH", "")])
    env.pop("PYTHONHOME", None)
    command = [str(python), str(Path(__file__).resolve()), *sys.argv[1:]]
    try:
        sys.exit(subprocess.call(command, env=env, cwd=ROOT))
    except OSError as exc:
        sys.exit(f"无法启动 {python}：{exc}")


if __name__ == "__main__" and not os.environ.pop("_LUNA_SERVICE_REEXEC", None):
    _select_environment()


try:
    import psutil
except ImportError:
    sys.exit(f'当前解释器缺少 psutil，请运行 "{sys.executable}" -m pip install -r requirements.txt')

sys.path.insert(0, str(ROOT))
from engine.workflow import exclusive_run

STATE_DIR = ROOT / "logs" / "service"
BACKEND_MARKER = "industrial_server.py"
FRONTEND_MARKER = "vite.js"
READY_TIMEOUT = 30.0
STOP_TIMEOUT = 8.0


class ServiceError(RuntimeError):
    """State cannot be verified safely."""


def _state_path(name: str) -> Path:
    return STATE_DIR / f"{name}.pid"


def _log_paths(name: str) -> tuple[Path, Path]:
    return STATE_DIR / f"{name}.out.log", STATE_DIR / f"{name}.err.log"


def _display(host: str, port: int) -> str:
    visible = _target(host)
    if ":" in visible:
        visible = f"[{visible}]"
    return f"http://{visible}:{port}/"


def _relative(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _read_state(name: str) -> dict[str, Any] | None:
    try:
        data = json.loads(_state_path(name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ServiceError(f"{name} 状态文件不可读，已保留原文件。") from exc
    if not isinstance(data, dict):
        raise ServiceError(f"{name} 状态文件格式错误。")
    return data


def _write_state(name: str, data: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = _state_path(name)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _drop_state(name: str) -> None:
    _state_path(name).unlink(missing_ok=True)


def _same_root(state: dict[str, Any]) -> bool:
    recorded = state.get("root")
    if not isinstance(recorded, str):
        return False
    return os.path.normcase(os.path.abspath(recorded)) == os.path.normcase(str(ROOT))


def _alive(pid: int) -> bool:
    try:
        return pid > 0 and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _entry(name: str) -> Path:
    if name == "backend":
        return ROOT / BACKEND_MARKER
    return ROOT / "frontend" / "node_modules" / "vite" / "bin" / FRONTEND_MARKER


def _identity(name: str, process: psutil.Process) -> dict[str, Any]:
    args = process.cmdline()
    index = 2 if name == "backend" else 1
    if (len(args) <= index or (index == 2 and args[1] != "-u")
            or not Path(args[index]).is_absolute()
            or Path(args[index]).resolve() != _entry(name).resolve()):
        raise ServiceError(f"{name} 入口路径不匹配，拒绝操作。")
    return dict(created=process.create_time(), exe=os.path.normcase(process.exe()),
                entry=str(_entry(name).resolve()))


def _owned_process(name: str, state: dict[str, Any]) -> psutil.Process:
    process = psutil.Process(state["pid"])
    instance = state.get("instance")
    if (state.get("kind") != name or not _same_root(state)
            or not isinstance(instance, str) or len(instance) != 32
            or any(c not in "0123456789abcdef" for c in instance)):
        raise ServiceError(f"{name} 缺少可信启动记录，请手动核对并停止旧进程。")
    actual = _identity(name, process)
    if any(state.get(k) != value for k, value in actual.items()) or not process.is_running():
        raise ServiceError(f"{name} 进程身份已变化，拒绝操作。")
    if (type(state.get("port")) is not int or not 1 <= state["port"] <= 65535
            or not isinstance(state.get("host"), str)):
        raise ServiceError(f"{name} 启动记录地址无效。")
    return process


def _inspect(name: str) -> dict[str, Any] | None:
    state = _read_state(name)
    if state is None:
        return None
    pid = state.get("pid")
    if not _same_root(state) or type(pid) is not int or not 0 < pid <= 0x7fffffff or not _alive(pid):
        _drop_state(name)
        return None
    _owned_process(name, state)
    return state


def _target(host: str) -> str:
    if host == "::":
        return "::1"
    return "127.0.0.1" if host in {"", "0.0.0.0"} else host


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((_target(host), port), timeout=0.3):
            return True
    except OSError:
        return False


def _healthy(state: dict[str, Any]) -> bool:
    conn = http.client.HTTPConnection(_target(state["host"]), state["port"], timeout=1)
    try:
        backend = state["kind"] == "backend"
        conn.request("GET", "/api/health" if backend else "/@vite/client")
        response = conn.getresponse()
        if response.status != 200 or response.getheader("X-Luna-Instance") != state["instance"]:
            return False
        if backend:
            data = json.loads(response.read(4096))
            return isinstance(data, dict) and data.get("ok") is True and data.get("service") == "luna-industrial"
        return "javascript" in response.getheader("Content-Type", "").lower()
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        conn.close()


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _print_log_tail(path: Path, offset: int, limit: int = 8) -> None:
    try:
        with path.open("rb") as stream:
            stream.seek(max(offset, _size(path) - 16384))
            data = stream.read()
    except OSError:
        return
    lines = [line.rstrip() for line in data.decode("utf-8", "replace").splitlines() if line.strip()]
    if lines:
        print("  错误日志最后几行：")
        for line in lines[-limit:]:
            print(f"    {line}")


def _spawn(command: list[str], cwd: Path, name: str, *, env=None) -> subprocess.Popen:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    out_path, err_path = _log_paths(name)
    with open(out_path, "ab") as out, open(err_path, "ab") as err:
        kwargs: dict[str, Any] = {
            "cwd": str(cwd),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": out,
            "stderr": err,
            "close_fds": True,
        }
        if os.name == "nt":
            kwargs["creationflags"] = (
                getattr(subprocess, "DETACHED_PROCESS", 0)
                | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            kwargs["start_new_session"] = True
        return subprocess.Popen(command, **kwargs)


def _terminate(process: psutil.Process | int, timeout: float = STOP_TIMEOUT) -> bool:
    """Only for failed startup or explicit force. Never signal an entire process group."""
    try:
        if isinstance(process, int):
            process = psutil.Process(process)
        children = process.children(recursive=True)
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        process.kill()
        _, alive = psutil.wait_procs([process, *children], timeout=timeout)
        return not alive
    except psutil.NoSuchProcess:
        return True


def _config(name: str, args: argparse.Namespace) -> dict[str, Any]:
    config = dict(kind=name, root=str(ROOT), host=args.host)
    if name == "backend":
        config.update(port=args.port, data_dir=str((ROOT / args.data_dir).resolve()))
    else:
        config.update(port=args.frontend_port, proxy=_display(getattr(args, "proxy_host", args.host), args.port).rstrip("/"))
    return config


def _start(name: str, args: argparse.Namespace) -> bool | None:
    config = _config(name, args)
    old = _inspect(name)
    if old:
        if any(old.get(k) != v for k, v in config.items()):
            raise ServiceError(f"{name} 监听地址、数据目录或代理配置不同，请先停止旧服务。")
        if not _healthy(old):
            raise ServiceError(f"{name} 进程存在但健康检查失败，请检查日志。")
        print(f"{name} 已在运行：{_display(old['host'], old['port'])}")
        return True

    host, port = config["host"], config["port"]
    instance = uuid.uuid4().hex
    env = dict(os.environ, LUNA_SERVICE_INSTANCE=instance, LUNA_SERVICE_DIR=str(STATE_DIR))
    if name == "backend":
        required = ("httpx", "openai", "fastapi", "uvicorn", "pydantic", "multipart", "yaml")
        missing = [module for module in required if importlib.util.find_spec(module) is None]
        if missing:
            raise ServiceError(
                f"Python {sys.executable} 缺少后端依赖：{', '.join(missing)}。"
                f'请指定已安装依赖的解释器，或运行 "{sys.executable}" -m pip install -r requirements.txt'
            )
        cwd = ROOT
        command = [sys.executable, "-u", str(_entry(name)), "--host", host,
                   "--port", str(port), "--data-dir", config["data_dir"]]
    else:
        node = shutil.which("node")
        if not node or not _entry(name).is_file():
            print("缺少 Node.js 或 frontend/node_modules，跳过前端。")
            return None
        cwd = ROOT / "frontend"
        env["LUNA_BACKEND_URL"] = config["proxy"]
        command = [node, str(_entry(name)), "--host", host, "--port", str(port), "--strictPort"]
    if _port_open(host, port):
        raise ServiceError(f"端口 {port} 已被占用，未启动 {name}。")
    out, err = _log_paths(name)
    offset = _size(err)
    proc = _spawn(command, cwd, name, env=env)
    process = None
    try:
        process = psutil.Process(proc.pid)
        state = dict(config, pid=proc.pid, instance=instance, **_identity(name, process))
        _write_state(name, state)
        deadline = time.monotonic() + READY_TIMEOUT
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise ServiceError(f"{name} 启动失败，退出码 {proc.returncode}。")
            if _healthy(state):
                break
            time.sleep(0.2)
        else:
            raise ServiceError(f"{name} 健康检查超时。")
    except BaseException:
        if proc.poll() is None:
            if process is None:
                proc.kill()
                proc.wait(timeout=STOP_TIMEOUT)
            elif not _terminate(process):
                raise ServiceError(f"{name} 启动清理失败，请核实 PID {proc.pid}。")
        _drop_state(name)
        _print_log_tail(err, offset)
        raise
    print(f"{name} 已启动（PID {proc.pid}）：{_display(host, port)}")
    print(f"  日志：{_relative(out)} / {_relative(err)}")
    return True


def _stop(name: str, force: bool, *, host: str | None = None, port: int | None = None) -> bool:
    state = _inspect(name)
    if not state:
        print(f"{name} 没有本脚本管理的进程。")
        return True
    if (host is not None and host != state["host"]) or (port is not None and port != state["port"]):
        raise ServiceError(f"{name} 地址与启动记录不一致，拒绝停止。")
    process = _owned_process(name, state)
    # Local file handshake, never expose a shutdown endpoint to the browser.
    request = STATE_DIR / (state["instance"] + ".stop")
    busy = request.with_suffix(".busy")
    busy.unlink(missing_ok=True)
    request.touch()
    try:
        deadline = time.monotonic() + STOP_TIMEOUT
        while time.monotonic() < deadline and process.is_running() and _alive(process.pid):
            if busy.exists():
                break
            time.sleep(.1)
        if process.is_running() and _alive(process.pid):
            why = "存在后台任务或活跃请求" if busy.exists() else "正常退出超时"
            if not force:
                raise ServiceError(f"{name} {why}，未强制结束。请稍后重试，确认可中断时才使用 --force。")
            if not _terminate(_owned_process(name, state)):
                raise ServiceError(f"{name} 强制停止失败。")
    finally:
        request.unlink(missing_ok=True)
        busy.unlink(missing_ok=True)
    _drop_state(name)
    print(f"{name} 已停止。")
    if _port_open(state["host"], state["port"]):
        print(f"注意：端口 {state['port']} 仍在监听，请核对占用进程。")
        return False
    return True


def _run_start(args: argparse.Namespace) -> int:
    if not args.frontend_only and not _start("backend", args):
        return 1
    if not args.backend_only:
        outcome = _start("frontend", args)
        if outcome is False or (outcome is None and args.frontend_only):
            return 1
    return 0


def _run_stop(args: argparse.Namespace) -> int:
    if not args.frontend_only and not _stop("backend", args.force, host=args.host, port=args.port):
        return 1
    if not args.backend_only and not _stop("frontend", args.force, host=args.host, port=args.frontend_port):
        return 1
    return 0


def _run_status(args: argparse.Namespace) -> int:
    code = 0
    for name in ("backend", "frontend"):
        try:
            state = _inspect(name)
            if not state:
                print(f"{name}：未托管")
            elif _healthy(state):
                print(f"{name}：运行中（PID {state['pid']}）{_display(state['host'], state['port'])}")
            else:
                print(f"{name}：进程存在，健康检查失败")
                code = 1
        except (ServiceError, psutil.Error, OSError, ValueError) as exc:
            print(f"{name}：无法核实，{exc}")
            code = 1
    return code


def _add_options(parser: argparse.ArgumentParser, *, data_dir: bool, scope: bool) -> None:
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="后端端口，默认 8000")
    parser.add_argument("--frontend-port", type=int, default=5173, help="前端端口，默认 5173")
    if data_dir:
        parser.add_argument("--data-dir", default="data", help="数据目录，默认 data")
    if scope:
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--backend-only", action="store_true", help="只操作后端")
        group.add_argument("--frontend-only", action="store_true", help="只操作前端")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="启动、停止和查看 Luna Agent IVA 本地服务")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="后台启动后端和前端")
    _add_options(start, data_dir=True, scope=True)
    start.set_defaults(port=None)
    stop = commands.add_parser("stop", help="停止由 start 启动的服务")
    stop.add_argument("--force", action="store_true", help="忙碌或退出超时时强制停止已核实的进程")
    _add_options(stop, data_dir=False, scope=True)
    stop.set_defaults(host=None, port=None, frontend_port=None)
    status = commands.add_parser("status", help="查看服务运行状态")
    _add_options(status, data_dir=False, scope=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not all(1 <= p <= 65535 for p in (args.port, args.frontend_port) if p is not None):
            raise ServiceError("端口必须在 1 到 65535 之间。")
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        with exclusive_run(STATE_DIR / "service.lock") as locked:
            if not locked:
                raise ServiceError("另一条服务管理命令正在执行，请稍后重试。")
            if args.command == "start":
                if args.port is None:
                    managed = _inspect("backend") if args.frontend_only else None
                    args.port = managed["port"] if managed else 8000
                    if managed:
                        args.proxy_host = managed["host"]
                if not args.backend_only and args.port == args.frontend_port:
                    raise ServiceError("前后端端口不能相同。")
                return _run_start(args)
            if args.command == "stop":
                return _run_stop(args)
            return _run_status(args)
    except (ServiceError, psutil.Error, OSError, ValueError) as exc:
        print(f"操作失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
