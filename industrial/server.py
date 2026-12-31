"""工业智能体 FastAPI 服务端：SSE 对话、审批、项目/方案/执行/MCP 路由。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
import base64
import json
import mimetypes
import os
import queue
import re
import threading
import time
import uuid
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from .acquisition import DeviceBusyError
from ..engine.auth import Authenticator, hash_password
from ..engine.llm import available_providers
from ..engine.messages import is_valid_image_url
from ..engine.uploads import (
    DOCX_EXT,
    IMAGE_EXTS,
    PDF_EXT,
    TEXT_EXTS,
    build_attachment_block,
    delete_upload,
    extract_text,
    is_valid_image_upload,
    list_uploads,
    save_upload,
    upload_meta,
    upload_orig_path,
    upload_text_path,
)
from .chat import build_session
from .llm_settings import load_settings, resolve_api_key, save_settings
from .mcp.client import LocalSearchClient
from .project import ProjectStore
from .requirements import assess_requirements
from .runs import RunStore
from .session_evidence import read_history
from .solution import SolutionStore
from .task_runtime import ProjectTask
from .util import WriteConflict, file_sha256, now_iso, resolve_within, safe_segment
from .vision.models import VisionModel
from .vision.batch import batch_report
from .evaluation import history as evaluation_history
from . import joint_review, review_routing
from .experiments import Experiments
from .training import TrainingService
from .samples import SampleStore
from .search_service import SearchService
from .vision.runner import ULTRALYTICS_FRAMEWORKS, VisionError

CONFIRM_TIMEOUT_SECONDS = 60.0
ASK_TIMEOUT_SECONDS = 120.0


def _friendly_llm_error(exc: BaseException, ag: Any) -> str:
    text = str(exc)
    low = text.lower()
    if "supported api model names are" in low:
        match = re.search(r"supported API model names are ([^.]+)", text, re.I)
        supported = match.group(1).strip() if match else ""
        model = ""
        try:
            model = str(ag._current_model_name() or "")
        except Exception:  # noqa: BLE001
            model = ""
        hint = f"当前 API Key 支持的模型：{supported}。" if supported else ""
        return f"模型「{model or '当前模型'}」不可用。{hint}请在输入栏的模型下拉中切换后重试。"
    if "invalid api key" in low or "authentication" in low or "401" in low:
        return "API Key 无效或无权限，请检查模型设置后重试。"
    if "does not support image" in low or "image_url" in low or "invalid image" in low:
        return "当前模型不支持图片输入，请切换到支持视觉的模型或移除图片后重试。"
    return f"{type(exc).__name__}: {text}"


def sse_pack(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


class PendingStore:
    """按请求 owner 隔离的审批存储（同一 app 内多会话互不串台）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}

    def create(self, owner: str, name: str, detail: str, *, user_id: str | None = None) -> tuple[str, threading.Event]:
        req_id = f"req_{uuid.uuid4().hex[:12]}"
        event = threading.Event()
        with self._lock:
            self._items[req_id] = {
                "kind": "confirm",
                "owner": owner,
                "user_id": user_id,
                "name": name,
                "detail": detail,
                "event": event,
                "approved": False,
            }
        return req_id, event

    def create_ask(self, owner: str, question: str, options: list[str], *,
                   user_id: str | None = None) -> tuple[str, threading.Event]:
        req_id = f"ask_{uuid.uuid4().hex[:12]}"
        event = threading.Event()
        with self._lock:
            self._items[req_id] = {
                "kind": "ask",
                "owner": owner,
                "user_id": user_id,
                "name": "ask_user",
                "detail": question,
                "options": list(options or []),
                "event": event,
                "answer": None,
                "answered": False,
            }
        return req_id, event

    def resolve(self, req_id: str, approved: bool, *, user_id: str | None = None) -> bool:
        with self._lock:
            item = self._items.get(req_id)
            if item is None or item.get("kind") != "confirm":
                return False
            if item.get("user_id") is not None and item.get("user_id") != user_id:
                return False
            item["approved"] = bool(approved)
            item["event"].set()
            return True

    def result(self, req_id: str) -> bool:
        with self._lock:
            item = self._items.get(req_id)
            return bool(item and item.get("approved"))

    def resolve_ask(self, req_id: str, answer: Any, *, user_id: str | None = None) -> bool:
        with self._lock:
            item = self._items.get(req_id)
            if item is None or item.get("kind") != "ask":
                return False
            if item.get("user_id") is not None and item.get("user_id") != user_id:
                return False
            item["answer"] = "" if answer is None else str(answer)
            item["answered"] = True
            item["event"].set()
            return True

    def ask_result(self, req_id: str) -> tuple[str, bool]:
        with self._lock:
            item = self._items.get(req_id)
            if item is None:
                return "", False
            return str(item.get("answer") or ""), bool(item.get("answered"))

    def forget(self, req_id: str) -> None:
        with self._lock:
            self._items.pop(req_id, None)

    def reject_all(self, owner: str) -> None:
        with self._lock:
            for item in self._items.values():
                if item.get("owner") == owner and not item["event"].is_set():
                    if item.get("kind") == "ask":
                        item["answer"] = ""
                        item["answered"] = False
                    else:
                        item["approved"] = False
                    item["event"].set()


class ApprovalBroker:
    """把引擎 confirm / ask 回调路由到发起当前对话的 SSE 请求（fail-closed）。"""

    def __init__(
        self,
        store: PendingStore,
        timeout: float = CONFIRM_TIMEOUT_SECONDS,
        ask_timeout: float = ASK_TIMEOUT_SECONDS,
    ):
        self.store = store
        self.timeout = float(timeout)
        self.ask_timeout = float(ask_timeout)
        self._local = threading.local()

    def bind(self, owner: str, put: Callable[[str, Any], None], *, user_id: str | None = None) -> None:
        self._local.owner = owner
        self._local.put = put
        self._local.user_id = user_id

    def confirm(self, name: str, args: dict[str, Any]) -> bool:
        owner = getattr(self._local, "owner", None)
        put = getattr(self._local, "put", None)
        user_id = getattr(self._local, "user_id", None)
        if not owner or put is None:
            return False
        detail = args.get("command") or args.get("path") or json.dumps(args, ensure_ascii=False)[:500]
        req_id, event = self.store.create(owner, name, str(detail), user_id=user_id)
        try:
            put("confirm", {"id": req_id, "name": name, "detail": str(detail)})
            if event.wait(timeout=self.timeout):
                return self.store.result(req_id)
            return False
        finally:
            self.store.forget(req_id)

    def ask(
        self,
        question: str,
        options: list[str] | None = None,
        multi: bool = False,
        allow_skip: bool = True,
    ) -> dict[str, Any]:
        owner = getattr(self._local, "owner", None)
        put = getattr(self._local, "put", None)
        user_id = getattr(self._local, "user_id", None)
        if not owner or put is None:
            return {"answer": "", "skipped": True, "error": "no active chat stream"}
        req_id, event = self.store.create_ask(owner, str(question or ""), list(options or []), user_id=user_id)
        try:
            put("ask", {
                "id": req_id,
                "question": str(question or ""),
                "options": list(options or []),
                "multi": bool(multi),
                "allow_skip": bool(allow_skip),
            })
            if event.wait(timeout=self.ask_timeout):
                answer, answered = self.store.ask_result(req_id)
                return {"answer": answer, "skipped": not answered}
            return {"answer": "", "skipped": True, "timeout": True}
        finally:
            self.store.forget(req_id)


def _owner() -> str:
    return "default"


def build_app(
    *,
    data_dir: str | Path = "data",
    user_id: str = "default",
    api_key_file: str | Path | None = None,
    provider: str = "deepseek",
    model: str | None = None,
    base_url: str | None = None,
    llm: Any = None,
    llm_factory: Callable[[str], Any] | None = None,
    agent_factory: Callable[[], Any] | None = None,
    frontend_dist: str | Path | None = None,
    auth_password: str | None = None,
    auth_users: dict[str, str] | None = None,
    auth_user: str | None = None,
    auth_secret: str | None = None,
    auth_per_minute: int = 10,
    auth_ttl_seconds: int = 12 * 3600,
    auto_start_search: bool = False,
) -> FastAPI:
    base_dir = Path(data_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    pending = PendingStore()
    broker = ApprovalBroker(pending)

    authenticator: Authenticator | None = None
    if auth_users:
        if len(auth_users) == 1:
            user_id = next(iter(auth_users))
        authenticator = Authenticator(
            auth_users, secret=auth_secret, ttl_seconds=auth_ttl_seconds, per_minute=auth_per_minute
        )
    elif auth_password:
        auth_user = auth_user or user_id
        user_id = auth_user
        authenticator = Authenticator(
            {auth_user: hash_password(auth_password)},
            secret=auth_secret,
            ttl_seconds=auth_ttl_seconds,
            per_minute=auth_per_minute,
        )

    llm_state: dict[str, str] = {"provider": provider or "deepseek", "model": model or "", "base_url": base_url or ""}
    if llm is None and agent_factory is None:
        persisted = load_settings(base_dir, defaults={
            "provider": provider or "deepseek",
            "model": model or "",
            "base_url": base_url or "",
        })
        llm_state = {
            "provider": str(persisted.get("provider") or provider or "deepseek"),
            "model": str(persisted.get("model") or ""),
            "base_url": str(persisted.get("base_url") or ""),
        }
        initial_key = resolve_api_key(base_dir, llm_state["provider"])
    else:
        initial_key = None
    if agent_factory is not None:
        agent = agent_factory()
    else:
        session = build_session(
            data_dir=base_dir,
            user_id=user_id,
            confirm=broker.confirm,
            ask_callback=broker.ask,
            api_key_file=api_key_file,
            provider=llm_state["provider"],
            model=llm_state["model"] or None,
            base_url=llm_state["base_url"] or None,
            api_key=initial_key,
            llm=llm,
        )
        agent = session.agent

    projects = agent.projects
    solutions = agent.solutions
    runs = agent.runs
    sessions = agent.sessions
    mcp = agent.mcp

    def _local_search_server() -> Any:
        # 仅托管内置本机搜索服务；远程地址或已停用的 luna_search 配置不拉起本地进程
        try:
            server = mcp.get("luna_search")
        except KeyError:
            return None
        if server.enabled and LocalSearchClient.matches(server):
            return server
        return None

    def _refresh_search_mcp() -> None:
        # 搜索服务就绪后刷新工具缓存与可用状态，下一次对话即可用
        if _local_search_server() is None:
            return
        try:
            mcp.test_connection("luna_search")
        except Exception:  # noqa: BLE001 - 刷新失败不影响服务本身
            pass

    search_service = SearchService(on_ready=_refresh_search_mcp)
    agent.search_state = lambda: _search_service().observed_state()
    agent.search_diagnostics = lambda: _search_service().diagnostic_snapshot()
    agents: dict[str, Any] = {agent.user_id: agent}
    active_chats: set[str] = set()
    active_chats_lock = threading.Lock()

    def _uid(request: Request) -> str:
        return str(getattr(request.state, "user_id", user_id) or user_id)

    def _settings_payload(ag: Any) -> dict[str, Any]:
        config = getattr(getattr(ag, "llm", None), "config", None)
        prov = str(getattr(config, "provider", llm_state["provider"]) or llm_state["provider"])
        model_name = ""
        try:
            model_name = str(config.effective_model() or "")
        except Exception:  # noqa: BLE001
            model_name = llm_state.get("model") or ""
        base = ""
        try:
            base = str(config.effective_base_url() or "")
        except Exception:  # noqa: BLE001
            base = llm_state.get("base_url") or ""
        has_key = False
        try:
            has_key = bool(config.effective_api_key())
        except Exception:  # noqa: BLE001
            has_key = bool(resolve_api_key(base_dir, prov))
        providers: list[dict[str, Any]] = []
        for item in available_providers():
            entry = dict(item)
            provider_id = str(entry.get("id") or "")
            provider_has_key = bool(resolve_api_key(base_dir, provider_id)) or provider_id == "ollama"
            if provider_id == prov and has_key:
                provider_has_key = True
            entry["has_api_key"] = provider_has_key
            providers.append(entry)
        return {
            "provider": prov,
            "edge_mode": getattr(ag.llm, "mode", "off"),
            "edge_model": getattr(ag.llm, "local_model", ""),
            "model": model_name,
            "base_url": base,
            "has_api_key": has_key,
            "multimodal": bool(getattr(ag, "_model_supports_images", lambda _m: False)(model_name)),
            "providers": providers,
        }

    def _agent_for(uid: str) -> Any:
        if uid in agents:
            return agents[uid]
        if agent_factory is not None:
            raise HTTPException(status_code=500, detail="当前装配不支持多用户 Agent")
        user_llm = llm_factory(uid) if llm_factory is not None else llm
        user_key = None if (user_llm is not None) else resolve_api_key(base_dir, llm_state["provider"])
        session = build_session(
            data_dir=base_dir,
            user_id=uid,
            confirm=broker.confirm,
            ask_callback=broker.ask,
            api_key_file=api_key_file,
            provider=llm_state["provider"],
            model=llm_state["model"] or None,
            base_url=llm_state["base_url"] or None,
            api_key=user_key,
            llm=user_llm,
            mcp_manager=agent.mcp,
            vision_runner=agent.vision,
            job_manager=agent.jobs,
            acquisition_service=agent.acquisition,
            trigger_service=agent.trigger,
            knowledge_service=agent.knowledge,
            feedback_store=agent.feedback,
            diagnostics_service=agent.diagnostics,
            deployment_service=agent.deployment,
        )
        session.agent.search_state = agent.search_state
        session.agent.search_diagnostics = agent.search_diagnostics
        agents[uid] = session.agent
        return session.agent

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service = getattr(_app.state, "search_service", None)
        if auto_start_search and service is not None and _local_search_server() is not None:
            try:
                service.auto_start()
            except Exception:  # noqa: BLE001 - 可选服务失败不影响主流程
                pass
        try:
            yield
        finally:
            if service is not None:
                try:
                    service.stop(timeout=3.0)
                except Exception:  # noqa: BLE001 - 收尾失败不阻断退出
                    pass

    app = FastAPI(title="露娜工业智能体", version="0.1.0", lifespan=lifespan)
    @app.exception_handler(DeviceBusyError)
    async def device_busy_handler(request: Request, exc: DeviceBusyError):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    app.state.agent = agent
    app.state.agents = agents

    def service_busy() -> bool:
        with active_chats_lock:
            return bool(active_chats or agent.jobs.list(active_only=True, limit=1))

    app.state.service_busy = service_busy
    app.state.search_service = search_service

    def _search_service() -> SearchService:
        return app.state.search_service

    dist_root = (
        Path(frontend_dist).resolve()
        if frontend_dist
        else Path(__file__).resolve().parents[1] / "frontend" / "dist"
    )
    use_dist = (dist_root / "index.html").is_file()
    if (dist_root / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(dist_root / "assets")), name="assets")
    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        if getattr(app.state, "stopping", False):
            return JSONResponse({"detail": "服务正在停止"}, status_code=503)
        if authenticator is None:
            return await call_next(request)
        path = request.url.path
        if (
            not path.startswith("/api/")
            or path in ("/api/health", "/api/auth/login")
            or path.startswith("/api/auth/")
        ):
            return await call_next(request)
        token = ""
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        if not token:
            token = request.cookies.get("luna_token", "")
        user = authenticator.verify_token(token) if token else None
        if not user:
            return JSONResponse({"error": "未认证或 token 已失效"}, status_code=401)
        request.state.user_id = user
        return await call_next(request)

    @app.post("/api/auth/login")
    def auth_login(request: Request, body: dict[str, Any] = Body(...)) -> Any:
        if authenticator is None:
            raise HTTPException(status_code=400, detail="认证未启用")
        username = str(body.get("username") or auth_user or "default")
        password = str(body.get("password") or "")
        client_key = request.client.host if request.client else username
        token = authenticator.login(username, password, client_key=client_key or username)
        if not token:
            raise HTTPException(status_code=401, detail="用户名或密码错误，或尝试次数过多")
        resp = JSONResponse({"ok": True, "token": token, "user_id": username})
        resp.set_cookie("luna_token", token, httponly=True, samesite="lax")
        return resp

    @app.post("/api/auth/logout")
    def auth_logout() -> Any:
        resp = JSONResponse({"ok": True})
        resp.delete_cookie("luna_token")
        return resp

    @app.get("/api/health")
    def health(response: Response) -> dict[str, Any]:
        if instance := getattr(app.state, "service_instance", None):
            response.headers["X-Luna-Instance"] = instance
        return {"ok": True, "service": "luna-industrial", "time": now_iso()}

    @app.get("/api/edge/metrics")
    def edge_metrics(request: Request) -> dict[str, Any]:
        from ..engine.edge import EdgeLLM
        llm = _agent_for(_uid(request)).llm
        if not isinstance(llm, EdgeLLM):
            return {"mode": "off", "requests": []}
        return {"mode": llm.mode, "model": llm.local_model, "workers": llm.slots.capacity,
                "text_only": llm.text_only, "requests": llm.metrics()}

    @app.get("/api/info")
    def info(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        llm_model = ""
        try:
            llm_model = (ag.llm.local_model if getattr(ag.llm, "mode", None) == "local"
                         else str(ag.llm.config.effective_model() or ""))
        except Exception:  # noqa: BLE001
            llm_model = ""
        return {
            "name": "露娜工业智能体",
            "version": "0.1.0",
            "user_id": uid,
            "current_project_id": getattr(ag, "current_project_id", None),
            "model": llm_model,
            "multimodal": bool(getattr(ag, "_model_supports_images", lambda _m: False)(llm_model)),
            "models": ag.vision.models(),
        }

    # ---------- 项目 ----------

    @app.get("/api/projects")
    def list_projects(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        return {
            "projects": [p.to_dict() for p in projects.list(owner=uid)],
            "current_project_id": getattr(ag, "current_project_id", None),
        }

    @app.post("/api/projects")
    def create_project(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        name = str(body.get("name") or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="name 不能为空")
        try:
            project = projects.create(name, body.get("spec") if isinstance(body.get("spec"), dict) else {}, owner=uid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"project": project.to_dict()}

    @contextmanager
    def session_change(ag, project_id=None):
        if not ag._chat_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="对话进行中，请稍后再切换或保存")
        try:
            if project_id and project_id != ag.current_project_id:
                raise HTTPException(status_code=409, detail="会话与当前项目不一致，请先切换项目")
            yield
        finally:
            ag._chat_lock.release()

    @app.post("/api/projects/switch")
    def switch_project(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = str(body.get("project_id") or "").strip()
        if not pid:
            raise HTTPException(status_code=400, detail="project_id 不能为空")
        try:
            with session_change(ag):
                ag.set_current_project(pid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        project = projects.get(pid, owner=uid)
        return {
            "ok": True,
            "project": project.to_dict(),
            "memory": projects.read_memory(pid, owner=uid),
        }

    @app.get("/api/projects/{pid}")
    def get_project(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            project = projects.get(pid, owner=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        return {"project": project.to_dict(), "memory": projects.read_memory(pid, owner=uid)}

    @app.get("/api/projects/{pid}/task")
    def get_project_task(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            projects.get(pid, owner=uid)
            snapshot = ProjectTask(ag, pid).snapshot()
        except (KeyError, ValueError, OSError, TypeError) as exc:
            raise HTTPException(status_code=404, detail="任务检查点不存在或不可用") from exc
        return {"task": snapshot}

    @app.post("/api/projects/{pid}/task/verify")
    def verify_project_task(request: Request, pid: str, task_id: str = Body(..., embed=True)):
        uid = _uid(request)
        try:
            projects.get(pid, owner=uid)
            snapshot = ProjectTask(_agent_for(uid), pid).refresh_evidence(task_id)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            raise HTTPException(status_code=404, detail="任务检查点不存在或不可用") from exc
        if snapshot is None:
            raise HTTPException(status_code=409, detail="任务正在执行或检查点已变化，请刷新后重试")
        return {"task": snapshot}

    @app.delete("/api/projects/{pid}")
    def delete_project(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            with session_change(ag):
                project = projects.delete(pid, owner=uid)
                if ag.current_project_id == pid:
                    ag.clear_current_project()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        return {"ok": True, "project_id": pid, "project": project.to_dict()}

    @app.patch("/api/projects/{pid}")
    def patch_project(request: Request, pid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        patch = body.get("patch") if isinstance(body.get("patch"), dict) else body
        try:
            project = projects.update_spec(pid, patch, owner=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        return {"project": project.to_dict()}

    @app.get("/api/projects/{pid}/requirements")
    def get_requirements(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            project = projects.get(pid, owner=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        result = assess_requirements(project.spec)
        result["project_id"] = pid
        return result

    @app.get("/api/projects/{pid}/memory")
    def get_memory(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            return {"project_id": pid, "memory": projects.read_memory(pid, owner=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.post("/api/projects/{pid}/memory")
    def append_memory(request: Request, pid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        try:
            content = projects.update_memory(
                pid,
                str(body.get("section") or ""),
                str(body.get("text") or ""),
                owner=uid,
                mode=str(body.get("mode") or "append"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "memory": content}

    def _uploads_dir(pid: str, uid: str) -> Path:
        projects.get(pid, owner=uid)
        path = projects.workspace(pid, owner=uid).parent / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @app.post("/api/projects/{pid}/uploads")
    async def upload_project_file(request: Request, pid: str, file: UploadFile = File(...)) -> dict[str, Any]:
        uid = _uid(request)
        try:
            uploads_dir = _uploads_dir(pid, uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        data = await file.read()
        name = file.filename or "未命名"
        ok, result, meta = save_upload(str(uploads_dir), name, data, {"max_size_mb": 20})
        if not ok:
            raise HTTPException(status_code=400, detail=result)
        projects.trace(pid, "upload.add", name, {"file_id": result, "size": len(data)}, owner=uid)
        return {"ok": True, "file_id": result, **(meta or {})}

    @app.get("/api/projects/{pid}/uploads")
    def list_project_uploads(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            uploads_dir = _uploads_dir(pid, uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        return {"uploads": list_uploads(str(uploads_dir))}

    @app.get("/api/projects/{pid}/uploads/{file_id}/raw")
    def get_project_upload_raw(
        request: Request, pid: str, file_id: str, download: int = Query(0)
    ) -> Any:
        uid = _uid(request)
        try:
            uploads_dir = _uploads_dir(pid, uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        path = upload_orig_path(str(uploads_dir), file_id)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="附件不存在或已删除")
        ext = path.suffix.lower()
        headers = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"}
        if ext in IMAGE_EXTS and not download:
            media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            return FileResponse(str(path), media_type=media_type, headers=headers)
        meta = upload_meta(str(uploads_dir), file_id) or {}
        media_type = (
            mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if download and ext in IMAGE_EXTS else "application/octet-stream"
        )
        return FileResponse(
            str(path), media_type=media_type,
            filename=str(meta.get("name") or path.name), headers=headers,
        )

    @app.get("/api/projects/{pid}/uploads/{file_id}/text")
    def get_project_upload_text(request: Request, pid: str, file_id: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            uploads_dir = _uploads_dir(pid, uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        path = upload_text_path(str(uploads_dir), file_id)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="附件不存在或已删除")
        text = path.read_text(encoding="utf-8", errors="replace")
        limit = 60000
        return {
            "ok": True,
            "file_id": file_id,
            "chars": len(text),
            "truncated": len(text) > limit,
            "content": text[:limit],
        }

    @app.delete("/api/projects/{pid}/uploads/{file_id}")
    def delete_project_upload(request: Request, pid: str, file_id: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            uploads_dir = _uploads_dir(pid, uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        if not delete_upload(str(uploads_dir), file_id):
            raise HTTPException(status_code=404, detail="附件不存在或已删除")
        projects.trace(pid, "upload.delete", file_id, {"file_id": file_id}, owner=uid)
        return {"ok": True, "file_id": file_id}

    @app.get("/api/projects/{pid}/files")
    def list_files(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            return {"files": projects.list_workspace(pid, owner=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.delete("/api/projects/{pid}/files")
    def clear_project_files(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            removed = projects.clear_workspace(pid, owner=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        return {"ok": True, "removed": removed}

    @app.get("/api/projects/{pid}/files/{rel:path}")
    def get_project_file(request: Request, pid: str, rel: str, extract: int = Query(0)) -> Any:
        uid = _uid(request)
        try:
            sidecar = projects.get(pid, owner=uid)
            path = projects.workspace_file(pid, rel, owner=uid)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="文件不存在") from exc
        low = path.name.lower()
        if any(low.startswith(bad) for bad in ("api_key", ".env")) or low.endswith((".key", ".pem", ".db")):
            raise HTTPException(status_code=403, detail="禁止访问该文件")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        suffix = path.suffix.lower()
        if extract:
            if suffix not in TEXT_EXTS and suffix not in (PDF_EXT, DOCX_EXT):
                raise HTTPException(status_code=400, detail="该文件类型不支持文本提取")
            ok, text = extract_text(path, suffix)
            if not ok:
                raise HTTPException(status_code=400, detail=text)
            limit = 60000
            return {
                "ok": True,
                "path": rel,
                "kind": "pdf" if suffix == PDF_EXT else ("docx" if suffix == DOCX_EXT else "text"),
                "chars": len(text),
                "truncated": len(text) > limit,
                "content": text[:limit],
            }
        if suffix not in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".txt", ".json", ".md", ".py", ".pdf"):
            raise HTTPException(status_code=400, detail="不支持的文件类型")
        return FileResponse(str(path))

    @app.delete("/api/projects/{pid}/files/{rel:path}")
    def delete_project_file(request: Request, pid: str, rel: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            project = projects.get(pid, owner=uid)
            path = projects.workspace_file(pid, rel, owner=uid)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="文件不存在") from exc
        low = path.name.lower()
        if any(low.startswith(bad) for bad in ("api_key", ".env")) or low.endswith((".key", ".pem", ".db")):
            raise HTTPException(status_code=403, detail="不允许删除该文件")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        try:
            path.unlink()
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"删除失败: {exc}") from exc
        # 清理空的子目录（保留工作区根目录）
        ws_root = Path(project.root).resolve()
        parent = path.parent
        while parent != ws_root and parent.is_dir():
            try:
                if any(parent.iterdir()):
                    break
                parent.rmdir()
                parent = parent.parent
            except OSError:
                break
        projects.trace(pid, "workspace.delete", rel, owner=uid)
        return {"ok": True, "path": rel}

    # ---------- 方案 ----------

    @app.get("/api/solutions")
    def list_solutions(request: Request, project_id: str = Query("")) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = project_id or getattr(ag, "current_project_id", None)
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id 且当前未打开项目")
        try:
            items = [s.to_dict() for s in solutions.list(pid, user_id=uid)]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        return {"project_id": pid, "solutions": items}

    @app.post("/api/solutions")
    def create_solution(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = str(body.get("project_id") or getattr(ag, "current_project_id", None) or "")
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id 且当前未打开项目")
        try:
            solution = solutions.create(
                pid,
                str(body.get("name") or ""),
                body.get("spec") if isinstance(body.get("spec"), dict) else {},
                user_id=uid,
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"solution": solution.to_dict()}

    @app.get("/api/projects/{pid}/solutions-compare")
    def compare_solutions(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            items = solutions.list(pid, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        rows: list[dict[str, Any]] = []
        for s in items:
            spec: dict[str, Any] = {}
            if s.version > 0:
                try:
                    spec = solutions.get_version(s.id, s.version, user_id=uid).spec
                except KeyError:
                    spec = {}
            comp = spec.get("comparison") if isinstance(spec.get("comparison"), dict) else {}
            rows.append({
                "solution_id": s.id,
                "name": s.name,
                "version": s.version,
                "status": s.status,
                "title": str(comp.get("title") or s.name),
                "cost": str(comp.get("cost") or spec.get("cost") or "未说明"),
                "risk": str(comp.get("risk") or spec.get("risk") or "未说明"),
                "validation": str(comp.get("validation") or spec.get("validation") or "未说明"),
                "recommended": bool(comp.get("recommended", False)),
                "summary": str(comp.get("summary") or ""),
            })
        return {"project_id": pid, "proposals": rows}

    @app.get("/api/solutions/{sid}")
    def get_solution(request: Request, sid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            solution = solutions.get(sid, user_id=uid)
            version = solution.version
            ver = solutions.get_version(sid, version, user_id=uid) if version > 0 else None
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="方案不存在") from exc
        return {
            "solution": solution.to_dict(),
            "spec": ver.spec if ver else {},
            "spec_hash": ver.spec_hash if ver else "",
            "versions": [v.to_dict() for v in solutions.list_versions(sid, user_id=uid)],
            "artifacts": [a.to_dict() for a in solutions.list_artifacts(sid, user_id=uid)],
        }

    @app.patch("/api/solutions/{sid}")
    def apply_solution(request: Request, sid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        patch = body.get("patch")
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="patch 应为对象")
        try:
            ver = solutions.apply(sid, patch, reason=str(body.get("reason") or ""), user_id=uid,
                                  expected_version=body.get("expected_version"))
        except WriteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="方案不存在") from exc
        return {"version": ver.to_dict()}

    @app.get("/api/solutions/{sid}/versions")
    def solution_versions(request: Request, sid: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            return {"versions": [v.to_dict() for v in solutions.list_versions(sid, user_id=uid)]}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="方案不存在") from exc

    @app.get("/api/solutions/{sid}/diff")
    def solution_diff(request: Request, sid: str, v1: int = Query(...), v2: int = Query(...)) -> dict[str, Any]:
        uid = _uid(request)
        try:
            changes = solutions.diff(sid, v1, v2, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="方案或版本不存在") from exc
        return {"solution_id": sid, "v1": v1, "v2": v2, "changes": changes}

    @app.post("/api/solutions/{sid}/rollback")
    def solution_rollback(request: Request, sid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        try:
            version = int(body.get("version"))
            ver = solutions.rollback(sid, version, user_id=uid, reason=str(body.get("reason") or ""),
                                     expected_version=body.get("expected_version"))
        except WriteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="version 非法或不存在") from exc
        return {"version": ver.to_dict()}

    @app.get("/api/solutions/{sid}/preview")
    def solution_preview(request: Request, sid: str, version: int | None = Query(None)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            solution = solutions.get(sid, user_id=uid)
            version_num = version or solution.version
            ver = solutions.get_version(sid, version_num, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="方案或版本不存在") from exc
        related = runs.by_solution(solution.project_id, sid, user_id=uid)
        from .vision.runner import verified_run
        latest = verified_run(runs, ag.vision.registry, solution.project_id, ver, uid)
        overlays: list[str] = []
        if latest is not None and latest.results:
            try:
                overlays = ag.vision.overlay(latest.id, user_id=uid)
            except Exception:  # noqa: BLE001
                overlays = []
        from urllib.parse import quote

        overlay_urls = [
            f"/api/runs/{latest.id}/overlays/{quote(Path(p).name)}" for p in overlays
        ] if latest is not None and overlays else []
        return {
            "ok": True,
            "solution": solution.to_dict(),
            "version": version_num,
            "spec": ver.spec,
            "spec_hash": ver.spec_hash,
            "recent_runs": [r.to_dict() for r in related[:10]],
            "latest_run": latest.to_dict() if latest else None,
            "overlays": overlays,
            "overlay_urls": overlay_urls,
            "artifacts": [a.to_dict() for a in solutions.list_artifacts(sid, user_id=uid)],
            "verified": bool(latest and latest.status == "succeeded"),
        }

    @app.post("/api/solutions/{sid}/export")
    def solution_export(request: Request, sid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)

        from .tools import make_tools

        tools = make_tools(
            projects=projects,
            solutions=solutions,
            runs=runs,
            vision_runner=ag.vision,
            mcp_manager=mcp,
            job_manager=ag.jobs,
            user_id=uid,
            confirm=lambda _name, _args: True,
            get_current_project=lambda: getattr(ag, "current_project_id", None),
            project_root=str(base_dir),
            include_engine=False,
        )
        tool = next((t for t in tools if t.name == "solution_export"), None)
        if tool is None:
            raise HTTPException(status_code=500, detail="导出工具未装配")
        result = tool.handler({"solution_id": sid, "version": body.get("version"), "options": body.get("options") or {}})
        try:
            return json.loads(result)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=result) from exc

    # ---------- 执行记录 ----------

    @app.get("/api/projects/{pid}/runs")
    def project_runs(request: Request, pid: str, limit: int = Query(20)) -> dict[str, Any]:
        uid = _uid(request)
        try:
            items = runs.list(pid, user_id=uid, limit=limit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        return {"project_id": pid, "runs": [r.to_dict() for r in items]}

    @app.get("/api/runs/{run_id}")
    def get_run(request: Request, run_id: str) -> dict[str, Any]:
        uid = _uid(request)
        try:
            return {"run": runs.get(run_id, user_id=uid).to_dict()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="执行记录不存在") from exc

    @app.get("/api/projects/{pid}/samples/{sid}")
    def sample_metadata(request: Request, pid: str, sid: str):
        try:
            return {"sample": asdict(SampleStore(projects, pid, _uid(request)).get(sid))}
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="样本不可用") from exc

    @app.get("/api/runs/{run_id}/samples/{index}")
    def run_sample(request: Request, run_id: str, index: int):
        from PIL import Image

        uid = _uid(request)
        try:
            run = runs.get(run_id, user_id=uid)
            data = _agent_for(uid).vision.sample_bytes(run, index, uid)
            with Image.open(BytesIO(data)) as image:
                mime = {"PNG": "image/png", "JPEG": "image/jpeg", "BMP": "image/bmp", "WEBP": "image/webp"}[image.format]
                image.verify()
        except (KeyError, VisionError, OSError, SyntaxError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="原始样本不可用") from exc
        return Response(data, media_type=mime, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})

    @app.get("/api/runs/{run_id}/inspection")
    def inspect_sample(request: Request, run_id: str, file: str = Query(..., min_length=1)):
        uid = _uid(request)
        try:
            return _agent_for(uid).vision.inspect_sample(run_id, file, user_id=uid)
        except (KeyError, VisionError, OSError, ValueError) as exc:
            raise HTTPException(404, "运行记录或原始样本不可用") from exc

    @app.get("/api/runs/{run_id}/batch-quality")
    def batch_quality(request: Request, run_id: str, baseline_id: str | None = None):
        uid = _uid(request)
        try:
            return batch_report(_agent_for(uid).vision, run_id, baseline_id, user_id=uid)
        except KeyError as exc:
            raise HTTPException(404, "执行记录不存在") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/runs/{run_id}/evaluations")
    def get_evaluations(request: Request, run_id: str):
        uid = _uid(request)
        try:
            run = runs.get(run_id, user_id=uid)
            return {"evaluations": evaluation_history(projects, run, uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="执行记录不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/runs/{run_id}/evaluations")
    def evaluate_truth(request: Request, run_id: str, body: dict[str, Any] = Body(...)):
        uid = _uid(request)
        path = body.get("truth_path")
        if not isinstance(path, str) or not path.strip():
            raise HTTPException(status_code=400, detail="请指定真值文件路径")
        try:
            return _agent_for(uid).vision.metrics(run_id, truth_path=path, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="执行记录不存在") from exc
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{pid}/training")
    def training_history(request: Request, pid: str):
        try:
            uid = _uid(request)
            return TrainingService(projects, pid, uid).history(_agent_for(uid).jobs)
        except KeyError as exc:
            raise HTTPException(404, "项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/projects/{pid}/training/{action}")
    def training_action(request: Request, pid: str, action: str, body: dict[str, Any] = Body(...)):
        if body.get("confirm") is not True:
            raise HTTPException(400, "导入、训练或注册需要显式确认")
        uid = _uid(request)
        try:
            service = TrainingService(projects, pid, uid)
            if action == "import":
                return {"dataset": service.from_file(body.get("manifest"))}
            if action == "start":
                job = service.submit(_agent_for(uid).jobs, body.get("dataset_id"), uid,
                                     body.get("backend", "probe"), body.get("epochs"))
                return {"job": job.to_dict()}
            if action == "register":
                model = service.register(body.get("training_id"))
                return {"model_id": model.id, "sha256": model.sha256}
            raise HTTPException(404, "未知训练操作")
        except KeyError as exc:
            raise HTTPException(404, "项目或样本不存在") from exc
        except (ValueError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/projects/{pid}/vision/run")
    def run_vision(request: Request, pid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        if body.get("confirm") is not True:
            raise HTTPException(status_code=400, detail="模型推理需要显式 confirm: true")
        model_id = str(body.get("model_id") or "").strip()
        images = body.get("images")
        if not model_id:
            raise HTTPException(status_code=400, detail="缺少 model_id")
        if not isinstance(images, list) or not images:
            raise HTTPException(status_code=400, detail="images 必须是非空数组")
        params = body.get("params") if isinstance(body.get("params"), dict) else None
        try:
            run_id = ag.vision.run(
                model_id=model_id,
                images=[str(x) for x in images],
                params=params,
                project_id=pid,
                user_id=uid,
                solution_id=body.get("solution_id") or None,
                solution_version=body.get("solution_version"),
                device=str(body.get("device") or "auto"),
                seed=body.get("seed"),
            )
            record = ag.vision.get_run(run_id, user_id=uid)
            return {"ok": True, "run_id": run_id, "run": record.to_dict()}
        except VisionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目或方案不存在") from exc

    @app.get("/api/runs/{run_id}/overlays/{name}")
    def get_run_overlay(request: Request, run_id: str, name: str) -> Any:
        uid = _uid(request)
        try:
            record = runs.get(run_id, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="执行记录不存在") from exc
        if not name.lower().endswith(".png"):
            raise HTTPException(status_code=400, detail="叠加图仅支持 png")
        overlay_dir = base_dir / "projects" / record.project_id / "runs" / "overlays" / run_id
        try:
            target = resolve_within(overlay_dir, name)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="叠加图不存在") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="叠加图不存在")
        return FileResponse(str(target))

    # ---------- 后台任务 ----------

    @app.get("/api/solutions/{sid}/experiments")
    def list_experiments(request: Request, sid: str):
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            service = Experiments(solutions, ag.vision, uid)
            review = service.review(sid, ag.jobs)
            return {"experiments": service.history(sid), "active": service.active_job(ag.jobs, sid),
                    "review": review, "local_review": callable(getattr(ag.llm, "delegate", None)),
                    "review_route": review_routing.prepare(review, ag.llm)[0],
                    "joint_review": joint_review.latest(ag.jobs, uid, sid, review)}
        except KeyError as exc:
            raise HTTPException(404, "方案不存在") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/solutions/{sid}/joint-review")
    def start_joint_review(request: Request, sid: str, body: dict[str, Any] = Body(...)):
        if body.get("confirm") is not True:
            raise HTTPException(400, "联合评审需要明确确认")
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            service = Experiments(solutions, ag.vision, uid)
            job = joint_review.submit(service, ag.jobs, sid, body.get("evidence_id"),
                                      body.get("use_model", False), getattr(ag.llm, "delegate", None),
                                      cross_review=body.get("cross_review", False), llm=ag.llm,
                                      route_id=body.get("route_id"), approve_primary=body.get("approve_primary", False))
            return {"job": job.to_dict()}
        except KeyError as exc:
            raise HTTPException(404, "方案不存在") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/solutions/{sid}/experiments")
    def start_experiment(request: Request, sid: str, body: dict[str, Any] = Body(...)):
        if body.get("confirm") is not True:
            raise HTTPException(400, "批量试跑需要显式确认")
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            job = Experiments(solutions, ag.vision, uid).submit(
                ag.jobs, sid, body.get("candidates"), expected_version=body.get("version"),
                expected_context=body.get("context_id"), baseline_only=body.get("baseline_only", False),
                experience_id=body.get("experience_id"), adaptive_budget=body.get("adaptive_budget"),
                evidence_id=body.get("evidence_id"), goal=body.get("goal")
            )
            return {"job": job.to_dict()}
        except KeyError as exc:
            raise HTTPException(404, "方案、模型或回归条目不存在") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/solutions/{sid}/experiences")
    def save_experience(request: Request, sid: str, body: dict[str, Any] = Body(...)):
        if body.get("confirm") is not True or not body.get("experience_id"):
            raise HTTPException(400, "保存经验需要明确确认和预览标识")
        uid = _uid(request)
        try:
            service = Experiments(solutions, _agent_for(uid).vision, uid)
            return {"experience": service.save_experience(sid, body["experience_id"])}
        except KeyError as exc:
            raise HTTPException(404, "方案或运行记录不存在") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/solutions/{sid}/experiments/{eid}/adopt")
    def adopt_experiment(request: Request, sid: str, eid: str, body: dict[str, Any] = Body(...)):
        if body.get("confirm") is not True:
            raise HTTPException(400, "采用参数需要显式确认")
        uid = _uid(request)
        try:
            version = Experiments(solutions, _agent_for(uid).vision, uid).adopt(sid, eid)
            return {"version": version.to_dict()}
        except KeyError as exc:
            raise HTTPException(404, "方案或实验依据不存在") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/jobs")
    def list_jobs(request: Request, limit: int = Query(20), project_id: str | None = None) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        jobs = getattr(ag, "jobs", None)
        if jobs is None:
            return {"jobs": []}
        filters = {"project_id": project_id} if project_id is not None else None
        return {"jobs": [job.to_dict() for job in jobs.list(owner=uid, limit=limit, metadata=filters)]}

    @app.get("/api/jobs/{job_id}")
    def get_job(request: Request, job_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        jobs = getattr(ag, "jobs", None)
        if jobs is None:
            raise HTTPException(status_code=404, detail="任务管理器未装配")
        try:
            return {"job": jobs.get(job_id, owner=uid).to_dict()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(request: Request, job_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        jobs = getattr(ag, "jobs", None)
        if jobs is None:
            raise HTTPException(status_code=404, detail="任务管理器未装配")
        try:
            cancelled = jobs.cancel(job_id, owner=uid)
            return {"ok": True, "cancelled": cancelled, "job": jobs.get(job_id, owner=uid).to_dict()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc

    # ---------- 相机与设备 ----------

    @app.get("/api/cameras")
    def list_cameras(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        return {"cameras": ag.acquisition.list_cameras()}

    @app.get("/api/cameras/{camera_id}/status")
    def camera_status(request: Request, camera_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"status": ag.acquisition.status(camera_id)}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/cameras/{camera_id}/capture")
    def camera_capture(request: Request, camera_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        if body.get("confirm") is not True:
            raise HTTPException(status_code=400, detail="采集需要显式 confirm: true")
        pid = str(body.get("project_id") or getattr(ag, "current_project_id", None) or "")
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id 且当前未打开项目")
        try:
            acq = ag.acquisition.capture(
                project_id=pid,
                camera_id=camera_id,
                user_id=uid,
                count=int(body.get("count") or 1),
                params=body.get("params") if isinstance(body.get("params"), dict) else None,
            )
            run_id = None
            model_id = str(body.get("model_id") or "").strip()
            if model_id:
                from PIL import Image  # noqa: F401 - 确认依赖可用

                files = [item["file"] for item in acq["frames"]]
                run_id = ag.vision.run(
                    model_id=model_id,
                    images=files,
                    params=body.get("vision_params") if isinstance(body.get("vision_params"), dict) else None,
                    project_id=pid,
                    user_id=uid,
                    solution_id=body.get("solution_id") or None,
                )
            return {
                "ok": True,
                "acquisition_id": acq["acquisition_id"],
                "files": [item["file"] for item in acq["frames"]],
                "run_id": run_id,
            }
        except DeviceBusyError:
            raise
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/projects/{pid}/acquisitions")
    def list_acquisitions(request: Request, pid: str, limit: int = Query(20)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"acquisitions": ag.acquisition.list_acquisitions(pid, user_id=uid, limit=limit)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.get("/api/acquisitions/{acq_id}")
    def get_acquisition(request: Request, acq_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"acquisition": ag.acquisition.get_acquisition(acq_id, user_id=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="采集记录不存在") from exc

    @app.get("/api/devices/snapshots")
    def list_device_snapshots(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        return {"snapshots": ag.acquisition.list_snapshots()}

    @app.post("/api/devices/snapshot")
    def create_device_snapshot(request: Request, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = str((body or {}).get("project_id") or getattr(ag, "current_project_id", None) or "") or None
        return ag.acquisition.snapshot(project_id=pid, user_id=uid)

    @app.post("/api/devices/restore")
    def restore_device_snapshot(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        if body.get("confirm") is not True:
            raise HTTPException(status_code=400, detail="设备恢复需要显式 confirm: true")
        sid = str(body.get("snapshot_id") or "").strip()
        if not sid:
            raise HTTPException(status_code=400, detail="缺少 snapshot_id")
        pid = str(body.get("project_id") or getattr(ag, "current_project_id", None) or "") or None
        try:
            return ag.acquisition.restore(sid, project_id=pid, user_id=uid)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ---------- PLC / 触发闭环 ----------

    @app.get("/api/plcs")
    def list_plcs(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        return {"plcs": ag.trigger.list_plcs()}

    @app.get("/api/plcs/{plc_id}/status")
    def plc_status(request: Request, plc_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"status": ag.trigger.status(plc_id)}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/plcs/{plc_id}/cycle")
    def plc_cycle(request: Request, plc_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        if body.get("confirm") is not True:
            raise HTTPException(status_code=400, detail="触发周期需要显式 confirm: true")
        pid = str(body.get("project_id") or getattr(ag, "current_project_id", None) or "")
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id 且当前未打开项目")
        camera_id = str(body.get("camera_id") or "").strip()
        model_id = str(body.get("model_id") or "").strip()
        if not camera_id or not model_id:
            raise HTTPException(status_code=400, detail="缺少 camera_id 或 model_id")
        try:
            return ag.trigger.run_cycle(
                project_id=pid,
                camera_id=camera_id,
                plc_id=plc_id,
                model_id=model_id,
                user_id=uid,
                solution_id=body.get("solution_id") or None,
                cycles=int(body.get("cycles") or 1),
                frames_per_trigger=int(body.get("frames_per_trigger") or 1),
                timeout=float(body.get("timeout") or 5.0),
                auto_reject=bool(body.get("auto_reject", True)),
                params=body.get("params") if isinstance(body.get("params"), dict) else None,
                vision_params=body.get("vision_params") if isinstance(body.get("vision_params"), dict) else None,
            )
        except DeviceBusyError:
            raise
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/projects/{pid}/cycles")
    def list_cycles(request: Request, pid: str, limit: int = Query(50)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"cycles": ag.trigger.list_cycles(pid, user_id=uid, limit=limit)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.get("/api/cycles/{cycle_id}")
    def get_cycle(request: Request, cycle_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"cycle": ag.trigger.get_cycle(cycle_id, user_id=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="周期记录不存在") from exc

    # ---------- 效果反馈与回归 ----------

    @app.get("/api/projects/{pid}/feedback")
    def list_feedback(request: Request, pid: str, status: str = Query("")) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"project_id": pid, "feedback": ag.feedback.list(pid, user_id=uid, status=status or None)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.post("/api/projects/{pid}/feedback")
    def create_feedback(request: Request, pid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            record = ag.feedback.create(
                pid,
                kind=str(body.get("kind") or ""),
                sample=str(body.get("sample") or ""),
                expected_verdict=str(body.get("expected_verdict") or ""),
                actual_verdict=str(body.get("actual_verdict") or ""),
                priority=str(body.get("priority") or "medium"),
                expected=str(body.get("expected") or ""),
                note=str(body.get("note") or ""),
                solution_id=body.get("solution_id") or None,
                solution_version=body.get("solution_version"),
                baseline_run_id=body.get("baseline_run_id") or None,
                current_run_id=body.get("current_run_id") or None,
                user_id=uid,
            )
            return {"ok": True, "feedback": record}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/feedback/{fid}/compare")
    def compare_feedback(request: Request, fid: str, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return ag.feedback.compare(
                fid,
                baseline_run_id=body.get("baseline_run_id") or None,
                current_run_id=body.get("current_run_id") or None,
                user_id=uid,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="反馈工单不存在") from exc

    @app.post("/api/feedback/{fid}/status")
    def update_feedback_status(request: Request, fid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            feedback = ag.feedback.update_status(fid, str(body.get("status") or ""), user_id=uid,
                                                 expected_revision=body.get("expected_revision"))
            return {"feedback": feedback}
        except WriteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="反馈工单不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{pid}/regression")
    def list_regression(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"project_id": pid, "entries": ag.feedback.list_regression(pid, user_id=uid)}
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.post("/api/projects/{pid}/regression")
    def add_regression(request: Request, pid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            entry = ag.feedback.add_regression(
                pid,
                sample=str(body.get("sample") or ""),
                expected_verdict=str(body.get("expected_verdict") or ""),
                user_id=uid,
                feedback_id=body.get("feedback_id") or None,
                note=str(body.get("note") or ""),
            )
            return {"ok": True, "entry": entry}
        except WriteConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/runs/{run_id}/regression-eval")
    def evaluate_regression_route(request: Request, run_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return ag.feedback.evaluate_regression(run_id, user_id=uid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="执行记录不存在") from exc

    # ---------- 视觉模型管理 ----------

    @app.get("/api/models")
    def list_vision_models(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        return {"models": ag.vision.models()}

    @app.post("/api/models")
    def upsert_vision_model(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        model_id = str(body.get("id") or "").strip()
        if not model_id:
            raise HTTPException(status_code=400, detail="缺少模型 id")
        try:
            model_id = safe_segment(model_id, "model_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if model_id == "builtin-anomaly-v1":
            raise HTTPException(status_code=400, detail="内置模型不可覆盖")
        framework = str(body.get("framework") or "").strip()
        if not framework:
            raise HTTPException(status_code=400, detail="缺少 framework")
        if framework == "builtin":
            raise HTTPException(status_code=400, detail="自定义模型不支持 builtin 框架")
        labels = body.get("labels")
        if isinstance(labels, str):
            labels = [x.strip() for x in labels.split(",") if x.strip()]
        if not isinstance(labels, list):
            labels = []
        labels = [str(x) for x in labels]
        input_spec = dict(body.get("input_spec") or {}) if isinstance(body.get("input_spec"), dict) else {}
        if framework.lower() in ULTRALYTICS_FRAMEWORKS:
            for key, default in (("conf", 0.25), ("iou", 0.45), ("imgsz", 640), ("max_det", 300)):
                input_spec.setdefault(key, default)
        model_root = Path(getattr(ag, "base_dir", base_dir)).resolve()
        content_b64 = body.get("content_base64")
        if content_b64:
            try:
                raw = base64.b64decode(str(content_b64), validate=True)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail="weights base64 解码失败") from exc
            if not raw:
                raise HTTPException(status_code=400, detail="模型文件为空")
            if len(raw) > 300 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="模型文件过大（上限 300MB）")
            filename = safe_segment(Path(str(body.get("filename") or f"{model_id}.pt")).name, "filename")
            if Path(filename).suffix.lower() not in (".pt", ".pth", ".onnx", ".bin", ".safetensors"):
                raise HTTPException(status_code=400, detail="仅支持 .pt/.pth/.onnx/.bin/.safetensors 权重文件")
            target_dir = model_root / "models" / model_id
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / filename
            target.write_bytes(raw)
            digest = file_sha256(target)
            path = str(target.resolve())
            input_spec.setdefault("filename", filename)
        else:
            raw_path = str(body.get("path") or "").strip()
            if not raw_path:
                raise HTTPException(status_code=400, detail="需要 weight 文件（content_base64）或 path")
            try:
                p = resolve_within(model_root, raw_path)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="模型路径必须位于数据目录内") from exc
            if not p.is_file():
                raise HTTPException(status_code=400, detail="模型路径不存在")
            digest = str(body.get("sha256") or "").strip() or file_sha256(p)
            if digest != file_sha256(p):
                raise HTTPException(status_code=400, detail="模型 sha256 与文件不一致")
            path = str(p.resolve())
        model = VisionModel(
            id=model_id,
            name=str(body.get("name") or model_id),
            framework=framework,
            version=str(body.get("version") or "1.0"),
            path=path,
            sha256=digest,
            input_spec=input_spec,
            labels=labels or ["OK", "NG"],
        )
        ag.vision_registry.upsert_model(model)
        info = model.to_dict()
        info["available"] = model.available()
        info["model_hash"] = model.model_hash()
        return {"ok": True, "model": info}

    @app.delete("/api/models/{model_id}")
    def delete_vision_model(request: Request, model_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            ag.vision_registry.remove_model(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="模型不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True}

    # ---------- 部署适配与验收 ----------

    @app.get("/api/projects/{pid}/deployments")
    def list_deployments(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"project_id": pid, "deployments": ag.deployment.list(pid, user_id=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.post("/api/projects/{pid}/deployments/check")
    def check_deployment(request: Request, pid: str, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return ag.deployment.check(
                pid,
                solution_id=body.get("solution_id") or None,
                target_env=body.get("target_env") if isinstance(body.get("target_env"), dict) else None,
                user_id=uid,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{pid}/deployments")
    def package_deployment(request: Request, pid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        if body.get("confirm") is not True:
            raise HTTPException(status_code=400, detail="生成部署包需要显式 confirm: true")
        try:
            return ag.deployment.package(
                pid,
                solution_id=body.get("solution_id") or None,
                target_env=body.get("target_env") if isinstance(body.get("target_env"), dict) else None,
                include_weights=bool(body.get("include_weights", True)),
                images=[str(x) for x in body["images"]] if isinstance(body.get("images"), list) else None,
                user_id=uid,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/deployments/{deploy_id}")
    def get_deployment(request: Request, deploy_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"deployment": ag.deployment.get(deploy_id, user_id=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="部署包不存在") from exc

    @app.post("/api/deployments/{deploy_id}/verify")
    def verify_deployment(request: Request, deploy_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"deployment": ag.deployment.verify(deploy_id, user_id=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="部署包不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/deployments/{deploy_id}/accept")
    def accept_deployment(request: Request, deploy_id: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        expected_display = str(body.get("expected_display") or "").strip()
        if not expected_display:
            raise HTTPException(status_code=400, detail="expected_display 不能为空")
        try:
            return {"deployment": ag.deployment.accept(
                deploy_id,
                expected_display=expected_display,
                verifier=str(body.get("verifier") or ""),
                user_id=uid,
                auto_verify=bool(body.get("auto_verify", True)),
            )}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="部署包不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------- 诊断证据包 ----------

    @app.get("/api/projects/{pid}/diagnostics")
    def list_diagnostics(request: Request, pid: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"project_id": pid, "diagnostics": ag.diagnostics.list(pid, user_id=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.post("/api/projects/{pid}/diagnostics")
    def collect_diagnostics(request: Request, pid: str, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return ag.diagnostics.collect(pid, user_id=uid, note=str((body or {}).get("note") or ""))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.get("/api/diagnostics/{diag_id}")
    def get_diagnostics(request: Request, diag_id: str) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        try:
            return {"bundle": ag.diagnostics.get(diag_id, user_id=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="诊断证据包不存在") from exc

    # ---------- 知识库 ----------

    @app.get("/api/knowledge")
    def list_knowledge(request: Request, project_id: str = Query("")) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = project_id or getattr(ag, "current_project_id", None)
        try:
            return ag.knowledge.summary(project_id=pid or None, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.post("/api/knowledge")
    def add_knowledge(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        scope = str(body.get("scope") or "project")
        pid = str(body.get("project_id") or getattr(ag, "current_project_id", None) or "") or None
        if scope == "project" and not pid:
            raise HTTPException(status_code=400, detail="项目级知识库需要 project_id 或先打开项目")
        try:
            return ag.knowledge.add_document(
                str(body.get("name") or ""),
                str(body.get("content") or ""),
                scope=scope,
                project_id=pid if scope == "project" else None,
                user_id=uid,
                overwrite=bool(body.get("overwrite", False)),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/knowledge")
    def remove_knowledge(
        request: Request,
        scope: str = Query("project"),
        name: str = Query(...),
        project_id: str = Query(""),
    ) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = project_id or getattr(ag, "current_project_id", None) or None
        if scope == "project" and not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id")
        try:
            return ag.knowledge.delete_document(name, scope=scope, project_id=pid if scope == "project" else None, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/knowledge/search")
    def search_knowledge(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = str(body.get("project_id") or getattr(ag, "current_project_id", None) or "") or None
        try:
            hits = ag.knowledge.search(
                str(body.get("query") or ""),
                project_id=pid,
                user_id=uid,
                top_k=body.get("top_k") if isinstance(body.get("top_k"), int) else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"query": body.get("query"), "hits": hits}

    # ---------- 技能库（Skills） ----------

    @app.get("/api/skills")
    def list_skills(request: Request, project_id: str = Query("")) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = project_id or getattr(ag, "current_project_id", None)
        try:
            return ag.skills.summary(project_id=pid or None, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.get("/api/skills/{name}")
    def get_skill(request: Request, name: str, scope: str = Query(""), project_id: str = Query("")) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = project_id or getattr(ag, "current_project_id", None)
        try:
            return ag.skills.read_skill(name, scope=scope or None, project_id=pid or None, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/skills")
    def save_skill(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        scope = str(body.get("scope") or "project")
        if scope not in ("global", "project"):
            raise HTTPException(status_code=400, detail="scope 只支持 global / project")
        pid = str(body.get("project_id") or getattr(ag, "current_project_id", None) or "") or None
        if scope == "project" and not pid:
            raise HTTPException(status_code=400, detail="项目级技能需要 project_id 或先打开项目")
        try:
            return ag.skills.save_skill(
                str(body.get("name") or ""),
                str(body.get("content") or ""),
                description=str(body.get("description") or ""),
                scope=scope,
                project_id=pid if scope == "project" else None,
                user_id=uid,
                overwrite=bool(body.get("overwrite", False)),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/skills")
    def remove_skill(
        request: Request,
        scope: str = Query("project"),
        name: str = Query(...),
        project_id: str = Query(""),
    ) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        if scope == "builtin":
            raise HTTPException(status_code=400, detail="不允许删除内置技能")
        if scope not in ("global", "project"):
            raise HTTPException(status_code=400, detail="scope 只支持 global / project")
        pid = project_id or getattr(ag, "current_project_id", None) or None
        if scope == "project" and not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id")
        try:
            return ag.skills.delete_skill(name, scope=scope, project_id=pid if scope == "project" else None, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------- MCP ----------

    @app.get("/api/mcp/search/status")
    def search_status() -> dict[str, Any]:
        return _search_service().status()

    @app.get("/api/mcp")
    def list_mcp() -> dict[str, Any]:
        items = []
        for server in mcp.servers():
            data = server.to_dict()
            data["available"] = mcp.is_available(server.id) if server.enabled else False
            items.append(data)
        return {"servers": items, "service": _search_service().status()}

    @app.post("/api/mcp")
    def upsert_mcp(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        action = str(body.get("action") or "").strip()
        if action == "test":
            sid = str(body.get("server_id") or "")
            if not sid:
                raise HTTPException(status_code=400, detail="server_id 不能为空")
            return mcp.test_connection(sid)
        from .mcp.client import MCPServer

        if not body.get("id") or not body.get("url"):
            raise HTTPException(status_code=400, detail="id / url 不能为空")
        try:
            server = mcp.upsert(MCPServer.from_dict(body))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if auto_start_search and server.id == "luna_search":
            try:
                service = _search_service()
                if server.enabled and LocalSearchClient.matches(server):
                    service.auto_start()
                else:
                    service.stop()  # 停用或改为远程地址：释放托管进程
            except Exception:  # noqa: BLE001 - 可选服务失败不影响保存
                pass
        return {"server": server.to_dict()}

    @app.post("/api/mcp/{sid}/test")
    def test_mcp(sid: str) -> dict[str, Any]:
        try:
            mcp.get(sid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="MCP 服务器不存在") from exc
        return mcp.test_connection(sid)

    @app.delete("/api/mcp/{sid}")
    def delete_mcp(sid: str) -> dict[str, Any]:
        mcp.remove(sid)
        if auto_start_search and sid == "luna_search":
            try:
                _search_service().stop()  # 删除配置：释放托管进程（外部实例不动）
            except Exception:  # noqa: BLE001
                pass
        return {"ok": True}

    # ---------- 对话与审批 ----------

    @app.post("/api/chat")
    def chat(request: Request, body: dict[str, Any] = Body(...)) -> Any:
        uid = _uid(request)
        ag = _agent_for(uid)
        # Older clients omit project_id. Pin their request to the project at receipt too.
        project_id = ag.current_project_id
        mismatch = "当前项目已变化，请核对项目后重新发送。"
        if body.get("project_id", project_id) != project_id:
            raise HTTPException(status_code=409, detail=mismatch)
        message = str((body or {}).get("message") or "").strip()
        raw_images = (body or {}).get("images") or []
        if not isinstance(raw_images, list):
            return JSONResponse({"error": "images 应为 data URL 数组"}, status_code=400)
        if len(raw_images) > 8:
            return JSONResponse({"error": "单次最多发送 8 张图片"}, status_code=400)
        images: list[str] = []
        for item in raw_images:
            if not isinstance(item, str) or len(item) > 8_000_000 or not is_valid_image_url(item):
                return JSONResponse({"error": "无效图片（仅支持 png/jpeg/webp/gif 的 data URL，单张不超过约 6MB）"}, status_code=400)
            images.append(item)
        raw_attachments = (body or {}).get("attachments") or []
        if not isinstance(raw_attachments, list):
            return JSONResponse({"error": "attachments 应为附件 file_id 数组"}, status_code=400)
        if len(raw_attachments) > 8:
            return JSONResponse({"error": "单次最多发送 8 个附件"}, status_code=400)
        attachment_ids = [str(x).strip() for x in raw_attachments if str(x).strip()]
        if attachment_ids:
            pid = project_id
            if not pid:
                return JSONResponse({"error": "发送附件前请先打开项目"}, status_code=400)
            try:
                uploads_dir = _uploads_dir(pid, uid)
            except KeyError:
                return JSONResponse({"error": "项目不存在"}, status_code=404)
            blocks: list[str] = []
            for fid in attachment_ids:
                meta = upload_meta(str(uploads_dir), fid)
                if not meta:
                    return JSONResponse({"error": f"附件不存在或已删除：{fid}"}, status_code=400)
                ext = str(meta.get("ext") or "").lower()
                if ext in IMAGE_EXTS:
                    if len(images) >= 8:
                        return JSONResponse({"error": "图片与图片附件合计最多 8 张"}, status_code=400)
                    if not is_valid_image_upload(str(uploads_dir), fid):
                        return JSONResponse(
                            {"error": f"图片附件无效或已损坏：{meta.get('name') or fid}"}, status_code=400
                        )
                    # 消息历史只存引用，不存 base64；模型请求前由 IndustrialAgent 解析为 data URL
                    images.append(f"/api/projects/{pid}/uploads/{fid}/raw")
                    blocks.append(f"[图片附件 {meta.get('name') or fid}]")
                else:
                    blocks.append(build_attachment_block(str(uploads_dir), fid, max_chars=2000))
            if blocks:
                message = (message + "\n\n" + "\n\n".join(blocks)).strip()
        if not message and not images:
            return JSONResponse({"error": "message 和 images 不能同时为空"}, status_code=400)
        if images and not ag._model_supports_images(ag._current_model_name()):
            return JSONResponse(
                {"error": f"当前模型 {ag._current_model_name()} 不支持图片输入；请切换到支持视觉的模型，或在设置中配置多模态模型。"},
                status_code=400,
            )
        with active_chats_lock:
            if uid in active_chats:
                raise HTTPException(status_code=409, detail="当前用户已有对话进行中，请稍后重试")
            active_chats.add(uid)
        released = False

        def release_chat() -> None:
            nonlocal released
            if released:
                return
            released = True
            with active_chats_lock:
                active_chats.discard(uid)

        owner = f"chat_{uuid.uuid4().hex[:10]}"
        merged: queue.Queue = queue.Queue()
        cancel = threading.Event()

        def put(kind: str, payload: Any) -> None:
            merged.put((kind, payload))

        async def event_stream():
            def thread_setup() -> None:
                # Called inside the agent's turn lock, before touching history or tools.
                if ag.current_project_id != project_id:
                    raise RuntimeError(mismatch)
                broker.bind(owner, put, user_id=uid)

            def pump() -> None:
                try:
                    for kind, payload in ag.stream(
                        message, cancel_event=cancel, thread_setup=thread_setup, images=images or None
                    ):
                        merged.put((kind, payload))
                except BaseException as exc:  # noqa: BLE001
                    merged.put(("error", {"message": _friendly_llm_error(exc, ag)}))
                finally:
                    merged.put(("__end__", None))

            threading.Thread(target=pump, daemon=True, name="industrial-agent-stream").start()
            ok = True
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        kind, payload = merged.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(0.1)
                        continue
                    if kind == "__end__":
                        break
                    if kind == "error":
                        ok = False
                    yield sse_pack(kind, payload)
                yield sse_pack("done", {"ok": ok, "project_id": ag.current_project_id})
            finally:
                pending.reject_all(owner)
                cancel.set()
                release_chat()

        try:
            return StreamingResponse(
                event_stream(), media_type="text/event-stream", background=BackgroundTask(release_chat)
            )
        except BaseException:
            release_chat()
            raise

    @app.get("/api/history")
    def get_history(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        return {"messages": list(ag.messages), "current_project_id": getattr(ag, "current_project_id", None)}

    @app.get("/api/settings")
    def get_settings(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        return _settings_payload(ag)

    @app.post("/api/settings")
    def update_settings(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        old_provider = llm_state.get("provider", "deepseek")
        new_provider = str(body.get("provider") or old_provider).strip() or old_provider
        provider_changed = new_provider != old_provider
        model_in = body.get("model") if "model" in body else None
        base_in = body.get("base_url") if "base_url" in body else None
        api_key_in = str(body.get("api_key") or "").strip()
        new_model = str(model_in).strip() if model_in is not None else None
        new_base = str(base_in).strip() if base_in is not None else None
        if provider_changed:
            model_val = new_model or None
            base_val = new_base or None
            resolved_key: str | None = api_key_in or resolve_api_key(base_dir, new_provider)
        else:
            model_val = (new_model if model_in is not None else (llm_state.get("model") or None)) or None
            base_val = (new_base if base_in is not None else (llm_state.get("base_url") or None)) or None
            resolved_key = api_key_in or None
        try:
            save_settings(
                base_dir,
                provider=new_provider,
                model=model_val or "",
                base_url=base_val or "",
                api_key=api_key_in or None,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"保存设置失败: {exc}") from exc
        llm_state.update({
            "provider": new_provider,
            "model": model_val or "",
            "base_url": base_val or "",
        })
        for item in agents.values():
            llm_obj = getattr(item, "llm", None)
            if llm_obj is not None and hasattr(llm_obj, "update_config"):
                try:
                    llm_obj.update_config(
                        provider=new_provider,
                        model=model_val,
                        base_url=base_val,
                        api_key=resolved_key,
                    )
                except Exception:  # noqa: BLE001
                    pass
        payload = _settings_payload(ag)
        return {"ok": True, **payload}

    @app.post("/api/history/clear")
    def clear_history(request: Request) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        with session_change(ag):
            ag.replace_history([])
            if ag.current_project_id:
                ag.sessions.autosave(ag.current_project_id, [], user_id=uid)
        return {"ok": True}

    @app.post("/api/confirm")
    def confirm(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        req_id = str(body.get("id") or "")
        ok = pending.resolve(req_id, bool(body.get("approved")), user_id=_uid(request))
        if not ok:
            raise HTTPException(status_code=404, detail="审批请求不存在或已过期")
        return {"ok": True}

    @app.post("/api/answer")
    def answer_ask(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        req_id = str(body.get("id") or "")
        answer = body.get("answer")
        if answer is None:
            answer = ""
        ok = pending.resolve_ask(req_id, answer, user_id=_uid(request))
        if not ok:
            raise HTTPException(status_code=404, detail="问答请求不存在或已过期")
        return {"ok": True}

    # ---------- 会话 ----------

    @app.get("/api/sessions")
    def list_sessions(request: Request, project_id: str = Query("")) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = project_id or getattr(ag, "current_project_id", None)
        if not pid:
            return {"sessions": []}
        try:
            return {"sessions": sessions.list(pid, user_id=uid)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc

    @app.post("/api/sessions/search")
    def search_sessions(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        pid = str(body.get("project_id") or "")
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id")
        try:
            return {"hits": sessions.search(pid, body.get("query"), user_id=uid, limit=50)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sessions/{sid}/read")
    def read_session_message(request: Request, sid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        pid = str(body.get("project_id") or "")
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id")
        try:
            return read_history(_agent_for(uid), pid, uid, sid, body.get("number"), body.get("offset", 0))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="找不到历史消息") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sessions")
    def save_session(request: Request, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = str(body.get("project_id") or getattr(ag, "current_project_id", None) or "")
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id")
        try:
            with session_change(ag, pid):
                record = sessions.save(pid, str(body.get("name") or ""), messages=list(ag.messages), user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        return {"session": {k: v for k, v in record.items() if k != "messages"}}

    @app.post("/api/sessions/{sid}/load")
    def load_session(request: Request, sid: str, body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = str((body or {}).get("project_id") or getattr(ag, "current_project_id", None) or "")
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id")
        try:
            data = sessions.load(pid, sid, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="会话不存在") from exc
        with session_change(ag, pid):
            ag.replace_history(data.get("messages") or [])
            sessions.autosave(pid, ag.messages, user_id=uid)
            return {"ok": True, "messages": list(ag.messages)}

    @app.delete("/api/sessions/{sid}")
    def delete_session(request: Request, sid: str, project_id: str = Query("")) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = project_id or getattr(ag, "current_project_id", None)
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id")
        try:
            sessions.delete(pid, sid, user_id=uid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="会话不存在") from exc
        return {"ok": True}

    @app.get("/api/sessions/{sid}/export")
    def export_session(request: Request, sid: str, project_id: str = Query("")) -> Any:
        uid = _uid(request)
        ag = _agent_for(uid)
        pid = project_id or getattr(ag, "current_project_id", None)
        if not pid:
            raise HTTPException(status_code=400, detail="缺少 project_id")
        try:
            text = sessions.export_markdown(
                pid, sid, user_id=uid, base_url=str(request.base_url).rstrip("/")
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="会话不存在") from exc
        return HTMLResponse(text, media_type="text/markdown; charset=utf-8")

    # ---------- 审计与用量 ----------

    @app.get("/api/audit")
    def audit(request: Request, days: int = Query(7), limit: int = Query(200), event_type: str = Query("")) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        audit_logger = getattr(ag, "_audit", None)
        if audit_logger is None:
            return {"items": []}
        items = audit_logger.query(days=days, limit=limit, event_type=event_type, user_id=uid)
        return {"items": items}

    @app.get("/api/usage")
    def usage(request: Request, days: int = Query(7)) -> dict[str, Any]:
        uid = _uid(request)
        ag = _agent_for(uid)
        meter = getattr(ag, "_meter", None)
        getter = getattr(ag, "budget_status", None)
        budget = getter() if callable(getter) else {}
        if meter is None:
            return {"summary": {}, "today": {}, "budget": budget}
        return {
            "summary": meter.summary(days=days, user_id=uid),
            "today": meter.today(user_id=uid),
            "budget": budget,
        }

    # ---------- 静态工作台 ----------

    @app.get("/")
    def index() -> Any:
        if use_dist and (dist_root / "index.html").is_file():
            return FileResponse(str(dist_root / "index.html"))
        return HTMLResponse(
            "<h1>露娜工业智能体</h1>"
            "<p>前端尚未构建。请在 frontend 目录执行 npm install && npm run build 后刷新。</p>"
            "<p>API 状态检查：<a href='/api/health'>/api/health</a></p>"
        )

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str) -> Any:
        if full_path.startswith("api/") or full_path.startswith("assets/") or full_path.startswith("static/"):
            raise HTTPException(status_code=404, detail="Not Found")
        if use_dist:
            try:
                candidate = resolve_within(dist_root, full_path)
            except ValueError:
                candidate = None
            if candidate is not None and candidate.is_file():
                return FileResponse(str(candidate))
        if use_dist and (dist_root / "index.html").is_file():
            return FileResponse(str(dist_root / "index.html"))
        raise HTTPException(status_code=404, detail="Not Found")

    return app


def main(argv: list[str] | None = None) -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="露娜工业智能体 Web 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--user-id", default="default")
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-file", default="")
    args = parser.parse_args(argv)
    app = build_app(
        data_dir=args.data_dir,
        user_id=args.user_id,
        api_key_file=args.api_key_file or None,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        auto_start_search=True,
    )
    instance = os.environ.pop("LUNA_SERVICE_INSTANCE", "")
    directory = os.environ.pop("LUNA_SERVICE_DIR", "")
    if not directory or not re.fullmatch(r"[0-9a-f]{32}", instance):
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    app.state.service_instance = instance
    request = Path(directory) / f"{instance}.stop"

    class ManagedServer(uvicorn.Server):
        async def on_tick(self, counter: int) -> bool:
            if request.is_file():
                # This runs on the HTTP event loop. Block new work before yielding.
                if self.server_state.tasks or app.state.service_busy():
                    try:
                        request.replace(request.with_suffix(".busy"))
                    except FileNotFoundError:
                        pass
                else:
                    app.state.stopping = True
                    return True
            return await super().on_tick(counter)

    ManagedServer(uvicorn.Config(app, host=args.host, port=args.port)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
