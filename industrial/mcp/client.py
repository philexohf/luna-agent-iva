"""MCP 客户端与管理器：官方 SDK 封装、健康门控、动态工具映射。"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ...engine.secrets import SecretProvider
from ...engine.tools import ApprovalTier, Tool
from ..util import FAILED_DENY, FAILED_EXEC, FAILED_PREFIX, atomic_write_json, read_json, safe_segment

_TOOL_NAME_RE = re.compile(r"[^a-zA-Z0-9_]+")
_HEALTH_TTL = 30.0
_HEALTH_GRACE = 60.0


class MCPError(RuntimeError):
    pass


class MCPUnavailableError(MCPError):
    pass


class MCPToolError(MCPError):
    """Remote tool reported a failure. Replaying it may incur another charge."""


@dataclass
class MCPServer:
    id: str
    name: str
    url: str
    transport: str = "streamable_http"
    token_ref: str = ""
    enabled: bool = True
    allow: list[str] | None = None
    risk_default: str = "ask"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCPServer":
        return cls(
            id=str(data["id"]),
            name=str(data.get("name") or data["id"]),
            url=str(data["url"]),
            transport=str(data.get("transport", "streamable_http")),
            token_ref=str(data.get("token_ref", "")),
            enabled=bool(data.get("enabled", True)),
            allow=list(data["allow"]) if isinstance(data.get("allow"), list) else None,
            risk_default=str(data.get("risk_default", "ask")),
        )


class LocalSearchClient:
    """JSON-only Streamable HTTP client for the bundled loopback service."""

    URL = "http://127.0.0.1:8765/mcp"

    @staticmethod
    def matches(server: MCPServer) -> bool:
        return (server.id == "luna_search" and server.transport == "streamable_http"
                and server.url == LocalSearchClient.URL)

    def __init__(self, server: MCPServer, token: str):
        self.url = server.url
        self.headers = {"Accept": "application/json, text/event-stream"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def _request(self, method: str, params: dict) -> dict:
        import httpx

        with httpx.Client(headers=self.headers, trust_env=False, timeout=20) as client:
            def rpc(name: str, args: dict, request_id: int | None = None) -> dict:
                message = {"jsonrpc": "2.0", "method": name, "params": args}
                if request_id is not None:
                    message["id"] = request_id
                response = client.post(self.url, json=message)
                response.raise_for_status()
                if request_id is None:
                    return {}
                body = response.json()
                if body.get("id") != request_id or not isinstance(body.get("result"), dict):
                    raise MCPToolError("Invalid Luna Search MCP response")
                return body["result"]

            version = "2025-06-18"
            info = rpc("initialize", {"protocolVersion": version, "capabilities": {},
                                      "clientInfo": {"name": "luna-iva", "version": "0.1.0"}}, 1)
            if info.get("protocolVersion") != version or info.get("serverInfo", {}).get("name") != "luna-search-mcp":
                raise MCPUnavailableError("Expected Luna Search MCP")
            client.headers["MCP-Protocol-Version"] = version
            rpc("notifications/initialized", {})
            return rpc(method, params, 2)

    def list_tools(self) -> list[dict[str, Any]]:
        return self._request("tools/list", {})["tools"]

    def call_tool(self, name: str, args: dict) -> dict:
        result = self._request("tools/call", {"name": name, "arguments": args})
        if result.get("isError"):
            raise MCPToolError(result["content"][0]["text"])
        return result["structuredContent"]


class OfficialMCPClient:
    """官方 mcp SDK 的同步门面（每次操作建立短连接）。"""

    def __init__(self, server: MCPServer, token: str = "", timeout: float = 20.0):
        self.server = server
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        if not self.token:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    async def _with_session(self, fn: Callable[[Any], Any]) -> Any:
        try:
            from mcp import ClientSession
        except ImportError as exc:
            raise MCPUnavailableError("未安装官方 mcp SDK，请安装：pip install mcp") from exc

        if self.server.transport == "sse":
            try:
                from mcp.client.sse import sse_client as transport_cm
            except ImportError as exc:
                raise MCPUnavailableError("当前 mcp SDK 不支持 SSE 传输") from exc
            cm = transport_cm(self.server.url, headers=self._headers())
        else:
            try:
                from mcp.client.streamable_http import streamablehttp_client as transport_cm
            except ImportError as exc:
                raise MCPUnavailableError("当前 mcp SDK 不支持 streamable HTTP 传输") from exc
            cm = transport_cm(self.server.url, headers=self._headers())

        async with cm as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                return await asyncio.wait_for(fn(session), timeout=self.timeout)

    def list_tools(self) -> list[dict[str, Any]]:
        async def _do(session: Any) -> list[dict[str, Any]]:
            result = await session.list_tools()
            out: list[dict[str, Any]] = []
            for tool in getattr(result, "tools", []) or []:
                out.append({
                    "name": str(getattr(tool, "name", "")),
                    "description": str(getattr(tool, "description", "") or ""),
                    "inputSchema": dict(getattr(tool, "inputSchema", {}) or {}),
                    "annotations": dict(getattr(tool, "annotations", {}) or {})
                    if isinstance(getattr(tool, "annotations", None), dict)
                    else {},
                })
            return out

        return asyncio.run(self._with_session(_do))

    def call_tool(self, name: str, args: dict[str, Any]) -> Any:
        async def _do(session: Any) -> Any:
            result = await session.call_tool(name, args)
            return _normalize_call_result(result)

        return asyncio.run(self._with_session(_do))


def _normalize_call_result(result: Any) -> Any:
    if getattr(result, "isError", False):
        raise MCPToolError(" ".join(getattr(item, "text", "") for item in result.content) or "MCP tool failed")
    if isinstance(result, (str, int, float, bool, dict, list)) or result is None:
        return result
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured
    content = getattr(result, "content", None)
    if content is None:
        return str(result)
    parts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
        else:
            parts.append(json.dumps(item, ensure_ascii=False, default=str))
    return "\n".join(parts)


class MCPManager:
    """MCP 服务器配置、连接测试、健康缓存与动态 Tool 映射。"""

    def __init__(
        self,
        config_path: str | Path,
        *,
        client_factory: Callable[[MCPServer, str], Any] | None = None,
        secret_resolver: Callable[[str], str] | None = None,
        health_ttl: float = _HEALTH_TTL,
        health_grace: float = _HEALTH_GRACE,
        max_retries: int = 2,
        retry_backoff: float = 0.1,
        failure_threshold: int = 3,
        circuit_reset_seconds: float = 30.0,
    ):
        self.config_path = Path(config_path)
        self._client_factory = client_factory
        self._secrets = SecretProvider(secret_files=[self.config_path.parent / "secrets.json"])
        self._secret_resolver = secret_resolver or self._secrets.get
        self._health_ttl = float(health_ttl)
        self._health_grace = float(health_grace)
        self._health: dict[str, tuple[float, bool]] = {}
        self._last_good: dict[str, float] = {}
        self._tools_cache: dict[str, list[dict[str, Any]]] = {}
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff = max(0.0, float(retry_backoff))
        self.failure_threshold = max(1, int(failure_threshold))
        self.circuit_reset_seconds = max(0.1, float(circuit_reset_seconds))
        self._failures: dict[str, int] = {}
        self._circuit_open_until: dict[str, float] = {}
        self._clients: dict[str, tuple[str, Any]] = {}
        self.version = 0
        self.config_revision = 0

    def _default_secret_resolver(self, ref: str) -> str:
        return self._secrets.get(ref)

    def _load_servers(self) -> list[MCPServer]:
        data = read_json(self.config_path, {})
        raw = data.get("servers") if isinstance(data, dict) else None
        if not isinstance(raw, list):
            return []
        servers: list[MCPServer] = []
        for item in raw:
            if isinstance(item, dict) and item.get("id") and item.get("url"):
                servers.append(MCPServer.from_dict(item))
        return servers

    def _save_servers(self, servers: list[MCPServer]) -> None:
        atomic_write_json(self.config_path, {"servers": [s.to_dict() for s in servers]})

    def servers(self) -> list[MCPServer]:
        return self._load_servers()

    def get(self, server_id: str) -> MCPServer:
        for server in self._load_servers():
            if server.id == server_id:
                return server
        raise KeyError(f"MCP 服务器不存在: {server_id}")

    def upsert(self, server: MCPServer) -> MCPServer:
        safe_segment(server.id, "server_id")
        if not server.id or not server.url:
            raise ValueError("参数错误: MCP 服务器 id/url 不能为空")
        if server.transport not in ("streamable_http", "sse"):
            raise ValueError("参数错误: transport 只支持 streamable_http / sse")
        if server.risk_default not in ("ask", "allow"):
            raise ValueError("参数错误: risk_default 只支持 ask / allow")
        servers = self._load_servers()
        replaced = False
        for i, item in enumerate(servers):
            if item.id == server.id:
                servers[i] = server
                replaced = True
                break
        if not replaced:
            servers.append(server)
        self._save_servers(servers)
        self.config_revision += 1
        self._health.pop(server.id, None)
        self._tools_cache.pop(server.id, None)
        self._clients.pop(server.id, None)
        self.reset_circuit(server.id)
        self.version += 1
        return server

    def remove(self, server_id: str) -> None:
        servers = [s for s in self._load_servers() if s.id != server_id]
        self._save_servers(servers)
        self.config_revision += 1
        self._health.pop(server_id, None)
        self._tools_cache.pop(server_id, None)
        self._clients.pop(server_id, None)
        self.reset_circuit(server_id)
        self.version += 1

    def clear_client_cache(self, server_id: str | None = None) -> None:
        if server_id is None:
            self._clients.clear()
        else:
            self._clients.pop(server_id, None)

    def reset_circuit(self, server_id: str) -> None:
        self._failures.pop(server_id, None)
        self._circuit_open_until.pop(server_id, None)
        self._health.pop(server_id, None)

    def _circuit_is_open(self, server_id: str) -> bool:
        until = self._circuit_open_until.get(server_id)
        if until is None:
            return False
        if time.monotonic() < until:
            return True
        self.reset_circuit(server_id)
        return False

    def _record_success(self, server_id: str) -> None:
        self._failures.pop(server_id, None)
        self._circuit_open_until.pop(server_id, None)

    def _record_failure(self, server_id: str) -> None:
        count = self._failures.get(server_id, 0) + 1
        self._failures[server_id] = count
        if count >= self.failure_threshold:
            self._circuit_open_until[server_id] = time.monotonic() + self.circuit_reset_seconds
            self._health[server_id] = (time.monotonic(), False)

    def _client(self, server: MCPServer) -> Any:
        token = self._secret_resolver(server.token_ref) if server.token_ref else ""
        fingerprint = json.dumps({**server.to_dict(), "_token": token}, sort_keys=True, ensure_ascii=False)
        cached = self._clients.get(server.id)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        if self._client_factory is not None:
            client = self._client_factory(server, token)
        elif LocalSearchClient.matches(server):
            client = LocalSearchClient(server, token)
        else:
            client = OfficialMCPClient(server, token=token)
        self._clients[server.id] = (fingerprint, client)
        return client

    def list_tools(self, server_id: str) -> list[dict[str, Any]]:
        server = self.get(server_id)
        if self._circuit_is_open(server_id):
            raise MCPError(f"MCP 服务熔断中（{server_id}），请稍后重试或测试连接")
        client = self._client(server)
        try:
            tools = client.list_tools()
        except Exception:
            self._record_failure(server_id)
            raise
        if not isinstance(tools, list):
            self._record_failure(server_id)
            raise MCPError("远端 list_tools 返回格式非法")
        self._record_success(server_id)
        normalized: list[dict[str, Any]] = []
        for item in tools:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            normalized.append({
                "name": str(item["name"]),
                "description": str(item.get("description", "") or ""),
                "inputSchema": dict(item.get("inputSchema") or {}),
                "annotations": dict(item.get("annotations") or {}),
                "_server_id": server.id,
            })
        self._tools_cache[server.id] = normalized
        self.version += 1
        return normalized

    def test_connection(self, server_id: str) -> dict[str, Any]:
        self.reset_circuit(server_id)
        try:
            tools = self.list_tools(server_id)
        except Exception as exc:  # noqa: BLE001 - 连接测试要把错误暴露给用户
            self._health[server_id] = (time.monotonic(), False)
            safe_error = self._secrets.redact(f"{type(exc).__name__}: {exc}")
            return {"ok": False, "error": safe_error}
        now = time.monotonic()
        self._record_success(server_id)
        self._health[server_id] = (now, True)
        self._last_good[server_id] = now
        return {
            "ok": True,
            "tool_count": len(tools),
            "tools": [t["name"] for t in tools],
        }

    def cached_health(self, server_id: str) -> str:
        """Read the availability gate without probing or refreshing its cache."""
        hit = self._health.get(server_id)
        if hit is None:
            return "unchecked"
        if time.monotonic() - hit[0] >= self._health_ttl:
            return "stale"
        if not hit[1]:
            return "unavailable"
        return "available" if self._last_good.get(server_id) == hit[0] else "grace"

    def is_available(self, server_id: str) -> bool:
        now = time.monotonic()
        hit = self._health.get(server_id)
        if hit is not None and now - hit[0] < self._health_ttl:
            return hit[1]
        if self._circuit_is_open(server_id):
            self._health[server_id] = (now, False)
            return False
        try:
            server = self.get(server_id)
            if not server.enabled:
                self._health[server_id] = (now, False)
                return False
            tools = self.list_tools(server_id)
            ok = isinstance(tools, list)
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            self._last_good[server_id] = now
        else:
            last = self._last_good.get(server_id)
            if last is not None and now - last < self._health_grace:
                ok = True
        self._health[server_id] = (now, ok)
        return ok

    def call_tool(self, server_id: str, tool_name: str, args: dict[str, Any]) -> Any:
        server = self.get(server_id)
        if not server.enabled:
            raise MCPError(f"MCP 服务器已停用: {server_id}")
        if self._circuit_is_open(server_id):
            raise MCPError(f"MCP 服务熔断中（{server_id}），请稍后重试或测试连接")
        attempts = 1 if LocalSearchClient.matches(server) else self.max_retries + 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            client = self._client(server)
            try:
                value = client.call_tool(tool_name, dict(args or {}))
            except MCPToolError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 < attempts:
                    delay = self.retry_backoff * (2 ** attempt)
                    if delay > 0:
                        time.sleep(min(delay, 2.0))
                    continue
                self._record_failure(server_id)
                raise
            self._record_success(server_id)
            return value
        assert last_exc is not None
        raise last_exc

    def allowed_tool_names(self, server: MCPServer, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if server.allow is None:
            return tools
        allowed = set(server.allow)
        return [t for t in tools if t["name"] in allowed]

    @staticmethod
    def local_tool_name(server: MCPServer, remote_name: str) -> str:
        key = _TOOL_NAME_RE.sub("_", server.name).strip("_") or server.id
        return f"mcp__{key}__{_TOOL_NAME_RE.sub('_', remote_name)}"

    def to_tools(self) -> list[Tool]:
        result: list[Tool] = []
        for server in self._load_servers():
            if not server.enabled:
                continue
            tools = self._tools_cache.get(server.id)
            if tools is None and LocalSearchClient.matches(server) and self.is_available(server.id):
                tools = self._tools_cache.get(server.id)
            if tools is None:
                continue
            for spec in self.allowed_tool_names(server, tools):
                remote_name = spec["name"]
                local_name = self.local_tool_name(server, remote_name)
                params = _convert_schema(spec.get("inputSchema") or {})
                annotations = spec.get("annotations") or {}
                readonly = bool(annotations.get("readOnlyHint"))

                def _handler(args: dict[str, Any], _sid: str = server.id, _remote: str = remote_name) -> str:
                    try:
                        value = self.call_tool(_sid, _remote, args)
                    except Exception as exc:  # noqa: BLE001
                        safe_error = self._secrets.redact(f"{type(exc).__name__}: {exc}")
                        return f"{FAILED_EXEC} MCP {_sid}/{_remote} 调用失败: {safe_error}"
                    if isinstance(value, str):
                        return value
                    return json.dumps(value, ensure_ascii=False, default=str)

                result.append(Tool(
                    name=local_name,
                    description=f"[MCP:{server.name}] {spec.get('description', '')}".strip(),
                    parameters=params,
                    handler=_handler,
                    readonly=readonly,
                    check_fn=lambda _sid=server.id: self.is_available(_sid),
                    approval_tier=ApprovalTier.ASK,
                ))
        return result


def _convert_schema(schema: dict[str, Any]) -> dict[str, Any]:
    props = schema.get("properties")
    if not isinstance(props, dict):
        return {}
    required = set(schema.get("required") or [])
    params: dict[str, Any] = {}
    for name, raw in props.items():
        if not isinstance(raw, dict):
            raw = {"type": "string"}
        spec = {
            "type": raw.get("type", "string"),
            "description": str(raw.get("description", "") or ""),
        }
        if name not in required:
            spec["optional"] = True
        if "enum" in raw:
            spec["enum"] = raw["enum"]
        params[str(name)] = spec
    return params
