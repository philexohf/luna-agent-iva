"""MCP 客户端：动态工具映射、schema 转换、健康门控、失败前缀、密钥引用。"""

from __future__ import annotations

import json

from types import SimpleNamespace

from luna_industrial.engine.tools import ApprovalTier, is_failed_result
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.mcp.client import MCPManager, MCPServer, _convert_schema

from _fakes import FakeLLM


class FakeClient:
    def __init__(self, server, token, *, fail=False):
        self.server = server
        self.token = token
        self.fail = fail
        self.calls = []

    def list_tools(self):
        if self.fail:
            raise RuntimeError("connection refused")
        return [
            {
                "name": "inspect_batch",
                "description": "运行批量检测",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "dataset": {"type": "string", "description": "数据集 ID"},
                        "limit": {"type": "integer", "description": "上传上限"},
                    },
                    "required": ["dataset"],
                },
                "annotations": {"readOnlyHint": True},
            },
            {"name": "delete_model", "description": "删除模型", "inputSchema": {"type": "object", "properties": {}}},
        ]

    def call_tool(self, name, args):
        self.calls.append((name, args))
        if self.fail:
            raise RuntimeError("boom")
        return {"ok": True, "tool": name, "args": args, "token": self.token}


def _make(tmp_path, **kw):
    created = []

    def factory(server, token):
        client = FakeClient(server, token, **kw)
        created.append(client)
        return client

    mgr = MCPManager(tmp_path / "mcp" / "servers.json", client_factory=factory, secret_resolver=lambda ref: f"tok:{ref}")
    server = MCPServer(id="cloud", name="vision cloud", url="http://example/mcp", token_ref="MCP_CLOUD_TOKEN")
    mgr.upsert(server)
    return mgr, created


def test_mcp_tools_mapping_and_execution(tmp_path):
    mgr, created = _make(tmp_path)
    result = mgr.test_connection("cloud")
    assert result["ok"] is True
    assert result["tool_count"] == 2
    tools = {t.name: t for t in mgr.to_tools()}
    assert set(tools) == {"mcp__vision_cloud__inspect_batch", "mcp__vision_cloud__delete_model"}
    tool = tools["mcp__vision_cloud__inspect_batch"]
    assert tool.approval_tier is ApprovalTier.ASK
    assert tool.requires_confirmation() is True
    assert tool.readonly is True
    required = tool.schema()["function"]["parameters"]["required"]
    assert required == ["dataset"]
    assert "limit" in tool.parameters and tool.parameters["limit"].get("optional") is True
    assert tool.parameters["dataset"].get("optional") is None
    out = tool.handler({"dataset": "ds1", "limit": 5})
    payload = json.loads(out)
    assert payload["ok"] is True and payload["args"] == {"dataset": "ds1", "limit": 5}
    assert payload["token"] == "tok:MCP_CLOUD_TOKEN"


def test_mcp_allowlist_filters_tools(tmp_path):
    mgr, _ = _make(tmp_path)
    server = mgr.get("cloud")
    server.allow = ["inspect_batch"]
    mgr.upsert(server)
    mgr.test_connection("cloud")
    assert [t.name for t in mgr.to_tools()] == ["mcp__vision_cloud__inspect_batch"]


def test_mcp_failure_prefix_and_health(tmp_path):
    mgr, created = _make(tmp_path, fail=True)
    result = mgr.test_connection("cloud")
    assert result["ok"] is False and "connection refused" in result["error"]
    assert mgr.is_available("cloud") is False
    assert mgr.to_tools() == []
    # 即使缓存了工具，handler 失败也必须带失败前缀
    mgr2, _ = _make(tmp_path / "b")
    mgr2.test_connection("cloud")
    tool = next(t for t in mgr2.to_tools() if t.name.endswith("inspect_batch"))
    mgr2._client_factory = lambda server, token: FakeClient(server, token, fail=True)
    mgr2.clear_client_cache("cloud")
    mgr2.max_retries = 0
    out = tool.handler({"dataset": "x"})
    assert is_failed_result(out), out


def test_convert_schema_optional_flags():
    params = _convert_schema({
        "properties": {"a": {"type": "string"}, "b": {"type": "integer", "description": "x"}},
        "required": ["a"],
    })
    assert "optional" not in params["a"]
    assert params["b"]["optional"] is True


def test_mcp_retry_then_success(tmp_path):
    attempts = {"n": 0}

    class FlakyClient:
        def list_tools(self):
            return [{"name": "ping", "description": "", "inputSchema": {"properties": {}}}]

        def call_tool(self, name, args):
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise TimeoutError("temporary timeout")
            return {"ok": True, "attempt": attempts["n"]}

    mgr = MCPManager(
        tmp_path / "mcp" / "servers.json",
        client_factory=lambda s, t: FlakyClient(),
        max_retries=2,
        retry_backoff=0,
    )
    mgr.upsert(MCPServer(id="cloud", name="cloud", url="http://x/mcp"))
    assert mgr.call_tool("cloud", "ping", {}) == {"ok": True, "attempt": 2}
    assert attempts["n"] == 2


def test_mcp_circuit_breaker_and_recovery(tmp_path):
    state = {"fail": True, "calls": 0}

    class Client:
        def list_tools(self):
            if state["fail"]:
                raise RuntimeError("down")
            return [{"name": "ping", "description": "", "inputSchema": {"properties": {}}}]

        def call_tool(self, name, args):
            state["calls"] += 1
            if state["fail"]:
                raise RuntimeError("down")
            return {"ok": True}

    mgr = MCPManager(
        tmp_path / "mcp" / "servers.json",
        client_factory=lambda s, t: Client(),
        max_retries=0,
        failure_threshold=2,
        circuit_reset_seconds=0.2,
    )
    mgr.upsert(MCPServer(id="cloud", name="cloud", url="http://x/mcp"))
    for _ in range(2):
        try:
            mgr.call_tool("cloud", "ping", {})
            assert False
        except RuntimeError:
            pass
    assert state["calls"] == 2
    # 熔断期间不再发起调用
    try:
        mgr.call_tool("cloud", "ping", {})
        assert False
    except Exception as exc:
        assert "熔断" in str(exc)
    assert state["calls"] == 2
    assert mgr.is_available("cloud") is False
    # 显式测试连接可重置熔断并恢复
    state["fail"] = False
    assert mgr.test_connection("cloud")["ok"] is True
    assert mgr.call_tool("cloud", "ping", {}) == {"ok": True}
    # 再次故障后等待冷却时间自动恢复
    state["fail"] = True
    for _ in range(2):
        try:
            mgr.call_tool("cloud", "ping", {})
        except RuntimeError:
            pass
    assert mgr._circuit_is_open("cloud") is True
    import time as _time
    _time.sleep(0.25)
    state["fail"] = False
    assert mgr.call_tool("cloud", "ping", {}) == {"ok": True}


def test_mcp_client_instance_cached(tmp_path):
    created = {"n": 0}

    def factory(server, token):
        created["n"] += 1
        return FakeClient(server, token)

    mgr = MCPManager(tmp_path / "mcp" / "servers.json", client_factory=factory)
    mgr.upsert(MCPServer(id="cloud", name="cloud", url="http://x/mcp"))
    mgr.list_tools("cloud")
    mgr.list_tools("cloud")
    mgr.call_tool("cloud", "inspect_batch", {"dataset": "d"})
    assert created["n"] == 1
    mgr.clear_client_cache("cloud")
    mgr.call_tool("cloud", "inspect_batch", {"dataset": "d"})
    assert created["n"] == 2


def test_mcp_secret_not_stored_in_config(tmp_path):
    mgr, _ = _make(tmp_path)
    text = (tmp_path / "mcp" / "servers.json").read_text(encoding="utf-8")
    assert "tok:" not in text
    assert "MCP_CLOUD_TOKEN" in text


def test_readonly_mcp_session_approval(tmp_path):
    calls: list[str] = []
    agent = IndustrialAgent(
        llm=FakeLLM([]),
        data_dir=tmp_path / "data",
        confirm=lambda name, _args: (calls.append(name) or True),
    )
    agent.tool_map["mcp__luna_search__web_search"] = SimpleNamespace(readonly=True)
    agent.tool_map["mcp__luna_search__web_read"] = SimpleNamespace(readonly=True)
    agent.tool_map["mcp__luna_search__write"] = SimpleNamespace(readonly=False)

    assert agent._confirm_with_risk("mcp__luna_search__web_search", {"query": "a"}) is True
    assert agent._confirm_with_risk("mcp__luna_search__web_search", {"query": "b"}) is True
    assert agent._confirm_with_risk("mcp__luna_search__web_read", {"url": "https://example.com"}) is True
    assert len(calls) == 3
    assert agent._confirm_with_risk("mcp__luna_search__web_search", {"query": "b"})
    assert len(calls) == 3

    assert agent._confirm_with_risk("mcp__luna_search__write", {"x": 1}) is True
    assert agent._confirm_with_risk("mcp__luna_search__write", {"x": 2}) is True
    assert len(calls) == 5

    agent.clear_session_approvals()
    assert agent._confirm_with_risk("mcp__luna_search__web_search", {"query": "c"}) is True
    assert len(calls) == 6
    agent.mcp.upsert(MCPServer("demo", "demo", "http://localhost/mcp"))
    assert agent._confirm_with_risk("mcp__luna_search__web_search", {"query": "c"})
    assert len(calls) == 7
