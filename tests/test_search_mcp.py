import importlib.util
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from luna_industrial.engine.tools import is_failed_result
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.mcp.client import LocalSearchClient, MCPManager, MCPServer
from _fakes import FakeLLM

spec = importlib.util.spec_from_file_location(
    "search_service", Path(__file__).resolve().parents[1] / "luna-search-mcp/server.py"
)
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)


@pytest.fixture
def service(monkeypatch, tmp_path):
    monkeypatch.setattr(search, "KEY_FILE", tmp_path / "api_key_tavily.json")
    monkeypatch.setenv("TAVILY_API_KEY", "test-secret")
    monkeypatch.setenv("LUNA_SEARCH_TOKEN", "local-test")
    calls = []

    async def post(client, url, **kwargs):
        assert kwargs["headers"]["Authorization"] == "Bearer test-secret"
        calls.append((url, kwargs["json"]))
        if url == "https://api.tavily.com/search":
            row = {"title": "Manual", "url": "https://example.com/doc", "content": "Preview"}
            return httpx.Response(200, json={"results": [row, row]})
        assert url == "https://api.tavily.com/extract"
        return httpx.Response(200, json={"results": [{"raw_content": "x" * 200}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
        monkeypatch.setattr(LocalSearchClient, "URL", url)
        server = uvicorn.Server(uvicorn.Config(search.app, log_config=None, access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.01)
            assert server.started
            mgr = MCPManager(tmp_path / "servers.json")
            mgr.upsert(MCPServer("luna_search", "luna_search", url, token_ref="env:LUNA_SEARCH_TOKEN"))
            yield mgr, calls
        finally:
            server.should_exit = True
            thread.join(5)


def test_local_search_agent_approval_and_read(service, tmp_path):
    mgr, calls = service
    approvals = []

    def approve(name, args):
        approvals.append(name)
        return len(approvals) > 1

    agent = IndustrialAgent(llm=FakeLLM([]), data_dir=tmp_path, mcp_manager=mgr, confirm=approve)
    name = "mcp__luna_search__web_search"
    read = "mcp__luna_search__web_read"
    assert {name, read} <= {t.name for t in agent.tools}
    assert is_failed_result(agent._execute_tool(name, {"query": "manual"}))
    assert not calls
    result = json.loads(agent._execute_tool(name, {"query": "manual"}))
    assert len(result["results"]) == 1
    url = result["results"][0]["url"]
    page = json.loads(agent._execute_tool(read, {"url": url, "max_chars": 100}))
    assert page == {"url": url, "text": "x" * 100, "truncated": True}
    assert approvals == [name, name, read]
    assert len(calls) == 2 and calls[1][1]["urls"] == [url]


def test_search_errors_are_not_success(service, monkeypatch):
    mgr, calls = service
    tools = {t.name: t for t in mgr.to_tools()}
    invoke = tools["mcp__luna_search__web_search"].handler
    assert is_failed_result(invoke({"query": " ", "max_results": 11}))
    monkeypatch.delenv("TAVILY_API_KEY")
    result = invoke({"query": "manual"})
    assert is_failed_result(result) and "TAVILY_API_KEY" in result and not calls
    monkeypatch.setenv("TAVILY_API_KEY", "test-secret")

    async def limited(client, url, **kwargs):
        calls.append(url)
        return httpx.Response(429, text="test-secret")

    monkeypatch.setattr(httpx.AsyncClient, "post", limited)
    result = invoke({"query": "manual"})
    assert is_failed_result(result) and "429" in result and "test-secret" not in result
    assert len(calls) == 1


@pytest.mark.parametrize("url", ["file:///a", "http://127.0.0.1", "http://[::1]", "http://plc.local",
                                 "http://10.0.0.1", "https://user:secret@example.com",
                                 "https://example.com/doc?access_token=private"])
def test_private_url_rejected(url):
    assert not search.public_url(url)


def test_file_key_and_environment_override(monkeypatch, tmp_path):
    path = tmp_path / "api_key_tavily.json"
    monkeypatch.setattr(search, "KEY_FILE", path)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    path.write_text('{"keys":{"tavily":"file-test"}}', encoding="utf-8")
    assert search.load_api_key() == "file-test"
    monkeypatch.setenv("TAVILY_API_KEY", "override-test")
    assert search.load_api_key() == "override-test"


@pytest.mark.parametrize("value", ["你的Tavily密钥", "tvly-abc\ndef", "tvly abc"])
def test_invalid_key_rejected(monkeypatch, tmp_path, value):
    path = tmp_path / "api_key_tavily.json"
    monkeypatch.setattr(search, "KEY_FILE", path)
    path.write_text('{"keys":{"tavily":"file-test"}}', encoding="utf-8")
    monkeypatch.setenv("TAVILY_API_KEY", value)
    with pytest.raises(search.SearchError) as exc:
        search.load_api_key()
    assert "TAVILY_API_KEY" in str(exc.value) and "api_key_tavily.json" in str(exc.value)
    assert value not in str(exc.value)
    monkeypatch.delenv("TAVILY_API_KEY")
    path.write_text(json.dumps({"keys": {"tavily": value}}), encoding="utf-8")
    with pytest.raises(search.SearchError, match="api_key_tavily.json"):
        search.load_api_key()


def test_non_string_file_key_rejected(monkeypatch, tmp_path):
    path = tmp_path / "api_key_tavily.json"
    monkeypatch.setattr(search, "KEY_FILE", path)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    path.write_text('{"keys":{"tavily":123}}', encoding="utf-8")
    with pytest.raises(search.SearchError, match="api_key_tavily.json"):
        search.load_api_key()


def test_search_auth_and_origin(monkeypatch):
    monkeypatch.setenv("LUNA_SEARCH_TOKEN", "expected")
    with TestClient(search.app, base_url="http://localhost") as client:
        assert client.post("/mcp", json={}).status_code == 401
        assert client.post("/mcp", headers={"Origin": "https://example.com"}, json={}).status_code == 403
