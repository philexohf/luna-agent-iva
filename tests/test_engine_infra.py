"""引擎基础设施增强：密钥、认证、trace_id 关联；以及服务端认证接线。"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from luna_industrial.engine.auth import Authenticator, hash_password
from luna_industrial.engine.observability import get_trace_id, trace_context
from luna_industrial.engine.secrets import SecretProvider
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.server import build_app

from _fakes import FakeLLM


def test_secret_provider_env_file_secret_and_redact(tmp_path):
    secret_file = tmp_path / "secrets.json"
    secret_file.write_text(json.dumps({"mcp_token": "super-secret-token"}), encoding="utf-8")
    token_file = tmp_path / "token.txt"
    token_file.write_text("file-secret-value\n", encoding="utf-8")
    p = SecretProvider(secret_files=[secret_file], env={"MY_ENV": "env-secret"})
    assert p.get("env:MY_ENV") == "env-secret"
    assert p.get("MY_ENV") == "env-secret"
    assert p.get("secret:mcp_token") == "super-secret-token"
    assert p.get(f"file:{token_file}") == "file-secret-value"
    assert p.get("env:MISSING") == ""
    text = p.redact("using super-secret-token and file-secret-value and env-secret ok")
    assert "super-secret-token" not in text
    assert "file-secret-value" not in text
    assert "env-secret" not in text
    assert text.count("***") == 3
    nested = p.redact_obj({"a": "super-secret-token", "b": ["env-secret"]})
    assert nested == {"a": "***", "b": ["***"]}


def test_mcp_default_secret_resolver_uses_secret_file_and_redacts(tmp_path):
    from luna_industrial.industrial.mcp.client import MCPManager, MCPServer

    secret_file = tmp_path / "mcp" / "secrets.json"
    secret_file.parent.mkdir(parents=True)
    secret_file.write_text(json.dumps({"cloud": "tok-secret-123"}), encoding="utf-8")
    captured = []

    class C:
        def __init__(self, server, token):
            captured.append(token)

        def list_tools(self):
            return [{"name": "ping", "description": "p", "inputSchema": {"properties": {}}}]

        def call_tool(self, name, args):
            raise RuntimeError("failed with tok-secret-123")

    mgr = MCPManager(tmp_path / "mcp" / "servers.json", client_factory=lambda s, t: C(s, t))
    mgr.upsert(MCPServer(id="cloud", name="cloud", url="http://x/mcp", token_ref="secret:cloud"))
    assert mgr.test_connection("cloud")["ok"] is True
    assert captured[-1] == "tok-secret-123"
    tool = mgr.to_tools()[0]
    out = tool.handler({})
    assert "tok-secret-123" not in out


def test_authenticator_login_verify_and_rate_limit():
    auth = Authenticator({"alice": hash_password("correct-horse")}, secret="test-secret", per_minute=2)
    token = auth.login("alice", "correct-horse", client_key="1.2.3.4")
    assert token and auth.verify_token(token) == "alice"
    assert auth.login("alice", "wrong", client_key="9.9.9.9") is None
    assert auth.login("alice", "wrong", client_key="8.8.8.8") is None
    assert auth.login("alice", "correct-horse", client_key="1.2.3.4") is not None
    # 同一 client_key 超过每分钟 2 次后拒绝
    assert auth.login("alice", "correct-horse", client_key="1.2.3.4") is None
    plain = Authenticator({"bob": "plain-pw"}, secret="s2")
    assert plain.verify_token(plain.login("bob", "plain-pw")) == "bob"
    assert plain.login("nobody", "x") is None


def test_trace_context_and_audit_trace_id(tmp_path):
    with trace_context("tr_fixed") as tid:
        assert tid == "tr_fixed" and get_trace_id() == "tr_fixed"
    assert get_trace_id() == ""

    agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "vision_run", "args": {"model_id": "builtin-anomaly-v1", "images": ["ng.png"]}}]},
            "完成",
        ]),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=4,
    )
    p = agent.projects.create("P")
    agent.set_current_project(p.id)
    img = Image.new("RGB", (100, 100), (128, 128, 128))
    ImageDraw.Draw(img).rectangle([10, 10, 49, 49], fill=(5, 5, 5))
    img.save(agent.projects.workspace(p.id) / "ng.png")
    agent.chat("试跑")
    assert agent.turn_trace_id.startswith("tr_")
    items = agent._audit.query(days=1, limit=50, user_id="default")
    done = [i for i in items if i["event_type"] == "tool_done" and i["target"] == "vision_run"]
    assert done
    detail = json.loads(done[-1]["detail"]) if isinstance(done[-1]["detail"], str) else done[-1]["detail"]
    assert detail.get("trace_id") == agent.turn_trace_id
    traces = agent.projects.list_traces(p.id)
    tool_trace = next(t for t in traces if t["type"] == "tool_call")
    assert tool_trace["detail"].get("trace_id") == agent.turn_trace_id


def test_server_optional_auth(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]), auth_password="pw123")
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/projects").status_code == 401
    bad = client.post("/api/auth/login", json={"password": "wrong"})
    assert bad.status_code == 401
    good = client.post("/api/auth/login", json={"password": "pw123"})
    assert good.status_code == 200
    token = good.json()["token"]
    assert client.get("/api/projects", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    # cookie 同样生效
    assert client.get("/api/projects").status_code == 200
    assert client.post("/api/auth/logout").status_code == 200
    client.cookies.clear()
    assert client.get("/api/projects").status_code == 401


def test_state_snapshot_registry():
    from luna_industrial.engine.snapshot import StateSnapshotRegistry

    class Device:
        def __init__(self):
            self.value = 1

        def capture(self):
            return {"value": self.value}

        def restore(self, state):
            self.value = state["value"]

    dev = Device()
    reg = StateSnapshotRegistry()
    reg.register("plc", dev)
    assert reg.names() == ["plc"]
    snap = reg.snapshot()
    assert snap["states"]["plc"] == {"value": 1}
    dev.value = 9
    assert reg.restore_all(snap["states"]) == ["plc"]
    assert dev.value == 1
    try:
        reg.register("bad", object())
        assert False
    except TypeError:
        pass
    try:
        reg.restore("missing", {})
        assert False
    except KeyError:
        pass
    assert reg.unregister("plc") is True


def test_risk_policy_matrix_and_confirm_enrichment(tmp_path):
    from luna_industrial.industrial.policy import (
        RISK_EXTERNAL,
        RISK_PRODUCTION,
        RISK_READ,
        risk_for,
        sensitive_patch_fields,
        requires_confirmation,
    )

    assert risk_for("project_list")["level"] == RISK_READ
    assert requires_confirmation("project_list") is False
    assert risk_for("mcp__cloud__train")["level"] == RISK_EXTERNAL
    assert requires_confirmation("mcp__cloud__train") is True
    info = risk_for("solution_apply", {"patch": {"params": {"score_threshold": 0.6}}})
    assert info["level"] == RISK_PRODUCTION
    assert info["sensitive_fields"] == ["params"]
    assert sensitive_patch_fields({"judgement": {"rule": "x"}, "other": {"thresholds": [0.5]}}) == [
        "judgement", "other.thresholds"
    ]
    captured = []

    agent = IndustrialAgent(
        llm=FakeLLM([]),
        data_dir=tmp_path / "data",
        confirm=lambda name, args: captured.append((name, args)) or True,
    )
    assert agent._confirm_with_risk("solution_apply", {"patch": {"params": {"x": 1}}}) is True
    assert captured[0][0] == "solution_apply"
    assert captured[0][1]["_risk"]["level"] == RISK_PRODUCTION


def test_server_multi_user_isolation(tmp_path):
    users = {"alice": hash_password("alice-pw"), "bob": hash_password("bob-pw")}
    app = build_app(
        data_dir=tmp_path / "data",
        llm_factory=lambda uid: FakeLLM([f"你好 {uid}"]),
        auth_users=users,
    )

    def login_client(username, password):
        c = TestClient(app)
        r = c.post("/api/auth/login", json={"username": username, "password": password})
        assert r.status_code == 200, r.text
        return c

    alice = login_client("alice", "alice-pw")
    bob = login_client("bob", "bob-pw")
    assert alice.get("/api/info").json()["user_id"] == "alice"
    assert bob.get("/api/info").json()["user_id"] == "bob"

    p = alice.post("/api/projects", json={"name": "Alice项目"}).json()["project"]
    assert alice.post("/api/projects/switch", json={"project_id": p["id"]}).status_code == 200
    assert alice.get("/api/info").json()["current_project_id"] == p["id"]
    # bob 看不到 alice 的项目，也不能访问/切换
    assert bob.get("/api/projects").json()["projects"] == []
    assert bob.get("/api/projects/" + p["id"]).status_code == 404
    assert bob.post("/api/projects/switch", json={"project_id": p["id"]}).status_code == 404
    assert bob.get("/api/info").json()["current_project_id"] is None
    # 各自对话使用各自 Agent，不串上下文
    assert alice.post("/api/solutions", json={"project_id": p["id"], "name": "A方案", "spec": {}}).status_code == 200
    with bob.stream("POST", "/api/chat", json={"message": "hi"}) as resp:
        body = "".join(resp.iter_text())
    assert "你好 bob" in body
    assert bob.get("/api/projects").json()["projects"] == []
    # alice 的状态不受影响
    assert alice.get("/api/info").json()["current_project_id"] == p["id"]
