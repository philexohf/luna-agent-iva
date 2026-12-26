"""工作区文件文本提取与 read_project_file（PDF / Word / 文本）。"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.server import build_app

from _fakes import FakeLLM


def test_workspace_text_extract_and_read_project_file(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    client.post("/api/projects/switch", json={"project_id": pid})
    ws = app.state.agent.projects.workspace(pid)
    (ws / "notes").mkdir(parents=True, exist_ok=True)
    (ws / "notes" / "spec.md").write_text("# 规格\n节拍 300ms", encoding="utf-8")

    r = client.get(f"/api/projects/{pid}/files/notes/spec.md", params={"extract": 1})
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True and data["kind"] == "text"
    assert "节拍 300ms" in data["content"]

    tool = app.state.agent.tool_map["read_project_file"]
    assert tool.readonly is True
    out = json.loads(tool.handler({"path": "notes/spec.md"}))
    assert out["ok"] is True and "节拍 300ms" in out["content"]
    blocked = tool.handler({"path": ".env"})
    assert "禁止" in blocked or "失败" in blocked
