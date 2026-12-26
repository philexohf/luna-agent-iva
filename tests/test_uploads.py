"""上传附件、read_upload 工具与 chat 附件注入。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from luna_industrial.industrial.server import build_app

from _fakes import FakeLLM


def _client(tmp_path, script=None):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM(script or []))
    return TestClient(app), app


def _project(client):
    pid = client.post("/api/projects", json={"name": "P", "spec": {}}).json()["project"]["id"]
    client.post("/api/projects/switch", json={"project_id": pid})
    return pid


def test_upload_list_read_delete_and_chat_injection(tmp_path):
    client, app = _client(tmp_path, script=["已收到附件。"])
    pid = _project(client)
    r = client.post(
        f"/api/projects/{pid}/uploads",
        files={"file": ("标准.md", "# 判定标准\n缺陷面积超过 2% 判 NG".encode("utf-8"), "text/markdown")},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is True and data["file_id"]
    fid = data["file_id"]
    assert "缺陷面积" in data["preview"]

    listed = client.get(f"/api/projects/{pid}/uploads").json()["uploads"]
    assert any(item["file_id"] == fid for item in listed)

    tool = app.state.agent.tool_map["read_upload"]
    assert tool.readonly is True
    text = tool.handler({"file_id": fid})
    assert "缺陷面积超过 2% 判 NG" in text

    with client.stream("POST", "/api/chat", json={"message": "按附件判断", "attachments": [fid]}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "已收到附件" in body
    user_msgs = [m for m in app.state.agent.messages if m.get("role") == "user"]
    assert user_msgs and "缺陷面积超过 2% 判 NG" in str(user_msgs[-1]["content"])

    deleted = client.delete(f"/api/projects/{pid}/uploads/{fid}")
    assert deleted.status_code == 200 and deleted.json()["ok"] is True
    assert client.get(f"/api/projects/{pid}/uploads").json()["uploads"] == []


def test_upload_rejects_invalid_image_and_unknown_attachment(tmp_path):
    client, _ = _client(tmp_path, script=["ok"])
    pid = _project(client)
    r = client.post(
        f"/api/projects/{pid}/uploads",
        files={"file": ("bad.png", b"not-a-real-png", "image/png")},
    )
    assert r.status_code == 400
    with client.stream("POST", "/api/chat", json={"message": "看看", "attachments": ["deadbeef0000"]}) as resp:
        assert resp.status_code == 400
        assert "404" not in "".join(resp.iter_text())
