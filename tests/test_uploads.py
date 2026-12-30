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
    listed_item = next(item for item in listed if item["file_id"] == fid)
    assert "缺陷面积" in listed_item["preview"]
    text_resp = client.get(f"/api/projects/{pid}/uploads/{fid}/text")
    assert text_resp.status_code == 200 and "缺陷面积" in text_resp.json()["content"]
    raw_resp = client.get(f"/api/projects/{pid}/uploads/{fid}/raw")
    assert raw_resp.status_code == 200 and "判定标准" in raw_resp.text
    dl_resp = client.get(f"/api/projects/{pid}/uploads/{fid}/raw?download=1")
    assert dl_resp.status_code == 200 and "attachment" in dl_resp.headers.get("content-disposition", "")
    assert client.get(f"/api/projects/{pid}/uploads/deadbeef0000/raw").status_code == 404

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


def test_save_upload_sanitizes_lone_surrogates(tmp_path, monkeypatch):
    import luna_industrial.engine.uploads as uploads

    monkeypatch.setattr(uploads, "extract_text", lambda _path, _ext: (True, "公式 \ud835 正常文本"))
    ok, file_id, meta = uploads.save_upload(str(tmp_path), "paper.pdf", b"%PDF-1.4\n", {"max_size_mb": 20})
    assert ok and meta is not None and meta["file_id"] == file_id
    saved = (tmp_path / f"{file_id}.txt").read_text(encoding="utf-8")
    assert "正常文本" in saved and "\ud835" not in saved
    assert uploads.upload_meta(str(tmp_path), file_id)["preview"].startswith("公式")


def test_upload_raw_downloads_active_content_and_serves_images_inline(tmp_path):
    client, _ = _client(tmp_path)
    pid = _project(client)
    html = b"<html><script>alert(1)</script></html>"
    up = client.post(
        f"/api/projects/{pid}/uploads",
        files={"file": ("evil.html", html, "text/html")},
    )
    assert up.status_code == 200, up.text
    fid = up.json()["file_id"]
    raw = client.get(f"/api/projects/{pid}/uploads/{fid}/raw")
    assert raw.status_code == 200 and "<script>" in raw.text
    assert raw.headers["content-type"].startswith("application/octet-stream")
    assert "attachment" in raw.headers.get("content-disposition", "")
    assert raw.headers.get("x-content-type-options") == "nosniff"
    dl = client.get(f"/api/projects/{pid}/uploads/{fid}/raw?download=1")
    assert dl.status_code == 200 and "attachment" in dl.headers.get("content-disposition", "")

    png = b"\x89PNG\r\n\x1a\n" + b"demo"
    up_img = client.post(
        f"/api/projects/{pid}/uploads",
        files={"file": ("ok.png", png, "image/png")},
    )
    assert up_img.status_code == 200, up_img.text
    img_id = up_img.json()["file_id"]
    inline = client.get(f"/api/projects/{pid}/uploads/{img_id}/raw")
    assert inline.status_code == 200 and inline.content == png
    assert inline.headers["content-type"].startswith("image/png")
    assert "attachment" not in inline.headers.get("content-disposition", "")
    assert inline.headers.get("x-content-type-options") == "nosniff"
    img_dl = client.get(f"/api/projects/{pid}/uploads/{img_id}/raw?download=1")
    assert img_dl.status_code == 200 and "attachment" in img_dl.headers.get("content-disposition", "")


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
