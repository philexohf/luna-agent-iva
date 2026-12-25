"""预览接口：叠加图与工作区图片安全访问、方案 diff/rollback。"""

from __future__ import annotations

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from luna_industrial.industrial.server import build_app

from _fakes import FakeLLM


def test_preview_overlay_and_safe_file_serving(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    client = TestClient(app)
    agent = app.state.agent
    p = agent.projects.create("P")
    ws = agent.projects.workspace(p.id)
    ok = Image.new("RGB", (160, 160), (128, 128, 128))
    ok.save(ws / "ok.png")
    ng = Image.new("RGB", (160, 160), (128, 128, 128))
    ImageDraw.Draw(ng).rectangle([40, 40, 79, 79], fill=(5, 5, 5))
    ng.save(ws / "ng.png")
    (ws / "api_key.json").write_text('{"deepseek":"secret"}', encoding="utf-8")
    client.post("/api/projects/switch", json={"project_id": p.id})
    sol = client.post("/api/solutions", json={
        "project_id": p.id,
        "name": "S",
        "spec": {"model": {"id": "builtin-anomaly-v1"}, "params": {"score_threshold": 0.5}},
    }).json()["solution"]
    run_id = agent.vision.run(
        model_id="builtin-anomaly-v1",
        images=["ok.png", "ng.png"],
        project_id=p.id,
        solution_id=sol["id"],
    )
    preview = client.get(f"/api/solutions/{sol['id']}/preview").json()
    assert preview["verified"] is True
    assert len(preview["overlay_urls"]) == 2
    for url in preview["overlay_urls"]:
        r = client.get(url)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("image/png")

    # 工作区图片可读；凭据被拒绝；路径逃逸被拒绝
    r = client.get(f"/api/projects/{p.id}/files/ng.png")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/png")
    assert client.get(f"/api/projects/{p.id}/files/api_key.json").status_code == 403
    assert client.get(f"/api/projects/{p.id}/files/../outside.png").status_code in (403, 404)
    assert client.get(f"/api/runs/{run_id}/overlays/..%2F..%2Fproject.json").status_code in (400, 404)

    # 删除工作区文件：正常文件可删、凭据拒绝、路径逃逸拒绝
    (ws / "captures" / "acq_x").mkdir(parents=True, exist_ok=True)
    (ws / "captures" / "acq_x" / "frame_0000.jpg").write_bytes(b"fake-jpg")
    r = client.delete(f"/api/projects/{p.id}/files/captures/acq_x/frame_0000.jpg")
    assert r.status_code == 200 and r.json()["ok"] is True
    assert not (ws / "captures" / "acq_x" / "frame_0000.jpg").exists()
    assert client.delete(f"/api/projects/{p.id}/files/api_key.json").status_code == 403
    assert client.delete(f"/api/projects/{p.id}/files/../outside.png").status_code in (403, 404, 405)

    # 方案 diff / rollback 接口联动
    v2 = client.patch(f"/api/solutions/{sol['id']}", json={"patch": {"params": {"score_threshold": 0.6}}}).json()["version"]
    assert v2["version"] == 2
    diff = client.get(f"/api/solutions/{sol['id']}/diff", params={"v1": 1, "v2": 2}).json()
    assert any(c["path"] == "params.score_threshold" for c in diff["changes"])
    rb = client.post(f"/api/solutions/{sol['id']}/rollback", json={"version": 1}).json()
    assert rb["version"]["version"] == 3
    preview2 = client.get(f"/api/solutions/{sol['id']}/preview").json()
    assert preview2["version"] == 3
