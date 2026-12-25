"""RAG 知识库：文档管理、BM25 检索、工具与 API 集成。"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.knowledge import KnowledgeService
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.server import build_app

from _fakes import FakeLLM


def _setup(tmp_path):
    base = tmp_path / "data"
    projects = ProjectStore(base)
    p = projects.create("P", owner="default")
    ks = KnowledgeService(projects, data_dir=base, model_name="")
    return projects, ks, p


def test_knowledge_add_list_search_project_and_global(tmp_path):
    projects, ks, p = _setup(tmp_path)
    g = ks.add_document(
        "通用规范/判定标准.md",
        "# 判定标准\n\n## 缺陷判定\n缺陷面积超过阈值时判为 NG，需记录 run_id。\n",
        scope="global",
    )
    assert g["ok"] is True and g["chunks"] >= 1
    pd = ks.add_document(
        "工件A说明.md",
        "# 工件A\n\n## 拍照要求\n连接器端子拍照需要环形光，曝光 9000 微秒，避免反光。\n",
        scope="project",
        project_id=p.id,
    )
    assert pd["ok"] is True
    docs = ks.list_documents(p.id)
    assert {d["name"] for d in docs} == {"通用规范/判定标准.md", "工件A说明.md"}
    assert ks.summary(p.id)["global_docs"] == 1 and ks.summary(p.id)["project_docs"] == 1

    hits = ks.search("连接器端子拍照用什么光", project_id=p.id)
    assert hits and hits[0]["scope"] == "project"
    assert "环形光" in hits[0]["text"]
    assert "工件A说明.md" in hits[0]["section"]
    hits2 = ks.search("缺陷面积超过阈值", project_id=p.id)
    assert hits2 and any(h["scope"] == "global" and "NG" in h["text"] for h in hits2)

    # 覆盖与删除
    try:
        ks.add_document("工件A说明.md", "新内容", scope="project", project_id=p.id)
        assert False
    except ValueError:
        pass
    ks.add_document("工件A说明.md", "新内容", scope="project", project_id=p.id, overwrite=True)
    assert "新内容" in ks.search("新内容", project_id=p.id)[0]["text"]
    ks.delete_document("工件A说明.md", scope="project", project_id=p.id)
    assert all(d["name"] != "工件A说明.md" for d in ks.list_documents(p.id))
    assert not ks.search("环形光", project_id=p.id)


def test_knowledge_security_and_owner_isolation(tmp_path):
    projects, ks, p = _setup(tmp_path)
    for bad in ("../evil.md", "..\\evil.md", "", "a/../../b.md"):
        try:
            ks.add_document(bad, "x", scope="project", project_id=p.id)
            assert False, bad
        except ValueError:
            pass
    try:
        ks.add_document("ok.md", "x", scope="project", project_id=p.id, user_id="other")
        assert False
    except KeyError:
        pass
    ks.add_document("ok.md", "内容", scope="project", project_id=p.id)
    try:
        ks.search("内容", project_id=p.id, user_id="other")
        assert False
    except KeyError:
        pass


def test_knowledge_tools_and_agent_system_prompt(tmp_path):
    ks_agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "knowledge_add", "args": {
                "name": "缺陷手册.md",
                "content": "# 手册\n\n## 阈值\n判定阈值建议 0.55。",
            }}]},
            {"tool_calls": [{"name": "knowledge_search", "args": {"query": "阈值 建议"}}]},
            "知识库已更新",
        ]),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=6,
    )
    p = ks_agent.projects.create("P")
    ks_agent.set_current_project(p.id)
    assert "知识库" in ks_agent._build_system_prompt()
    assert "知识库已更新" in ks_agent.chat("请把手册加入知识库并检索")
    tool_msgs = [json.loads(m["content"]) for m in ks_agent.messages if m.get("role") == "tool"]
    assert any(t.get("ok") is True and t.get("name") == "缺陷手册.md" for t in tool_msgs)
    search_payload = next(t for t in tool_msgs if "hits" in t)
    assert search_payload["hits"] and "0.55" in search_payload["hits"][0]["text"]
    assert "缺陷手册.md" in ks_agent._build_system_prompt()


def test_knowledge_server_routes(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    client.post("/api/projects/switch", json={"project_id": pid})
    r = client.post("/api/knowledge", json={
        "name": "项目规范.md",
        "content": "# 规范\n\n## 拍照\n使用硬触发并固定曝光。",
        "scope": "project",
        "project_id": pid,
    })
    assert r.status_code == 200, r.text
    assert r.json()["chunks"] >= 1
    r = client.post("/api/knowledge", json={
        "name": "全局规范.md", "content": "# 全局\n\n## 复现\n同输入同参数结果一致。", "scope": "global",
    })
    assert r.status_code == 200, r.text
    summary = client.get("/api/knowledge", params={"project_id": pid}).json()
    assert summary["global_docs"] == 1 and summary["project_docs"] == 1
    hits = client.post("/api/knowledge/search", json={"query": "硬触发 曝光", "project_id": pid}).json()["hits"]
    assert hits and "硬触发" in hits[0]["text"]
    assert client.delete("/api/knowledge", params={"scope": "project", "name": "项目规范.md", "project_id": pid}).status_code == 200
    assert client.get("/api/knowledge", params={"project_id": pid}).json()["project_docs"] == 0
