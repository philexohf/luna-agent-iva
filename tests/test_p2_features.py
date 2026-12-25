"""P2：plan 只读阶段、候选方案对比、效果反馈/基线对比/回归集、诊断证据包。"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.server import build_app

from _fakes import FakeLLM


def _make_agent(tmp_path, script=None, **kwargs):
    agent = IndustrialAgent(
        llm=FakeLLM(script or []),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=6,
        **kwargs,
    )
    p = agent.projects.create("P")
    agent.set_current_project(p.id)
    return agent, p


def test_plan_phase_readonly_blocks_writes_and_allows_proposals(tmp_path):
    agent, p = _make_agent(tmp_path)
    assert "vision_run" in {t.name for t in agent.tools}
    agent.set_phase("plan")
    names = {t.name for t in agent.tools}
    assert "vision_run" not in names and "solution_apply" not in names and "solution_export" not in names
    assert {"read", "solution_create", "solution_compare", "ask_user", "requirements_assess", "feedback_list"} <= names
    out = agent._execute_tool("vision_run", {"model_id": "builtin-anomaly-v1", "images": ["x.png"]})
    assert out.startswith("安全拒绝") and "plan" in out
    agent.set_phase("execute")
    assert "vision_run" in {t.name for t in agent.tools}
    assert agent.phase == "execute"

    app = build_app(data_dir=tmp_path / "srv", llm=FakeLLM([]))
    client = TestClient(app)
    assert client.get("/api/phase").json()["phase"] == "execute"
    assert client.post("/api/phase", json={"phase": "plan"}).json()["phase"] == "plan"
    assert client.get("/api/info").json()["phase"] == "plan"
    assert client.post("/api/phase", json={"phase": "bad"}).status_code == 400


def test_solution_compare_tool_and_api(tmp_path):
    agent, p = _make_agent(tmp_path)
    agent.solutions.create(p.id, "方案A", {
        "model": {"id": "builtin-anomaly-v1"},
        "comparison": {"title": "阈值法", "cost": "低", "risk": "漏检中", "validation": "50 张样图对比召回", "recommended": True},
    }, user_id="default")
    agent.solutions.create(p.id, "方案B", {
        "model": {"id": "builtin-anomaly-v1"},
        "comparison": {"title": "分割模型", "cost": "高（需 GPU）", "risk": "误检低", "validation": "离线批次评测", "recommended": False},
    }, user_id="default")
    tools = {t.name: t for t in agent.tools}
    out = json.loads(tools["solution_compare"].handler({}))
    assert len(out["proposals"]) == 2
    by_title = {r["title"]: r for r in out["proposals"]}
    assert by_title["阈值法"]["recommended"] is True
    assert by_title["分割模型"]["cost"] == "高（需 GPU）"
    assert "推荐" in out["table"]

    app = build_app(data_dir=tmp_path / "srv", llm=FakeLLM([]))
    client = TestClient(app)
    pid = p.id
    # 用独立服务端目录重新创建两个方案验证 API
    pid2 = client.post("/api/projects", json={"name": "P2"}).json()["project"]["id"]
    for title, rec in [("A", True), ("B", False)]:
        client.post("/api/solutions", json={
            "project_id": pid2, "name": f"方案{title}",
            "spec": {"comparison": {"title": title, "cost": "低", "risk": "中", "validation": "样图", "recommended": rec}},
        })
    rows = client.get(f"/api/projects/{pid2}/solutions-compare").json()["proposals"]
    assert {r["title"] for r in rows} == {"A", "B"}
    _ = pid


def test_feedback_compare_regression_end_to_end(tmp_path):
    agent, p = _make_agent(tmp_path)
    ws = agent.projects.workspace(p.id)
    img = Image.new("RGB", (160, 160), (128, 128, 128))
    ImageDraw.Draw(img).rectangle([60, 60, 63, 63], fill=(5, 5, 5))  # 16px 小暗斑
    img.save(ws / "spot.png")
    run_bad = agent.vision.run(
        model_id="builtin-anomaly-v1", images=["spot.png"], params={"min_area": 1}, project_id=p.id, user_id="default"
    )
    time.sleep(0.02)
    run_good = agent.vision.run(
        model_id="builtin-anomaly-v1", images=["spot.png"], params={"min_area": 100}, project_id=p.id, user_id="default"
    )
    assert agent.runs.get(run_bad).results[0]["verdict"] == "NG"
    assert agent.runs.get(run_good).results[0]["verdict"] == "OK"

    fb = agent.feedback.create(
        p.id, kind="false_positive", sample="spot.png", expected_verdict="OK", priority="high",
        expected="小暗斑属于可接受纹理，应判 OK", user_id="default",
    )
    assert fb["current_run_id"] == run_good
    assert fb["baseline_run_id"] == run_bad
    assert fb["actual_verdict"] == "OK"

    cmp = agent.feedback.compare(fb["id"], user_id="default")
    assert cmp["baseline"]["verdict"] == "NG" and cmp["current"]["verdict"] == "OK"
    assert cmp["changed"] is True and cmp["verdict_fixed"] is True

    agent.feedback.add_regression(p.id, sample="spot.png", expected_verdict="OK", feedback_id=fb["id"], user_id="default")
    ev_bad = agent.feedback.evaluate_regression(run_bad, user_id="default")
    assert ev_bad["labeled"] is True and ev_bad["fp"] == 1 and ev_bad["accuracy"] == 0.0
    ev_good = agent.feedback.evaluate_regression(run_good, user_id="default")
    assert ev_good["tn"] == 1 and ev_good["accuracy"] == 1.0

    # 工具链路
    tools = {t.name: t for t in agent.tools}
    listed = json.loads(tools["feedback_list"].handler({}))
    assert listed["feedback"][0]["id"] == fb["id"]
    compared = json.loads(tools["feedback_compare"].handler({"feedback_id": fb["id"]}))
    assert compared["verdict_fixed"] is True
    evaluated = json.loads(tools["regression_eval"].handler({"run_id": run_good}))
    assert evaluated["accuracy"] == 1.0

    # 服务端路由
    app = build_app(data_dir=tmp_path / "srv", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    # 在服务端工作区放一张图，便于创建反馈/回归
    ws_path = Path(app.state.agent.projects.workspace(pid))
    img.save(ws_path / "spot.png")
    r = client.post(f"/api/projects/{pid}/feedback", json={
        "kind": "false_positive", "sample": "spot.png", "expected_verdict": "OK", "priority": "high",
    })
    assert r.status_code == 200, r.text
    fid = r.json()["feedback"]["id"]
    assert client.get(f"/api/projects/{pid}/feedback").json()["feedback"][0]["id"] == fid
    assert client.post(f"/api/feedback/{fid}/compare", json={}).status_code == 200
    assert client.post(f"/api/feedback/{fid}/status", json={"status": "verified"}).status_code == 200
    assert client.post(f"/api/projects/{pid}/regression", json={"sample": "spot.png", "expected_verdict": "OK"}).status_code == 200
    assert len(client.get(f"/api/projects/{pid}/regression").json()["entries"]) == 1


def test_diagnostics_bundle_and_api(tmp_path):
    agent, p = _make_agent(tmp_path)
    ws = agent.projects.workspace(p.id)
    Image.new("RGB", (160, 160), (128, 128, 128)).save(ws / "ok.png")
    agent.vision.run(model_id="builtin-anomaly-v1", images=["ok.png"], project_id=p.id, user_id="default")
    agent.feedback.create(p.id, kind="false_negative", sample="ok.png", expected_verdict="NG", user_id="default")
    bundle = agent.diagnostics.collect(p.id, user_id="default", note="现场误判排查")
    assert bundle["ok"] is True
    out_dir = Path(bundle["dir"])
    assert (out_dir / "bundle.json").is_file() and (out_dir / "report.md").is_file()
    zip_path = Path(bundle["zip_path"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert "bundle.json" in names and "report.md" in names
        report = zf.read("report.md").decode("utf-8")
        assert "排查说明" in report and "效果反馈工单" in report
    data = json.loads((out_dir / "bundle.json").read_text(encoding="utf-8"))
    assert len(data["runs"]) == 1 and len(data["feedback"]) == 1
    assert data["requirements"]["complete"] is False
    assert "api_key" not in json.dumps(data, ensure_ascii=False).lower()
    assert agent.diagnostics.get(bundle["diagnostics_id"], user_id="default")["diagnostics_id"] == bundle["diagnostics_id"]
    assert agent.diagnostics.list(p.id, user_id="default")[0]["diagnostics_id"] == bundle["diagnostics_id"]

    tools = {t.name: t for t in agent.tools}
    listed = json.loads(tools["diagnostics_list"].handler({}))
    assert listed["diagnostics"][0]["diagnostics_id"] == bundle["diagnostics_id"]

    app = build_app(data_dir=tmp_path / "srv", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    r = client.post(f"/api/projects/{pid}/diagnostics", json={"note": "现场反馈"})
    assert r.status_code == 200, r.text
    diag_id = r.json()["diagnostics_id"]
    assert client.get(f"/api/projects/{pid}/diagnostics").json()["diagnostics"][0]["diagnostics_id"] == diag_id
    assert client.get(f"/api/diagnostics/{diag_id}").json()["bundle"]["diagnostics_id"] == diag_id
