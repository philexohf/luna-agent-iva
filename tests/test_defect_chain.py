"""缺陷检测场景完整流程模板闭环 + 导出报告（含逐图与真值评估）。"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from luna_industrial.industrial.agent import IndustrialAgent

from _fakes import FakeLLM


def _find_solution_id(messages):
    import re

    for msg in reversed(messages):
        if msg.get("role") != "tool":
            continue
        content = msg.get("content") or ""
        try:
            data = json.loads(content)
        except Exception:
            data = None
        if isinstance(data, dict) and isinstance(data.get("solution"), dict) and data["solution"].get("id"):
            return data["solution"]["id"]
        m = re.search(r"sol_[0-9a-f]{12}", content)
        if m:
            return m.group(0)
    return None


def test_defect_inspection_chain_full_loop_and_export(tmp_path):
    chain_path = Path(__file__).resolve().parents[1] / "industrial" / "chains" / "defect-inspection.yaml"

    def step_trial(messages):
        sid = _find_solution_id(messages)
        assert sid, "未能在工具结果中找到 solution_id"
        return {"tool_calls": [{"name": "vision_run", "args": {
            "model_id": "builtin-anomaly-v1",
            "images": ["ok.png", "ng.png"],
            "solution_id": sid,
        }}]}

    def step_review(messages):
        sid = _find_solution_id(messages)
        return {"tool_calls": [{"name": "solution_apply", "args": {
            "solution_id": sid,
            "patch": {"params": {"score_threshold": 0.55}},
            "reason": "定稿",
        }}]}

    llm = FakeLLM([
        {"tool_calls": [{"name": "project_update", "args": {
            "patch": {"workpiece": "连接器端子", "defect_types": ["划伤", "缺料"], "cycle_time_ms": 300}
        }}]},
        {"tool_calls": [{"name": "solution_create", "args": {
            "name": "端子缺陷检测",
            "spec": {
                "model": {"id": "builtin-anomaly-v1"},
                "params": {"score_threshold": 0.5},
                "truth_path": "truth.json",
            },
        }}]},
        step_trial,
        step_review,
        step_trial,
        "缺陷检测方案摘要：模型 builtin-anomaly-v1，按 RunRecord 判定，已定稿 v2。",
    ])
    agent = IndustrialAgent(
        llm=llm,
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=12,
    )
    p = agent.projects.create("连接器端子", {"workpiece": "端子"})
    agent.set_current_project(p.id)
    ws = agent.projects.workspace(p.id)
    Image.new("RGB", (160, 160), (128, 128, 128)).save(ws / "ok.png")
    ng = Image.new("RGB", (160, 160), (128, 128, 128))
    ImageDraw.Draw(ng).rectangle([40, 40, 79, 79], fill=(5, 5, 5))
    ng.save(ws / "ng.png")
    (ws / "truth.json").write_text(json.dumps({"ok.png": "OK", "ng.png": "NG"}), encoding="utf-8")

    agent.set_chain_yaml(chain_path)
    answer = agent.chat("请按缺陷检测流程搭建端子检测方案")
    assert "缺陷检测方案摘要" in answer
    assert agent._chain is None or not agent._chain.active

    solutions = agent.solutions.list(p.id)
    assert len(solutions) == 1
    sol = solutions[0]
    assert sol.version == 2
    runs = agent.runs.list(p.id)
    assert len(runs) == 2 and all(r.status == "succeeded" and r.solution_id == sol.id for r in runs)
    versions = {r.solution_version: r for r in runs}
    assert versions[1].params["score_threshold"] == 0.5
    assert versions[2].params["score_threshold"] == 0.55
    by_file = {r["file"]: r["verdict"] for r in versions[2].results}
    assert by_file == {"ok.png": "OK", "ng.png": "NG"}

    tools = {t.name: t for t in agent.tools}
    exported = json.loads(tools["solution_export"].handler({"solution_id": sol.id}))
    assert exported["ok"] is True
    report = (Path(exported["package_dir"]) / "report.md").read_text(encoding="utf-8")
    assert "逐图结果" in report and "ng.png" in report
    assert "真值评估" in report and "recall=1.0" in report
    manifest = json.loads((Path(exported["package_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_run_id"] == versions[2].id
    assert manifest["truth_metrics"]["precision"] == 1.0
    assert manifest["metrics"]["ng"] == 1
