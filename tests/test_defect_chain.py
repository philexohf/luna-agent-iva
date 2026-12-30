"""缺陷检测场景完整流程模板闭环 + 导出报告（含逐图与真值评估）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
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


@pytest.mark.parametrize("case", ["normal", "stale", "replace", "gate", "bypass", "wrong_params"])
def test_defect_inspection_chain_full_loop_and_export(tmp_path, case):
    chain_path = Path(__file__).resolve().parents[1] / "industrial" / "chains" / "defect-inspection.yaml"

    def step_trial(messages):
        if case == "replace" and len(agent.runs.list(p.id)) == 1:
            ng.save(ws / "ok.png")
        sid = _find_solution_id(messages)
        assert sid, "未能在工具结果中找到 solution_id"
        return {"tool_calls": [{"name": "vision_run", "args": {
            "model_id": "builtin-anomaly-v1",
            "images": ["ok.png", "ng.png"],
            **({"params": {"score_threshold": 0.9}} if case == "wrong_params" else {}),
            "solution_id": sid,
        }}]}

    def step_review(messages):
        if case == "stale":
            ng.save(ws / "ok.png")
        sid = _find_solution_id(messages)
        return {"tool_calls": [{"name": "solution_apply", "args": {
            "solution_id": sid,
            "patch": ({"quality_gate": {"max_fp": 100}} if case == "bypass"
                      else {"params": {"score_threshold": 0.55}}),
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
                **({"quality_gate": {}} if case in ("gate", "bypass") else {}),
            },
        }}]},
        step_trial,
        *([] if case == "wrong_params" else [step_review]),
        *([step_trial] if case in ("normal", "gate", "replace") else []),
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
    chain = agent._chain
    answer = agent.chat("请按缺陷检测流程搭建端子检测方案")
    assert "缺陷检测方案摘要" in answer
    assert agent._chain is None or not agent._chain.active

    solutions = agent.solutions.list(p.id)
    assert len(solutions) == 1
    sol = solutions[0]
    if case != "normal":
        assert chain.step_log[-2]["reason"] == "failover"
        assert llm.calls[-1]["tools"] is None
        assert ("回归门禁未通过" if case == "gate" else "尚未验证") in answer
        assert sol.version == (2 if case in ("replace", "gate") else 1)
        return
    assert sol.version == 2
    runs = agent.runs.list(p.id)
    assert len(runs) == 2 and all(r.status == "succeeded" and r.solution_id == sol.id for r in runs)
    versions = {r.solution_version: r for r in runs}
    assert versions[1].params["score_threshold"] == 0.5
    assert versions[2].params["score_threshold"] == 0.55
    by_file = {r["file"]: r["verdict"] for r in versions[2].results}
    assert by_file == {"ok.png": "OK", "ng.png": "NG"}

    evidence = [json.loads(m["content"])["evidence"] for m in agent.messages
                if m["role"] == "tool" and '"evidence":' in m["content"]][-1]
    assert evidence["run_id"] == versions[2].id
    assert evidence["trial"]["run_id"] == versions[1].id
    assert evidence["trial"]["evaluation_id"] != evidence["evaluation_id"]
    assert evidence["gate"]["status"] == "warn" and "未做回归验收" in answer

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
