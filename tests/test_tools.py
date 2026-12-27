"""工业工具工厂：schema 证据字段禁令、审批 fail-closed、闭环工具链。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from luna_industrial.engine.tools import is_failed_result
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.runs import RunStore
from luna_industrial.industrial.solution import SolutionStore
from luna_industrial.industrial.tools import make_tools
from luna_industrial.industrial.vision.models import VisionModelRegistry
from luna_industrial.industrial.vision.runner import VisionRunner


def _allow(_name, _args):
    return True


def _deny(_name, _args):
    return False


def _ctx(tmp_path, confirm=_allow):
    projects = ProjectStore(tmp_path)
    p = projects.create("连接器", {"workpiece": "端子"})
    solutions = SolutionStore(projects)
    runs = RunStore(projects)
    runner = VisionRunner(projects, runs, VisionModelRegistry(tmp_path))
    current = {"pid": p.id}
    tools = make_tools(
        projects=projects,
        solutions=solutions,
        runs=runs,
        vision_runner=runner,
        user_id="default",
        confirm=confirm,
        get_current_project=lambda: current["pid"],
        set_current_project=lambda pid: current.__setitem__("pid", pid),
        project_root=str(projects.workspace(p.id)),
        include_engine=False,
    )
    return projects, solutions, runs, runner, {t.name: t for t in tools}, p


def _img(ws: Path, name: str, dark=False):
    img = Image.new("RGB", (120, 120), (128, 128, 128))
    if dark:
        ImageDraw.Draw(img).rectangle([20, 20, 59, 59], fill=(5, 5, 5))
    img.save(ws / name)


def test_tool_schema_has_no_fake_evidence_fields(tmp_path):
    *_, tools, _ = _ctx(tmp_path)
    vision_run = tools["vision_run"]
    assert set(vision_run.parameters) == {
        "model_id", "images", "params", "solution_id", "solution_version", "seed", "device", "background"
    }
    for forbidden in ("results", "seed_results", "cost", "truth_source"):
        assert forbidden not in vision_run.parameters
    assert vision_run.requires_confirmation() is True
    assert tools["solution_export"].requires_confirmation() is True
    assert tools["solution_apply"].requires_confirmation() is True
    assert tools["project_memory_read"].readonly is True


def test_confirm_fail_closed(tmp_path):
    *_, tools, p = _ctx(tmp_path, confirm=_deny)
    out = tools["solution_create"].handler({"name": "S", "spec": {}})
    assert out.startswith("安全拒绝") and is_failed_result(out)
    *_, tools2, _ = _ctx(tmp_path / "b", confirm=None)
    out2 = tools2["project_update"].handler({"patch": {"x": 1}})
    assert out2.startswith("安全拒绝") and is_failed_result(out2)
    # 只读工具不需要确认
    assert not tools2["project_list"].handler({}).startswith("安全拒绝")


def test_project_tools_and_memory(tmp_path):
    *_, tools, p = _ctx(tmp_path)
    listed = json.loads(tools["project_list"].handler({}))
    assert listed["current_project_id"] == p.id and len(listed["projects"]) == 1
    out = json.loads(tools["project_update"].handler({"patch": {"cycle_time_ms": 250}}))
    assert out["project"]["spec"]["cycle_time_ms"] == 250
    mem = json.loads(tools["project_memory_append"].handler({
        "section": "已验证结论", "text": "run_abc: 阈值 0.5 召回 0.96"
    }))
    assert "run_abc" in mem["memory"]
    read = json.loads(tools["project_memory_read"].handler({}))
    assert "run_abc" in read["memory"]
    out2 = tools["project_update"].handler({"patch": "bad"})
    assert out2.startswith("参数错误: ") and is_failed_result(out2)


def test_full_closed_loop_with_export(tmp_path):
    projects, solutions, runs, runner, tools, p = _ctx(tmp_path)
    ws = projects.workspace(p.id)
    _img(ws, "ok.png")
    _img(ws, "ng.png", dark=True)
    _img(ws, "ng2.png", dark=True)
    (ws / "truth.json").write_text(json.dumps({"ok.png": "OK", "ng.png": "NG", "ng2.png": "NG"}), encoding="utf-8")

    sol = json.loads(tools["solution_create"].handler({
        "name": "端子缺陷检测",
        "spec": {
            "model": {"id": "builtin-anomaly-v1"},
            "params": {"score_threshold": 0.5},
            "truth_path": "truth.json",
        },
    }))["solution"]
    sid = sol["id"]
    run_out = json.loads(tools["vision_run"].handler({
        "model_id": "builtin-anomaly-v1",
        "images": ["ok.png", "ng.png", "ng2.png"],
        "params": {"score_threshold": 0.5},
        "solution_id": sid,
    }))
    assert run_out["ok"] is True and run_out["metrics"]["ng"] == 2
    run_id = run_out["run_id"]
    rec = runs.get(run_id)
    assert rec.solution_id == sid and rec.solution_version == 1 and rec.spec_hash
    metrics = json.loads(tools["vision_metrics"].handler({"run_id": run_id, "truth_path": "truth.json"}))
    assert metrics["recall"] == 1.0 and metrics["precision"] == 1.0
    overlays = json.loads(tools["vision_overlay"].handler({"run_id": run_id}))
    assert len(overlays["overlays"]) == 3 and all(Path(x).is_file() for x in overlays["overlays"])

    applied = json.loads(tools["solution_apply"].handler({
        "solution_id": sid, "patch": {"params": {"score_threshold": 0.6}}, "reason": "定稿"
    }))
    assert applied["version"]["version"] == 2
    diff = json.loads(tools["solution_diff"].handler({"solution_id": sid, "v1": 1, "v2": 2}))
    assert any(c["path"] == "params.score_threshold" for c in diff["changes"])
    preview = json.loads(tools["solution_preview"].handler({"solution_id": sid}))
    assert preview["verified"] is False and preview["latest_run"] is None
    assert preview["recent_runs"][0]["run_id"] == run_id
    old = json.loads(tools["solution_preview"].handler({"solution_id": sid, "version": 1}))
    assert old["verified"] and old["latest_run"]["id"] == run_id
    rec = runs.get(runner.run(model_id="builtin-anomaly-v1", images=["ok.png", "ng.png", "ng2.png"],
                               project_id=p.id, solution_id=sid))
    assert rec.solution_version == 2 and rec.params["score_threshold"] == 0.6
    assert json.loads(tools["solution_preview"].handler({"solution_id": sid}))["verified"]

    exported = json.loads(tools["solution_export"].handler({"solution_id": sid}))
    assert exported["ok"] is True
    pkg = Path(exported["package_dir"])
    assert (pkg / "run_inspect.py").is_file() and (pkg / "config.json").is_file() and (pkg / "report.md").is_file()
    report_text = (pkg / "report.md").read_text(encoding="utf-8")
    assert "逐图结果" in report_text and "真值评估" in report_text and "recall=1.0" in report_text
    assert solutions.get(sid).status == "exported"
    artifacts = solutions.list_artifacts(sid)
    assert {a.kind for a in artifacts} == {"script", "report"}
    assert all(len(a.sha256) == 64 for a in artifacts)

    # 导出脚本独立运行，结果与 RunRecord 一致
    output = pkg / "results_exported.json"
    proc = subprocess.run(
        [sys.executable, str(pkg / "run_inspect.py"), "--workspace", str(ws), "--output", str(output)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    exported_results = json.loads(output.read_text(encoding="utf-8"))["results"]
    by_file_src = {r["file"]: r for r in rec.results}
    by_file_out = {r["file"]: r for r in exported_results}
    assert set(by_file_out) == set(by_file_src)
    for name in by_file_src:
        for key in ("score", "verdict", "defects", "width", "height", "anomaly_ratio", "sha256"):
            assert by_file_out[name][key] == by_file_src[name][key]


def test_vision_run_uses_runrecord_not_model_claims(tmp_path):
    projects, solutions, runs, runner, tools, p = _ctx(tmp_path)
    ws = p.root
    _img(Path(ws), "ng.png", dark=True)
    out = json.loads(tools["vision_run"].handler({"model_id": "builtin-anomaly-v1", "images": ["ng.png"]}))
    rec = runs.get(out["run_id"])
    assert rec.results[0]["verdict"] == "NG"
    # 失败执行记 failed 且返回失败前缀
    bad = tools["vision_run"].handler({"model_id": "builtin-anomaly-v1", "images": ["missing.png"]})
    assert bad.startswith("参数错误: ") and is_failed_result(bad)
