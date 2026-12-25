"""YOLOv12/ultralytics 推理后端测试（缺少依赖或权重时跳过）。"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.runs import RunStore
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.vision.models import VisionModel, VisionModelRegistry
from luna_industrial.industrial.vision.runner import VisionError, VisionRunner, normalize_params

from _fakes import FakeLLM

MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "models" / "yolov12-steel-defect" / "best.pt"
MODEL_SHA = "179b78eca0c62a982959bb94785139d274b962e849e706d611e2740b92afd29d"


def _has_deps() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "torchvision", "ultralytics"))


def test_yolo_param_normalization():
    p = normalize_params({"conf": 0.4, "iou": 0.5, "imgsz": 640}, "ultralytics")
    assert p["conf"] == 0.4 and p["iou"] == 0.5 and p["max_det"] == 300
    with pytest.raises(VisionError):
        normalize_params({"conf": 1.5}, "ultralytics")
    with pytest.raises(VisionError):
        normalize_params({"score_threshold": 0.5}, "ultralytics")
    with pytest.raises(VisionError):
        normalize_params({"conf": 0.25}, "builtin")


def _setup(tmp_path):
    base = tmp_path / "data"
    projects = ProjectStore(base)
    p = projects.create("P")
    runs = RunStore(projects)
    registry = VisionModelRegistry(base)
    registry.register(VisionModel(
        id="yolo-test",
        name="YOLOv12 test",
        framework="ultralytics",
        path=str(MODEL_PATH),
        sha256=MODEL_SHA,
        labels=["crazing", "inclusion", "pitted_surface", "scratches", "patches", "rolled-in_scale"],
        input_spec={"imgsz": 640},
    ))
    runner = VisionRunner(projects, runs, registry)
    ws = projects.workspace(p.id)
    img = Image.new("RGB", (640, 640), (128, 128, 128))
    ImageDraw.Draw(img).line([(50, 50), (300, 300)], fill=(20, 20, 20), width=8)
    img.save(ws / "steel.jpg")
    return projects, p, runs, runner


@pytest.mark.skipif(not _has_deps(), reason="ultralytics/torchvision 未安装")
@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="YOLOv12 权重未下载")
def test_yolov12_inference_and_runrecord(tmp_path):
    projects, p, runs, runner = _setup(tmp_path)
    rid = runner.run(
        model_id="yolo-test",
        images=["steel.jpg"],
        params={"conf": 0.25, "iou": 0.45, "imgsz": 640},
        project_id=p.id,
        device="auto",
    )
    rec = runs.get(rid)
    assert rec.status == "succeeded"
    assert rec.model_id == "yolo-test"
    assert rec.device in ("cuda:0", "cpu")
    assert rec.params["conf"] == 0.25 and rec.params["imgsz"] == 640
    assert len(rec.results) == 1
    item = rec.results[0]
    assert item["width"] == 640 and item["height"] == 640
    assert item["verdict"] in ("OK", "NG")
    assert isinstance(item["defects"], list)
    for d in item["defects"]:
        assert {"type", "bbox", "score", "area_ratio"} <= set(d)
        assert len(d["bbox"]) == 4


@pytest.mark.skipif(not _has_deps(), reason="ultralytics/torchvision 未安装")
@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="YOLOv12 权重未下载")
def test_yolo_export_script_and_deployment_bundle(tmp_path):
    from luna_industrial.industrial.agent import IndustrialAgent

    agent = IndustrialAgent(
        llm=FakeLLM([]),
        data_dir=tmp_path / "agent_data",
        confirm=lambda *_: True,
        max_turns=4,
    )
    p = agent.projects.create("P", {"target_env": {"cuda": False}})
    agent.set_current_project(p.id)
    ws = agent.projects.workspace(p.id)
    img = Image.new("RGB", (640, 640), (128, 128, 128))
    ImageDraw.Draw(img).line([(60, 60), (320, 320)], fill=(20, 20, 20), width=8)
    img.save(ws / "steel.jpg")
    agent.vision_registry.register(VisionModel(
        id="yolo-test", name="YOLOv12", framework="ultralytics",
        path=str(MODEL_PATH), sha256=MODEL_SHA,
        labels=["crazing", "inclusion", "pitted_surface", "scratches", "patches", "rolled-in_scale"],
    ))
    sol = agent.solutions.create(p.id, "钢铁缺陷检测", {
        "model": {"id": "yolo-test"},
        "params": {"conf": 0.25, "iou": 0.45, "imgsz": 640},
    }, user_id="default")
    run_id = agent.vision.run(
        model_id="yolo-test", images=["steel.jpg"],
        params={"conf": 0.25, "iou": 0.45, "imgsz": 640},
        project_id=p.id, solution_id=sol.id, device="cpu",
    )
    rec = agent.runs.get(run_id)
    tools = {t.name: t for t in agent.tools}
    exported = json.loads(tools["solution_export"].handler({"solution_id": sol.id}))
    assert exported["ok"] is True
    pkg = Path(exported["package_dir"])
    assert (pkg / "model" / "best.pt").is_file()
    assert "ultralytics" in (pkg / "requirements.txt").read_text(encoding="utf-8")
    out = pkg / "script_results.json"
    proc = subprocess.run(
        [sys.executable, str(pkg / "run_inspect.py"), "--config", str(pkg / "config.json"),
         "--workspace", str(ws), "--output", str(out)],
        cwd=str(pkg), capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    exported_results = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert len(exported_results) == len(rec.results)
    for got, want in zip(exported_results, rec.results):
        assert got["verdict"] == want["verdict"]
        assert got["score"] == want["score"]
        assert got["defects"] == want["defects"]

    dep = agent.deployment.package(p.id, solution_id=sol.id, target_env={"cuda": False}, user_id="default")
    assert (Path(dep["package_dir"]) / "model" / "best.pt").is_file()
    checked = agent.deployment.verify(dep["deployment_id"], user_id="default")
    assert checked["verification"]["ok"] is True, checked["verification"]
    # cpu 验证：部署包在目标机使用 cpu（即使 cuda 不可用也能跑）
    accepted = agent.deployment.accept(dep["deployment_id"], expected_display="显示钢铁缺陷检测结果", user_id="default")
    assert accepted["acceptance"]["status"] == "passed"


@pytest.mark.skipif(not _has_deps(), reason="ultralytics/torchvision 未安装")
@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="YOLOv12 权重未下载")
def test_vision_run_api_endpoint(tmp_path):
    app = build_app(data_dir=tmp_path / "srv", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P"}).json()["project"]["id"]
    ws = Path(app.state.agent.projects.workspace(pid))
    Image.new("RGB", (640, 640), (128, 128, 128)).save(ws / "steel.jpg")
    app.state.agent.vision_registry.register(VisionModel(
        id="yolo-test", name="YOLOv12", framework="ultralytics",
        path=str(MODEL_PATH), sha256=MODEL_SHA,
    ))
    payload = {
        "model_id": "yolo-test",
        "images": ["steel.jpg"],
        "params": {"conf": 0.25, "iou": 0.45, "imgsz": 640},
        "device": "auto",
    }
    r = client.post(f"/api/projects/{pid}/vision/run", json=payload)
    assert r.status_code == 400 and "confirm" in r.json()["detail"]
    r = client.post(f"/api/projects/{pid}/vision/run", json={**payload, "confirm": True})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["ok"] is True and data["run_id"]
    assert data["run"]["status"] == "succeeded"
    assert data["run"]["results"][0]["width"] == 640
