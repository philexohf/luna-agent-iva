"""确定性视觉工具链：推理、复现性、叠加、指标、路径守卫。"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.runs import RunStore
from luna_industrial.industrial.vision.models import VisionModelRegistry
from luna_industrial.industrial.vision.runner import VisionRunner, VisionError, normalize_params


def _setup(tmp_path):
    projects = ProjectStore(tmp_path)
    p = projects.create("P")
    runs = RunStore(projects)
    registry = VisionModelRegistry(tmp_path)
    runner = VisionRunner(projects, runs, registry)
    ws = projects.workspace(p.id)
    ok = Image.new("RGB", (160, 160), (128, 128, 128))
    ok.save(ws / "ok.png")
    ng = ok.copy()
    ImageDraw.Draw(ng).rectangle([40, 40, 79, 79], fill=(5, 5, 5))
    ng.save(ws / "ng.png")
    return projects, p, runs, runner, ws


def test_builtin_ok_and_ng_detection(tmp_path):
    _, p, runs, runner, ws = _setup(tmp_path)
    rid = runner.run(model_id="builtin-anomaly-v1", images=["ok.png", "ng.png"], project_id=p.id)
    rec = runs.get(rid)
    assert rec.status == "succeeded"
    assert rec.model_hash
    assert rec.input_hash
    by_file = {item["file"]: item for item in rec.results}
    assert by_file["ok.png"]["verdict"] == "OK"
    assert by_file["ok.png"]["defects"] == []
    assert by_file["ng.png"]["verdict"] == "NG"
    assert len(by_file["ng.png"]["defects"]) == 1
    defect = by_file["ng.png"]["defects"][0]
    assert defect["type"] == "dark"
    assert defect["bbox"] == [40, 40, 40, 40]
    assert rec.metrics["total"] == 2 and rec.metrics["ng"] == 1


def test_deterministic_same_input_same_result(tmp_path):
    _, p, runs, runner, _ = _setup(tmp_path)
    r1 = runner.run(model_id="builtin-anomaly-v1", images=["ng.png", "ok.png"], project_id=p.id)
    r2 = runner.run(model_id="builtin-anomaly-v1", images=["ok.png", "ng.png"], project_id=p.id)
    a, b = runs.get(r1), runs.get(r2)
    assert a.id != b.id
    assert a.input_hash == b.input_hash
    assert a.results == b.results


def test_run_rejects_path_escape_and_bad_params(tmp_path):
    _, p, _, runner, _ = _setup(tmp_path)
    with pytest.raises(VisionError):
        runner.run(model_id="builtin-anomaly-v1", images=["../outside.png"], project_id=p.id)
    with pytest.raises(VisionError):
        runner.run(model_id="builtin-anomaly-v1", images=["ok.png"], params={"unknown": 1}, project_id=p.id)
    with pytest.raises(VisionError):
        runner.run(model_id="builtin-anomaly-v1", images=["ok.png"], params={"score_threshold": 1.5}, project_id=p.id)
    with pytest.raises(VisionError):
        runner.run(model_id="no-such-model", images=["ok.png"], project_id=p.id)


def test_overlay_and_metrics_with_truth(tmp_path):
    _, p, runs, runner, ws = _setup(tmp_path)
    (ws / "truth.json").write_text(json.dumps({"ok.png": "OK", "ng.png": "NG"}), encoding="utf-8")
    rid = runner.run(model_id="builtin-anomaly-v1", images=["ok.png", "ng.png"], project_id=p.id)
    overlays = runner.overlay(rid)
    assert len(overlays) == 2
    assert all(Path(path).is_file() for path in overlays)
    metrics = runner.metrics(rid, truth_path="truth.json")
    assert metrics["labeled"] is True
    assert metrics["tp"] == 1 and metrics["tn"] == 1 and metrics["fp"] == 0 and metrics["fn"] == 0
    assert metrics["recall"] == 1.0 and metrics["precision"] == 1.0
    unlabeled = runner.metrics(rid)
    assert unlabeled["labeled"] is False
    assert unlabeled["ng"] == 1


def test_cancel_marks_cancelled(tmp_path):
    _, p, runs, runner, _ = _setup(tmp_path)
    ev = threading.Event()
    ev.set()
    rid = runner.run(model_id="builtin-anomaly-v1", images=["ok.png"], project_id=p.id, cancel_event=ev)
    rec = runs.get(rid)
    assert rec.status == "cancelled"
    assert rec.results == []


def test_normalize_params_defaults():
    p = normalize_params({})
    assert p["score_threshold"] == 0.5
    assert normalize_params({"min_area": 5})["min_area"] == 5
    with pytest.raises(VisionError):
        normalize_params({"dark_threshold": 250, "bright_threshold": 200})


def test_feedback_filename_collision():
    from types import SimpleNamespace
    from luna_industrial.industrial.feedback import _sample_result
    from luna_industrial.industrial.evaluation import match_labels

    rows = [{"file": "a/1.jpg", "verdict": "OK"}, {"file": "b/1.jpg", "verdict": "NG"}]
    run = SimpleNamespace(results=rows, id="r", status="succeeded", solution_id=None,
                          solution_version=None, started_at="")
    assert _sample_result(run, "b/1.jpg")["verdict"] == "NG"
    assert _sample_result(run, "1.jpg") is None
    assert _sample_result(run, "c/1.jpg") is None
    assert match_labels(rows, {"1.jpg": "NG"}) == {}
    assert match_labels(rows, {"b/1.jpg": "NG"}) == {"b/1.jpg": "NG"}


def test_invalid_truth_is_not_ok(tmp_path):
    import pytest
    from luna_industrial.industrial.vision.runner import VisionError

    _, p, _, runner, ws = _setup(tmp_path)
    rid = runner.run(model_id="builtin-anomaly-v1", images=["ok.png"], project_id=p.id)
    for value in ("UNKNOWN", None, "", "typo"):
        (ws / "truth.json").write_text(json.dumps({"ok.png": value}), encoding="utf-8")
        with pytest.raises(VisionError):
            runner.metrics(rid, truth_path="truth.json")

def test_overlay_requires_original_bytes(tmp_path):
    projects, p, runs, runner, ws = _setup(tmp_path)
    rid = runner.run(model_id="builtin-anomaly-v1", images=["ok.png"], project_id=p.id)
    record = runner.get_run(rid)
    original = (ws / "ok.png").read_bytes()
    (ws / "ok.png").write_bytes((ws / "ng.png").read_bytes())
    assert runner.overlay(rid)
    (ws / "ok.png").unlink()
    assert runner.sample_bytes(record, 0, "default") == original
    from luna_industrial.industrial.samples import SampleStore
    SampleStore(projects, p.id, "default").source(record.input_manifest[0]).write_bytes(b"bad")
    with pytest.raises(VisionError, match="内容已变化"):
        runner.overlay(rid)


def test_legacy_overlay_requires_original_bytes(tmp_path):
    _, p, _, runner, ws = _setup(tmp_path)
    rid = runner.run(model_id="builtin-anomaly-v1", images=["ok.png"], project_id=p.id)
    record = runner.get_run(rid)
    from luna_industrial.industrial.util import stable_hash
    record.input_manifest[0].pop("sample_id")
    record.input_hash = stable_hash(record.input_manifest)
    record.results[0].pop("sample_id")
    runner.runs._save(record)
    (ws / "ok.png").write_bytes((ws / "ng.png").read_bytes())
    with pytest.raises(VisionError, match="内容已变化"):
        runner.overlay(rid)
    (ws / "ok.png").unlink()
    with pytest.raises(VisionError, match="不可用"):
        runner.overlay(rid)


def test_sample_dedup_and_corruption(tmp_path):
    from luna_industrial.industrial.samples import SampleStore

    projects, p, _, _, ws = _setup(tmp_path)
    store = SampleStore(projects, p.id, "default")
    data = (ws / "ng.png").read_bytes()
    first = store.archive("ng.png", data)
    assert store.archive("ng.png", data) == first
    copy = store.archive("copy.png", data)
    assert copy.id != first.id and store.path(copy) == store.path(first)
    store.path(first).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="校验失败"):
        store.archive("ng.png", data)
