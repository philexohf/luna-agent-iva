import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.vision.batch import batch_report
from _fakes import FakeLLM


@pytest.fixture
def setup(tmp_path):
    app = build_app(data_dir=tmp_path, llm=FakeLLM([]))
    agent = app.state.agent
    project = agent.projects.create("line")
    ws = agent.projects.workspace(project.id)

    def run(levels, *, size=48, pid=project.id, params=None):
        files = []
        for i, level in enumerate(levels):
            name = f"private_{i}.png"
            Image.new("L", (size, size), level).save(agent.projects.workspace(pid) / name)
            files.append(name)
        return agent.vision.run(project_id=pid, model_id="builtin-anomaly-v1", images=files, params=params)

    with TestClient(app) as client:
        yield agent, client, project.id, ws, run
    agent.jobs.shutdown(wait=True)


def test_archived_evidence_and_label_coverage(setup):
    agent, client, pid, ws, run = setup
    base = run([120, 10])
    agent.feedback.add_regression(pid, sample="private_0.png", expected_verdict="OK")
    agent.feedback.add_regression(pid, sample="private_1.png", expected_verdict="NG")
    current = run([240, 10, 240])
    agent.feedback.add_regression(pid, sample="private_2.png", expected_verdict="OK")
    (ws / "private_0.png").unlink()
    r = client.get(f"/api/runs/{current}/batch-quality", params={"baseline_id": base})
    assert r.status_code == 200, r.text
    report = r.json()
    assert "private_" not in r.text
    assert report["current"]["duplicates"] == 1
    assert report["current"]["labeled_ok"] == report["current"]["labeled_ng"] == 1
    assert report["baseline"]["median_gray"] == 65
    assert report["current"]["median_gray"] == 125
    assert [s["code"] for s in report["strategy"]] == ["overlap", "bright", "drift", "review"]
    assert report["comparison"]["shared"] == 1
    assert report["comparison"]["gray_tv"] == .5
    assert report["comparison"]["delta"]["fpr"] == 1
    assert report["comparison"]["delta"]["fnr"] == 0
    tool = agent.tool_map["vision_batch_quality"]
    assert tool.readonly and json.loads(tool.handler({"run_id": current, "baseline_id": base})) == report
    with pytest.raises(KeyError):
        batch_report(agent.vision, current, user_id="other")


def test_unlabeled_and_incompatible_runs(setup):
    ag, client, pid, _, run = setup
    rid = run([240])
    report = batch_report(ag.vision, rid)
    assert report["comparison"] is None and report["current"]["fpr"] is None
    assert report["current"]["predicted_ng_rate"] == 1
    assert report["current"]["median_focus"] is None
    old = run([115], size=32, params={"dark_threshold": 30})
    report = batch_report(ag.vision, rid, old)
    assert [s["code"] for s in report["strategy"]] == ["align", "labels", "drift"]
    assert report["comparison"]["gray_tv"] == 1
    assert report["comparison"]["delta"]["median_focus"] is None
    assert not report["comparison"]["same_model_and_params"]
    other = run([120], pid=ag.projects.create("another").id)
    for invalid in (other, rid):
        assert client.get(f"/api/runs/{rid}/batch-quality", params={"baseline_id": invalid}).status_code == 400
    assert client.get(f"/api/runs/{rid}/batch-quality", params={"baseline_id": "missing"}).status_code == 404


def test_bounded_sampling_is_independent_of_filename_order(setup):
    ag, _, _, _, run = setup
    a, b = run(range(40)), run(reversed(range(40)))
    report = batch_report(ag.vision, a, b)
    assert report["current"]["unique"] == 40
    assert report["current"]["sampled"] == 32
    assert report["comparison"]["gray_tv"] == 0
    assert report["comparison"]["delta"]["median_gray"] == 0


def test_conflicting_regression_aliases(setup):
    ag, _, pid, _, run = setup
    rid = run([124, 124])
    for i, label in enumerate(("OK", "NG")):
        ag.feedback.add_regression(pid, sample=f"private_{i}.png", expected_verdict=label)
    with pytest.raises(ValueError, match="冲突"):
        batch_report(ag.vision, rid)
