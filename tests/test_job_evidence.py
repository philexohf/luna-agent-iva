"""Per-kind background job evidence verification tests."""

from __future__ import annotations

import pytest
from PIL import Image

from _fakes import FakeLLM
from luna_industrial.industrial import joint_review
from luna_industrial.industrial.experiments import Experiments
from luna_industrial.industrial.job_evidence import verify_job_evidence
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.training import TrainingService
from luna_industrial.industrial.vision import mobile


def _agent(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    agent = app.state.agent
    project = agent.projects.create("demo")
    return agent, project


def test_experiment_and_joint_review_evidence_verification(tmp_path):
    agent, project = _agent(tmp_path)
    ws = agent.projects.workspace(project.id)
    Image.new("RGB", (48, 48), (120, 120, 120)).save(ws / "ok.png")
    Image.new("RGB", (48, 48), (45, 45, 45)).save(ws / "ng.png")
    agent.feedback.add_regression(project.id, sample="ok.png", expected_verdict="OK")
    agent.feedback.add_regression(project.id, sample="ng.png", expected_verdict="NG")
    solution = agent.solutions.create(project.id, "trial", {"model": {"id": "builtin-anomaly-v1"}})
    agent.vision.run(project_id=project.id, solution_id=solution.id,
                     model_id="builtin-anomaly-v1", images=["ok.png", "ng.png"])
    service = Experiments(agent.solutions, agent.vision, "default")
    review = service.review(solution.id)
    job = service.submit(agent.jobs, solution.id, expected_context=review["context_id"])
    done = agent.jobs.wait(job.id, timeout=15)
    assert done.status == "succeeded", done.error
    summary = verify_job_evidence(agent, done, project_id=project.id, user_id="default")
    assert summary["verified"] is True and summary["kind"] == "experiment"
    assert summary["experiment_id"] == done.result["experiment_id"]

    original_decision = done.result["decision"]
    done.result["decision"] = {**original_decision, "fn": original_decision["fn"] + 1}
    with pytest.raises(ValueError, match="实验决策"):
        verify_job_evidence(agent, done, project_id=project.id, user_id="default")
    done.result["decision"] = original_decision
    report = service.get(solution.id, done.result["experiment_id"])
    row = report["rows"][0]
    snapshot = ws.parent / "evaluations" / row["run_id"] / (row["evaluation_id"] + ".json")
    saved = snapshot.read_bytes()
    snapshot.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_job_evidence(agent, done, project_id=project.id, user_id="default")
    snapshot.write_bytes(saved)
    report_path = service._root(solution.id) / (report["id"] + ".json")
    original = report_path.read_text(encoding="utf-8")
    report_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_job_evidence(agent, done, project_id=project.id, user_id="default")
    report_path.write_text(original, encoding="utf-8")
    assert verify_job_evidence(agent, done, project_id=project.id, user_id="default")["verified"]

    review = service.review(solution.id)
    review_job = joint_review.submit(service, agent.jobs, solution.id, review["evidence_id"])
    review_done = agent.jobs.wait(review_job.id, timeout=15)
    assert review_done.status == "succeeded", review_done.error
    summary = verify_job_evidence(agent, review_done, project_id=project.id, user_id="default")
    assert summary["verified"] is True and summary["kind"] == "joint_review"
    assert summary["evidence_id"] == review["evidence_id"]
    from copy import deepcopy
    from types import SimpleNamespace

    assert joint_review.latest(agent.jobs, "default", solution.id, review)["id"] == review_done.id
    for change in ("run", "roles", "decision", "time"):
        bad = deepcopy(review_done)
        if change == "run":
            bad.result["run_id"] = report["rows"][0]["run_id"] + "_other"
        elif change == "roles":
            bad.result["roles"][1] = bad.result["roles"][0]
        elif change == "time":
            bad.result.pop("finished_ns")
        else:
            bad.result["decision"] = "changed"
        jobs = SimpleNamespace(list=lambda **kwargs: [bad])
        assert joint_review.latest(jobs, "default", solution.id, review) is None
        with pytest.raises(ValueError):
            verify_job_evidence(agent, bad, project_id=project.id, user_id="default")
    agent.projects.update_spec(project.id, {"lighting": "changed"})
    with pytest.raises(ValueError):
        verify_job_evidence(agent, review_done, project_id=project.id, user_id="default")


def test_training_evidence_verification(tmp_path, monkeypatch):
    agent, project = _agent(tmp_path)
    ws = agent.projects.workspace(project.id)
    rows = []
    for i, split in enumerate(("train", "val", "test")):
        for j, label in enumerate(("OK", "NG")):
            name = f"{split}_{label}.png"
            Image.new("RGB", (48, 48), (i * 30, j * 90, 100)).save(ws / name)
            rows.append(dict(file=name, split=split, group=str(i), label=label))
    service = TrainingService(agent.projects, project.id, "default")
    dataset = service.create("trial", rows)
    monkeypatch.setattr(mobile, "fit", lambda *args: (b"checkpoint", {"selected": "full"}))
    job = service.submit(agent.jobs, dataset["id"], "default")
    done = agent.jobs.wait(job.id, timeout=10)
    assert done.status == "succeeded", done.error
    summary = verify_job_evidence(agent, done, project_id=project.id, user_id="default")
    assert summary["verified"] is True and summary["kind"] == "training"
    assert summary["training_id"] == done.result["id"]
    sample = service._get("dataset", dataset["id"])["samples"][0]
    (ws / sample["file"]).unlink()
    assert verify_job_evidence(agent, done, project_id=project.id, user_id="default")["verified"]
    archive = service.store.source(sample)
    original = archive.read_bytes()
    archive.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="归档样本"):
        verify_job_evidence(agent, done, project_id=project.id, user_id="default")
    with pytest.raises(ValueError, match="归档样本"):
        service.register(done.result["id"])
    archive.write_bytes(original)
    weights = service.root / "weights" / f"{done.result['checkpoint_sha256']}.pt"
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_job_evidence(agent, done, project_id=project.id, user_id="default")


def test_unknown_job_kind_is_status_only(tmp_path):
    from luna_industrial.engine.jobs import Job

    agent, project = _agent(tmp_path)
    job = Job(id="job_x", owner="default", kind="camera_capture", status="succeeded")
    summary = verify_job_evidence(agent, job, project_id=project.id, user_id="default")
    assert summary == {"verified": True, "kind": "camera_capture", "status_only": True}
