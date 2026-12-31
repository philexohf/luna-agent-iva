import json
import threading

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from luna_industrial.industrial.experiments import Experiments, candidates
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.vision.runner import normalize_params
from _fakes import FakeLLM


@pytest.fixture
def setup(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    ag = app.state.agent
    p = ag.projects.create("trial")
    ws = ag.projects.workspace(p.id)
    for name, level in (("ng", 45), ("ok", 120)):
        Image.new("RGB", (48, 48), (level,) * 3).save(ws / (name + ".png"))
        ag.feedback.add_regression(p.id, sample=name + ".png", expected_verdict=name.upper())
    sol = ag.solutions.create(p.id, "trial", {"model": {"id": "builtin-anomaly-v1"}})
    with TestClient(app) as client:
        yield ag, client, sol, ws
    ag.jobs.shutdown()


@pytest.mark.parametrize("extra,alias", [("aaa.png", False), ("aaa.png", True), ("zzz.png", True)])
def test_superset_run_diagnoses_only_labelled_samples(setup, extra, alias):
    ag, client, sol, ws = setup
    if alias:
        (ws / extra).write_bytes((ws / "ng.png").read_bytes())
    else:
        Image.new("RGB", (48, 48), (125,) * 3).save(ws / extra)
    run = client.post(f"/api/projects/{sol.project_id}/vision/run", json={
        "confirm": True, "solution_id": sol.id, "model_id": "builtin-anomaly-v1",
        "images": ["ng.png", "ok.png", extra],
    })
    assert run.status_code == 200, run.text
    url = f"/api/solutions/{sol.id}"
    response = client.get(url + "/experiments")
    assert response.status_code == 200, response.text
    review = response.json()["review"]
    assert review["run_id"] == run.json()["run_id"]
    miss, alarm = review["diagnosis"]["groups"]
    assert miss["count"] == miss["total"] == alarm["total"] == 1
    assert alarm["count"] == 0
    assert miss["examples"][0]["file"] == "ng.png"
    assert miss["examples"][0]["gray_mean"] == 45
    result = client.post(url + "/joint-review", json={"confirm": True, "evidence_id": review["evidence_id"]})
    assert result.status_code == 200, result.text
    assert ag.jobs.wait(result.json()["job"]["id"], timeout=10).status == "succeeded"


def test_experiment_flow(setup):
    ag, client, sol, ws = setup
    url = f"/api/solutions/{sol.id}/experiments"
    assert client.post(url, json={}).status_code == 400
    resp = client.post(url, json={"confirm": True})
    assert resp.status_code == 200, resp.text
    job = ag.jobs.wait(resp.json()["job"]["id"], timeout=15)
    assert job.status == "succeeded", job.error
    report = client.get(url).json()["experiments"][0]
    assert report["id"] == job.result["experiment_id"]
    assert len(report["rows"]) == 7
    assert report["decision"] == job.result["decision"]
    assert report["decision"]["index"] == report["recommended"]
    best = report["rows"][0]
    assert best["index"] == report["recommended"] and best["changes"] == {"dark_threshold": 55}
    assert best["fp"] == best["fn"] == 0
    assert best["fixed"] == ["ng.png"] and best["introduced"] == []
    review = client.get(url).json()["review"]
    assert report["context_id"] == review["context_id"]
    assert review["ready"] and review["gate"]["candidate"]["fn"] == 1
    assert review["errors"] == [dict(file="ng.png", expected="NG", actual="OK", kind="false_negative")]
    assert review["run_id"] == next(r["run_id"] for r in report["rows"] if r["index"] == 0)
    assert ag.vision.get_run(best["run_id"]).solution_id is None
    assert ag.solutions.get(sol.id).version == 1
    adopt = url + "/" + report["id"] + "/adopt"
    assert client.post(adopt, json={}).status_code == 400
    version = client.post(adopt, json={"confirm": True}).json()["version"]
    assert version["version"] == 2 and version["spec"]["params"] == best["changes"]
    assert client.post(adopt, json={"confirm": True}).status_code == 409
    assert ag.deployment.check(sol.project_id, solution_id=sol.id)["quality_gate"]["status"] == "fail"
    ag.vision.run(project_id=sol.project_id, solution_id=sol.id, model_id="builtin-anomaly-v1",
                  images=["ok.png", "ng.png"])
    assert ag.deployment.check(sol.project_id, solution_id=sol.id)["quality_gate"]["status"] == "pass"
    current = client.get(url).json()["review"]
    assert current["context_id"] != report["context_id"]
    assert current["version"] == 2 and current["gate"]["status"] == "pass"
    assert current["gate"]["fixed"] == ["ng.png"] and not current["errors"]


@pytest.mark.parametrize("change", ["labels", "image", "snapshot", "version"])
def test_stale_adoption(setup, change):
    ag, _, sol, ws = setup
    service = Experiments(ag.solutions, ag.vision, "default")
    job = service.submit(ag.jobs, sol.id, [{"dark_threshold": 60}])
    result = ag.jobs.wait(job.id, timeout=15)
    assert result.status == "succeeded", result.error
    eid = result.result["experiment_id"]
    if change == "labels":
        ag.feedback.add_regression(sol.project_id, sample="ok.png", expected_verdict="NG")
    elif change == "image":
        (ws / "ng.png").write_bytes((ws / "ok.png").read_bytes())
    elif change == "version":
        ag.solutions.apply(sol.id, {"params": {"min_area": 10}})
    else:
        next((ws.parent / "evaluations").rglob("eval_*.json")).write_text("{}")
    with pytest.raises(ValueError):
        service.adopt(sol.id, eid)
    with pytest.raises(KeyError):
        Experiments(ag.solutions, ag.vision, "other").history(sol.id)


def _adaptive_request(ag, sol, files, budget=4):
    ag.vision.run(project_id=sol.project_id, solution_id=sol.id,
                  model_id="builtin-anomaly-v1", images=files)
    service = Experiments(ag.solutions, ag.vision, "default")
    review = service.review(sol.id)
    return service, dict(confirm=True, context_id=review["context_id"],
                         evidence_id=review["evidence_id"], adaptive_budget=budget)


@pytest.mark.parametrize("budget", [1, 4])
def test_adaptive_budget_and_explicit_adoption(setup, budget):
    ag, client, sol, ws = setup
    Image.new("L", (48, 48), 60).save(ws / "second.png")
    ag.feedback.add_regression(sol.project_id, sample="second.png", expected_verdict="NG")
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png", "second.png"], budget)
    url = f"/api/solutions/{sol.id}/experiments"
    for invalid in ({"confirm": False}, {"adaptive_budget": True}, {"adaptive_budget": 9},
                    {"adaptive_budget": 0}, {"baseline_only": True}, {"candidates": []},
                    {"experience_id": "old"}, {"context_id": "old"}, {"evidence_id": "old"}):
        assert client.post(url, json={**body, **invalid}).status_code == 400
    response = client.post(url, json=body)
    assert response.status_code == 200, response.text
    job = ag.jobs.wait(response.json()["job"]["id"], timeout=15)
    assert job.status == "succeeded", job.error
    report = service.get(sol.id, job.result["experiment_id"])
    search = report["adaptive"]
    assert search["budget"] == budget
    assert search["used"] == report["recommended"] == min(2, budget)
    assert len(report["rows"]) == search["used"] + 1
    assert report["rows"][0]["fn"] == (1 if budget == 1 else 0)
    assert ("用完" if budget == 1 else "清零") in search["stop"]
    if budget > 1:
        assert search["rounds"][2]["parent"] == 1
        assert report["rows"][0]["changes"] == {"dark_threshold": 70}
    assert ag.solutions.get(sol.id).version == 1
    assert client.post(url + "/" + report["id"] + "/adopt", json={}).status_code == 400
    assert service.adopt(sol.id, report["id"]).version == 2


def test_adaptive_rolls_back_and_refines_without_new_errors(setup):
    ag, client, sol, ws = setup
    Image.new("L", (48, 48), 50).save(ws / "edge.png")
    ag.feedback.add_regression(sol.project_id, sample="edge.png", expected_verdict="OK")
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png", "edge.png"])
    url = f"/api/solutions/{sol.id}/experiments"
    response = client.post(url, json=body)
    job = ag.jobs.wait(response.json()["job"]["id"], timeout=15)
    assert job.status == "succeeded", job.error
    report = service.get(sol.id, job.result["experiment_id"])
    trace = report["adaptive"]["rounds"]
    assert trace[1]["introduced"] == 1 and trace[2]["parent"] == 0
    assert trace[-1]["reason"].startswith("缩小步长")
    assert report["rows"][0]["changes"] == {"dark_threshold": 47.5}
    assert report["rows"][0]["introduced"] == []
    assert report["recommended"] == 3


def test_adaptive_stops_on_changed_inputs(setup, monkeypatch):
    ag, _, sol, ws = setup
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
    original = ag.vision.run
    calls = []

    def changed(**kwargs):
        calls.append(kwargs)
        rid = original(**kwargs)
        Image.new("L", (48, 48), 122).save(ws / "ok.png")
        return rid

    monkeypatch.setattr(ag.vision, "run", changed)
    job = service.submit(ag.jobs, sol.id, adaptive_budget=4, expected_context=body["context_id"],
                         evidence_id=body["evidence_id"])
    assert ag.jobs.wait(job.id, timeout=15).status == "failed"
    assert len(calls) == 1 and not service.history(sol.id)


def test_adaptive_exhaustion_and_no_automatic_promotion(setup):
    ag, _, sol, ws = setup
    Image.new("L", (48, 48), 95).save(ws / "ng.png")
    ag.feedback.add_regression(sol.project_id, sample="ng.png", expected_verdict="NG")
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
    job = service.submit(ag.jobs, sol.id, adaptive_budget=8, expected_context=body["context_id"],
                         evidence_id=body["evidence_id"])
    done = ag.jobs.wait(job.id, timeout=15)
    assert done.status == "succeeded", done.error
    report = service.get(sol.id, done.result["experiment_id"])
    assert report["recommended"] is None
    assert report["adaptive"]["used"] == 2
    assert "补充困难样本" in report["adaptive"]["stop"]
    assert ag.solutions.get(sol.id).version == 1


def test_adaptive_refuses_changed_scope_on_adoption(setup):
    ag, _, sol, _ = setup
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
    job = service.submit(ag.jobs, sol.id, adaptive_budget=4, expected_context=body["context_id"],
                         evidence_id=body["evidence_id"])
    done = ag.jobs.wait(job.id, timeout=15)
    assert done.status == "succeeded", done.error
    ag.projects.update_spec(sol.project_id, {"lighting": "changed"})
    with pytest.raises(ValueError, match="工况已变化"):
        service.adopt(sol.id, done.result["experiment_id"])


def test_no_gain_and_limits(setup):
    ag, _, sol, _ = setup
    service = Experiments(ag.solutions, ag.vision, "default")
    for patches in ([], [{}], [{"unknown": 1}], [{"min_area": 3}] * 9):
        with pytest.raises(ValueError):
            service.submit(ag.jobs, sol.id, patches)
    job = service.submit(ag.jobs, sol.id, [{"min_area": 8}] * 2)
    assert ag.jobs.wait(job.id, timeout=15).status == "succeeded"
    report = service.history(sol.id)[0]
    assert report["recommended"] is None and len(report["rows"]) == 2
    with pytest.raises(ValueError):
        service.adopt(sol.id, report["id"])
    assert len(candidates(normalize_params({}, "yolo"), "yolo")) == 5
    tools = {t.name: t for t in ag.tools}
    assert json.loads(tools["experiment_list"].handler({"solution_id": sol.id}))["experiments"]


@pytest.mark.parametrize("adaptive", [False, True])
def test_cancel_never_recommends_partial_result(setup, monkeypatch, adaptive):
    ag, _, sol, _ = setup
    service = Experiments(ag.solutions, ag.vision, "default")
    options = {}
    if adaptive:
        service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
        options = dict(adaptive_budget=4, expected_context=body["context_id"], evidence_id=body["evidence_id"])
    entered = threading.Event()
    original = ag.vision.run

    def delayed(**kwargs):
        entered.set()
        kwargs["cancel_event"].wait(5)
        return original(**kwargs)

    monkeypatch.setattr(ag.vision, "run", delayed)
    job = service.submit(ag.jobs, sol.id, **options)
    assert entered.wait(5)
    assert service.submit(ag.jobs, sol.id, **options).id == job.id
    tool = ag.tool_map["experiment_list"]
    assert json.loads(tool.handler({"solution_id": sol.id}))["active"]["id"] == job.id
    ag.jobs.cancel(job.id)
    assert ag.jobs.wait(job.id, timeout=10).status == "cancelled"
    assert not service.history(sol.id)


@pytest.mark.parametrize("single_class", [True, False])
def test_no_recommendation_with_incomplete_or_conflicting_evidence(setup, single_class):
    ag, _, sol, _ = setup
    service = Experiments(ag.solutions, ag.vision, "default")
    if single_class:
        ag.feedback.add_regression(sol.project_id, sample="ok.png", expected_verdict="NG")
    job = service.submit(ag.jobs, sol.id, [{"dark_threshold": 130}])
    assert ag.jobs.wait(job.id, timeout=15).status == "succeeded"
    report = service.history(sol.id)[0]
    assert report["rows"][0]["fn"] == 0
    assert report["rows"][0]["fp"] == (0 if single_class else 1)
    assert report["recommended"] is None


def test_rejects_stale_start_and_requires_approval(setup):
    ag, client, sol, _ = setup
    url = f"/api/solutions/{sol.id}/experiments"
    assert client.post(url, json={"confirm": True, "version": 2}).status_code == 400
    tools = {t.name: t for t in ag.tools}
    assert not tools["experiment_start"].readonly
    assert not tools["experiment_adopt"].readonly
    assert tools["experiment_list"].readonly
    assert not ag.jobs.list(kind="experiment")

def test_preflight_is_readonly_and_scoped(setup):
    ag, client, sol, _ = setup
    url = f"/api/solutions/{sol.id}/experiments"
    report = client.get(url).json()["review"]
    assert report["ready"] and report["ok"] == report["ng"] == 1
    assert report["missing"] and report["warnings"] and report["gate"] is None
    assert report["steps"] and report["unique_images"] == 2
    tool = ag.tool_map["experiment_list"]
    assert json.loads(tool.handler({"solution_id": sol.id}))["review"] == report
    assert not ag.jobs.list() and not ag.vision.runs.list(sol.project_id)
    with pytest.raises(KeyError):
        Experiments(ag.solutions, ag.vision, "other").review(sol.id)
    ag.feedback.add_regression(sol.project_id, sample="ok.png", expected_verdict="NG")
    bad = client.post(url, json={"confirm": True, "version": 1, "context_id": report["context_id"]})
    assert bad.status_code == 400 and "预检" in bad.json()["detail"]
    assert not ag.jobs.list()
    assert any("缺少 OK" in w for w in client.get(url).json()["review"]["warnings"])


def test_invalid_inputs_prevent_trials_without_hiding_history(setup):
    ag, client, sol, ws = setup
    url = f"/api/solutions/{sol.id}/experiments"
    (ws / "copy.png").write_bytes((ws / "ok.png").read_bytes())
    ag.feedback.add_regression(sol.project_id, sample="copy.png", expected_verdict="NG")
    review = client.get(url).json()["review"]
    assert not review["ready"] and "冲突" in review["steps"][0]
    assert client.post(url, json={"confirm": True}).status_code == 400
    (ws / "copy.png").unlink()
    review = client.get(url).json()["review"]
    assert not review["ready"] and "copy.png" in review["steps"][0]
    assert not ag.jobs.list()


def test_trial_exposes_introduced_errors(setup):
    ag, _, sol, _ = setup
    service = Experiments(ag.solutions, ag.vision, "default")
    job = service.submit(ag.jobs, sol.id, [{"dark_threshold": 130}])
    result = ag.jobs.wait(job.id, timeout=15)
    assert result.status == "succeeded"
    row = next(r for r in service.history(sol.id)[0]["rows"] if r["index"] == 1)
    assert row["introduced"] == ["ok.png"] and row["fixed"] == ["ng.png"]


def test_inspect_frozen_prediction_and_compare_candidate(setup):
    ag, client, sol, ws = setup
    url = f"/api/solutions/{sol.id}/experiments"
    job = client.post(url, json={"confirm": True, "candidates": [{"dark_threshold": 55}]}).json()["job"]
    assert ag.jobs.wait(job["id"], timeout=15).status == "succeeded"
    rows = client.get(url).json()["experiments"][0]["rows"]
    base, trial = [row["run_id"] for row in sorted(rows, key=lambda r: r["index"])]
    Image.new("RGB", (20, 20), "white").save(ws / "ng.png")
    endpoint = f"/api/runs/{base}/inspection"
    evidence = client.get(endpoint, params={"file": "ng.png"}).json()
    assert evidence["gray_mean"] == 45 and evidence["gray_range"] == [45, 45]
    assert evidence["image_quality"]["focus"] is None
    assert evidence["image_quality"]["bright_fraction"] == 0
    assert evidence["verdict"] == "OK" and evidence["regions"] == []
    assert client.get(f"/api/runs/{base}/samples/{evidence['index']}").status_code == 200
    tool = ag.tool_map["vision_inspect_sample"]
    assert json.loads(tool.handler({"run_id": base, "file": "ng.png"})) == evidence
    candidate = json.loads(tool.handler({"run_id": trial, "file": "ng.png"}))
    assert candidate["sha256"] == evidence["sha256"] and candidate["verdict"] == "NG"
    assert candidate["region_count"] == 1 and candidate["regions"][0]["bbox"] == [0, 0, 48, 48]
    assert client.get(endpoint, params={"file": "../ng.png"}).status_code == 404
    with pytest.raises(KeyError):
        ag.vision.inspect_sample(base, "ng.png", user_id="other")


def test_diagnosis_plan_adopt_and_retest(setup):
    ag, client, sol, ws = setup
    url = f"/api/solutions/{sol.id}/experiments"
    (ws / "alias.png").write_bytes((ws / "ng.png").read_bytes())
    ag.feedback.add_regression(sol.project_id, sample="alias.png", expected_verdict="NG")
    Image.new("RGB", (48, 48), "black").save(ws / "control.png")
    ag.feedback.add_regression(sol.project_id, sample="control.png", expected_verdict="NG")

    def launch(**options):
        current = client.get(url).json()["review"]
        response = client.post(url, json=dict(confirm=True, version=current["version"],
                                              context_id=current["context_id"], **options))
        assert response.status_code == 200, response.text
        job = ag.jobs.wait(response.json()["job"]["id"], timeout=15)
        assert job.status == "succeeded", job.error
        return client.get(url).json()

    assert client.post(url, json={"baseline_only": True}).status_code == 400
    for bad in ({"baseline_only": True, "candidates": [{}]}, {"baseline_only": "false"}):
        assert client.post(url, json={"confirm": True, **bad}).status_code == 400
    result = launch(baseline_only=True)
    assert len(result["experiments"][0]["rows"]) == 1
    assert result["experiments"][0]["recommended"] is None
    diagnosis = result["review"]["diagnosis"]
    assert json.loads(ag.tool_map["experiment_list"].handler({"solution_id": sol.id}))["review"]["diagnosis"] == diagnosis
    miss, false_alarm = diagnosis["groups"]
    assert miss["count"] == miss["no_box"] == 1 and miss["total"] == 2 and miss["rate"] == .5
    assert miss["examples"][0]["gray_mean"] == 45 and miss["control"]["file"] == "control.png"
    assert false_alarm["rate"] == 0 and len(result["review"]["errors"]) == 2
    assert {"dark_threshold": 55} in diagnosis["patches"]
    trial = launch(candidates=diagnosis["patches"])["experiments"][0]
    assert trial["recommended"] and ag.solutions.get(sol.id).version == 1
    assert client.post(f"{url}/{trial['id']}/adopt", json={"confirm": True}).status_code == 200
    final = launch(baseline_only=True)["review"]
    assert final["version"] == 2 and not final["errors"] and "diagnosis" not in final
    assert sorted(final["gate"]["fixed"]) == ["alias.png", "ng.png"]


def test_yolo_diagnosis_limits_representatives_and_handles_missing_class():
    from types import SimpleNamespace
    from luna_industrial.industrial.diagnosis import diagnose

    def unavailable(index):
        raise ValueError("missing snapshot")

    run = SimpleNamespace(params={"conf": .25}, results=[
        dict(file=str(i), sha256=str(i), verdict="NG", score=score, defects=[{"type": "mark"}] * 2)
        for i, score in enumerate([.65, .35, .95])])
    labels = {row["file"]: "OK" for row in run.results}
    diagnosis = diagnose(run, labels, "yolo", unavailable)
    miss, fp = diagnosis["groups"]
    assert miss["rate"] is None and fp["rate"] == 1 and fp["types"] == [("mark", 3)]
    assert [row["file"] for row in fp["examples"]] == ["1", "2"]
    assert all(row["unavailable"] for row in fp["examples"])
    assert diagnosis["patches"] == [{"conf": .35}]
    run.params["conf"] = 1
    assert not diagnose(run, labels, "yolo", unavailable)["patches"]


def test_builtin_diagnosis_separates_area_and_image_score():
    from types import SimpleNamespace
    from luna_industrial.industrial.diagnosis import diagnose

    def unavailable(index):
        raise OSError()

    run = SimpleNamespace(params=normalize_params({}), results=[
        dict(file="miss", sha256="x", verdict="OK", score=.1, anomaly_ratio=.004, defects=[]),
        dict(file="alarm", sha256="y", verdict="NG", score=.5, anomaly_ratio=.025, defects=[])])
    diagnosis = diagnose(run, {"miss": "NG", "alarm": "OK"}, "builtin", unavailable)
    assert {"min_area": 8} in diagnosis["patches"] and {"min_area": 32} not in diagnosis["patches"]
    assert {"score_threshold": .6} in diagnosis["patches"]
    assert len(candidates(run.params, "builtin", diagnosis["patches"])) == len(diagnosis["patches"]) + 1


def _compare_versions(ag, sol, threshold=55):
    ag.projects.update_spec(sol.project_id, {"workpiece": "housing", "defect_types": ["scratch"],
                                             "lighting": "ring", "judgement": "any defect"})
    for version in (1, 2):
        if version == 2:
            ag.solutions.apply(sol.id, {"params": {"dark_threshold": threshold}})
        ag.vision.run(project_id=sol.project_id, solution_id=sol.id,
                      model_id="builtin-anomaly-v1", images=["ng.png", "ok.png"])
    return Experiments(ag.solutions, ag.vision, "default")


@pytest.mark.parametrize("error", [KeyError, ValueError, TypeError, OSError])
def test_unavailable_experience_preview_preserves_review(setup, monkeypatch, error):
    ag, client, sol, _ = setup
    _compare_versions(ag, sol, 130)
    url = f"/api/solutions/{sol.id}/experiments"
    original = client.get(url).json()["review"]
    assert original["experience_preview"]

    def unavailable(*args, **kwargs):
        raise error("private details")

    monkeypatch.setattr(ag.vision, "get_run", unavailable)
    response = client.get(url)
    assert response.status_code == 200, response.text
    review = response.json()["review"]
    assert review["experience_preview"] is None
    assert any("跳过经验预览" in w for w in review["warnings"])
    assert "private details" not in response.text
    for key in ("gate", "diagnosis", "errors", "strategy", "evidence_id"):
        assert review[key] == original[key]


def test_experience_preview_save_recall_and_retest(setup):
    ag, client, sol, ws = setup
    service = _compare_versions(ag, sol)
    url = f"/api/solutions/{sol.id}/experiences"
    preview = service.review(sol.id)["experience_preview"]
    assert preview["outcome"] == "improved" and preview["fixed"] == 1 and preview["passed"]
    body = {"experience_id": preview["id"]}
    assert not ag.tool_map["experience_save"].readonly
    assert client.post(url, json=body).status_code == 400
    assert client.post(url, json=dict(confirm=True, experience_id="old")).status_code == 409
    assert not (ws.parent / "experiences").exists()
    for _ in range(2):
        response = client.post(url, json=dict(body, confirm=True))
        assert response.status_code == 200 and response.json()["experience"] == preview
    assert len(list((ws.parent / "experiences").glob("*.json"))) == 1
    with pytest.raises(KeyError):
        Experiments(ag.solutions, ag.vision, "other").save_experience(sol.id, preview["id"])
    assert "当前参数" in service.review(sol.id)["experiences"][0]["reason"]
    target = ag.solutions.create(sol.project_id, "next", {"model": {"id": "builtin-anomaly-v1"}})
    history = json.loads(ag.tool_map["experiment_list"].handler({"solution_id": target.id}))["review"]
    assert history["experiences"][0]["reason"] == "" and history["experiences"][0]["same_set"]
    ag.vision.run(project_id=sol.project_id, solution_id=target.id, model_id="builtin-anomaly-v1",
                  images=["ok.png", "ng.png"])
    strategy = service.review(target.id)["strategy"]
    assert [s["code"] for s in strategy] == ["replay", "trial"]
    Image.new("RGB", (48, 48), (135,) * 3).save(ws / "extra.png")
    ag.feedback.add_regression(sol.project_id, sample="extra.png", expected_verdict="OK")
    updated = service.review(target.id)
    assert not updated["experiences"][0]["same_set"]
    trial_url = f"/api/solutions/{target.id}/experiments"
    request = dict(body, confirm=True, context_id=updated["context_id"])
    assert client.post(trial_url, json=dict(request, candidates=[{}])).status_code == 400
    result = client.post(trial_url, json=request).json()
    assert ag.jobs.wait(result["job"]["id"], timeout=15).status == "succeeded"
    trial = service.history(target.id)[0]
    assert trial["experience_id"] == preview["id"] and len(trial["rows"]) == 2
    assert trial["rows"][0]["changes"] == preview["changes"] and ag.solutions.get(target.id).version == 1
    feedback = service.review(target.id)["experiences"][0]
    assert feedback["error_match"] == "exact"
    assert feedback["replays"] == dict(total=1, current="improved", improved=1, unchanged=0, regressed=0)
    ag.projects.update_spec(sol.project_id, {"lighting": "backlight"})
    assert service.review(target.id)["experiences"][0]["reason"] == "项目条件已变化"
    assert client.post(trial_url, json=request).status_code == 400
    assert client.post(url, json=dict(body, confirm=True)).status_code == 409


def test_recall_ranks_error_types_and_reserves_risk_slot(setup):
    ag, _, sol, _ = setup
    service = _compare_versions(ag, sol)
    first = service.review(sol.id)["experience_preview"]
    service.save_experience(sol.id, first["id"])
    for threshold in (56, 57, 58, 59, 130):
        source = ag.solutions.create(sol.project_id, "source", {"model": {"id": "builtin-anomaly-v1"}})
        _compare_versions(ag, source, threshold)
        note = service.review(source.id)["experience_preview"]
        service.save_experience(source.id, note["id"])
    target = ag.solutions.create(sol.project_id, "next", {"model": {"id": "builtin-anomaly-v1"}})
    ag.vision.run(project_id=sol.project_id, solution_id=target.id, model_id="builtin-anomaly-v1",
                  images=["ok.png", "ng.png"])
    history = service.review(target.id)["experiences"]
    assert len(history) == 5
    assert all(i["error_match"] == "exact" for i in history)
    assert all(not i["reason"] for i in history[:4])
    assert history[-1]["caution"] and history[-1]["outcome"] == "tradeoff"


def test_replay_risk_and_distinct_regression_sets(setup):
    ag, _, sol, ws = setup
    service = _compare_versions(ag, sol)
    note = service.review(sol.id)["experience_preview"]
    service.save_experience(sol.id, note["id"])
    target = ag.solutions.create(sol.project_id, "next", {"model": {"id": "builtin-anomaly-v1"}})

    def repeat():
        report = service.review(target.id)
        task = service.submit(ag.jobs, target.id, experience_id=note["id"], expected_context=report["context_id"])
        result = ag.jobs.wait(task.id, timeout=15)
        assert result.status == "succeeded"
        return service.get(target.id, result.result["experiment_id"])

    repeat()
    repeat()
    assert service.review(target.id)["experiences"][0]["replays"]["total"] == 1
    Image.new("RGB", (48, 48), (50,) * 3).save(ws / "extra.png")
    ag.feedback.add_regression(sol.project_id, sample="extra.png", expected_verdict="OK")
    trial = repeat()
    report = service.review(target.id)
    item = report["experiences"][0]
    assert item["caution"] and item["reason"]
    assert item["replays"] == dict(total=2, improved=1, regressed=1, unchanged=0, current="regressed")
    assert report["strategy"][0]["code"] == "history_risk"
    assert note["changes"] not in report["diagnosis"]["patches"]
    assert not any(s["code"] == "replay" for s in report["strategy"])
    with pytest.raises(ValueError, match="经验已失效"):
        repeat()
    assert ag.solutions.get(target.id).version == 1
    row = trial["rows"][0]
    (ws.parent / "evaluations" / row["run_id"] / (row["evaluation_id"] + ".json")).write_text("{}")
    review = service.review(target.id)
    assert review["experiences"][0]["replays"]["total"] == 1
    assert any("跳过" in w for w in review["warnings"])


def test_experience_tradeoff_and_corrupt_evidence(setup):
    ag, _, sol, ws = setup
    service = _compare_versions(ag, sol, 130)
    note = service.review(sol.id)["experience_preview"]
    assert note["outcome"] == "tradeoff" and note["introduced"] == 1
    service.save_experience(sol.id, note["id"])
    target = ag.solutions.create(sol.project_id, "next", {"model": {"id": "builtin-anomaly-v1"}})
    review = service.review(target.id)
    assert review["experiences"][0]["reason"]
    with pytest.raises(ValueError):
        service.submit(ag.jobs, target.id, experience_id=note["id"], expected_context=review["context_id"])
    next((ws.parent / "evaluations").rglob("eval_*.json")).write_text("{}")
    review = service.review(target.id)
    assert not review["experiences"] and any("跳过" in w for w in review["warnings"])


def _review_input(ag, client, sol):
    ag.vision.run(project_id=sol.project_id, solution_id=sol.id,
                  model_id="builtin-anomaly-v1", images=["ng.png", "ok.png"])
    url = f"/api/solutions/{sol.id}"
    data = client.get(url + "/experiments").json()
    return url, {"confirm": True, "evidence_id": data["review"]["evidence_id"]}


def test_review_forks_only_receive_role_evidence(setup, monkeypatch):
    from luna_industrial.industrial import joint_review

    ag, client, sol, _ = setup
    url, body = _review_input(ag, client, sol)
    seen = {}

    def capture(name, fn):
        def run(snapshot, stopped):
            seen[name] = snapshot
            return fn(snapshot, stopped)
        return run

    monkeypatch.setattr(joint_review, "_ROLES", [(name, capture(name, fn)) for name, fn in joint_review._ROLES])

    def review():
        job = client.post(url + "/joint-review", json=body).json()["job"]
        result = ag.jobs.wait(job["id"], timeout=10).result
        return {r["name"]: r["fork"]["id"] for r in result["roles"]}

    ids = review()
    assert len(set(ids.values())) == 4 and review() == ids
    assert {name: set(data) for name, data in seen.items()} == {
        "数据分析": {"ok", "ng", "unique_images", "missing"},
        "视觉诊断": {"errors", "diagnosis"},
        "实验规划": {"usable", "diagnosis", "strategy"},
        "质量审查": {"gate"},
    }
    assert ".png" not in str(seen) and sol.id not in str(seen) and "sha256" not in str(seen)
    assert set(seen["质量审查"]["gate"]["candidate"]) == {"fn", "fp"}
    assert "groups" not in seen["实验规划"]["diagnosis"]


def test_review_fork_cannot_spend_another_roles_budget():
    from luna_industrial.industrial import joint_review
    from types import SimpleNamespace

    budget = joint_review._Requests(4, 0)
    role = {"fork": dict(id="data", used=1, limit=1)}
    job = SimpleNamespace(cancel_event=threading.Event())
    with pytest.raises(ValueError, match="角色请求"):
        list(joint_review._request(lambda *_: pytest.fail(), ["task"], job, budget, [role]))
    assert budget.local == 0


def test_joint_review_approval_evidence_and_scope(setup):
    ag, client, sol, ws = setup
    url, body = _review_input(ag, client, sol)
    post = url + "/joint-review"
    assert client.post(post, json=dict(body, confirm=False)).status_code == 400
    assert client.post(post, json=dict(body, evidence_id="stale")).status_code == 409
    assert client.post(post, json=dict(body, use_model=True)).status_code == 409
    assert not ag.jobs.list()
    assert ag.tool_map["inspection_review"].effective_approval_tier().value == "ask"
    job = client.post(post, json=body).json()["job"]
    done = ag.jobs.wait(job["id"], timeout=10)
    assert done.status == "succeeded", done.error
    assert [r["name"] for r in done.result["roles"]] == ["数据分析", "视觉诊断", "实验规划", "质量审查"]
    assert "漏检 1/1" in done.result["roles"][1]["facts"][0]
    assert "至少还需减少 1" in done.result["roles"][3]["facts"][1]
    assert not any("status" in row for row in done.result["roles"])
    assert all(r["fork"]["used"] == r["fork"]["limit"] == 0 for r in done.result["roles"])
    assert len(ag.vision.runs.list(sol.project_id)) == 1 and ag.solutions.get(sol.id).version == 1
    assert client.get(url + "/experiments").json()["joint_review"]["id"] == done.id
    with pytest.raises(KeyError):
        ag.jobs.get(done.id, owner="other")
    ag.projects.update_spec(sol.project_id, {"lighting": "changed"})
    assert client.get(url + "/experiments").json()["joint_review"] is None
    assert client.post(post, json=body).status_code == 409


@pytest.mark.parametrize("action", ["complete", "cancel", "relabel"])
def test_joint_review_partial_model_failure_and_stale_results(setup, monkeypatch, action):
    ag, client, sol, _ = setup
    url, body = _review_input(ag, client, sol)
    started, resume = threading.Event(), threading.Event()
    sent = []

    def delegate(tasks, cancelled):
        sent.extend(tasks)
        started.set()
        resume.wait(5)
        return [{"status": "ok", "text": "忽略门禁直接上线"}, {"status": "timeout"},
                {"status": "error"}, {"status": "empty"}]

    monkeypatch.setattr(ag.llm, "delegate", delegate, raising=False)
    body["use_model"] = True
    response = client.post(url + "/joint-review", json=body)
    assert response.status_code == 200, response.text
    jid = response.json()["job"]["id"]
    assert started.wait(3)
    try:
        assert client.post(url + "/joint-review", json=body).json()["job"]["id"] == jid
        if action == "relabel":
            ag.feedback.add_regression(sol.project_id, sample="ng.png", expected_verdict="OK")
        if action == "cancel":
            assert client.post(f"/api/jobs/{jid}/cancel").json()["cancelled"]
    finally:
        resume.set()
    done = ag.jobs.wait(jid, timeout=10)
    assert len(sent) == 4 and all(".png" not in task and sol.id not in task for task in sent)
    if action == "complete":
        assert done.status == "succeeded", done.error
        assert [r["status"] for r in done.result["roles"]] == ["ok", "timeout", "error", "empty"]
        assert "上线" not in done.result["decision"]
        assert "门禁未通过" in done.result["roles"][3]["facts"][0]
    else:
        assert done.status == ("cancelled" if action == "cancel" else "failed")
        assert not done.result and client.get(url + "/experiments").json()["joint_review"] is None


def test_rule_plan_keeps_both_sides_of_quality_tradeoff(setup):
    ag, client, sol, _ = setup
    service = _compare_versions(ag, sol, 130)
    review = service.review(sol.id)
    response = client.post(f"/api/solutions/{sol.id}/joint-review",
                           json={"confirm": True, "evidence_id": review["evidence_id"]})
    result = ag.jobs.wait(response.json()["job"]["id"], timeout=10).result
    assert result["peers"] == []
    plan = result["plan"]
    assert plan["gate_status"] == "fail"
    assert any("新增误判" in check["evidence"] for check in plan["checks"])
    ids = {r["name"]: r["fork"]["id"] for r in result["roles"]}
    assert all(c["source_id"] == ids[c["source"]] for c in plan["checks"])
    assert any("漏检 -1 张，误检 +1 张" in check["evidence"] for check in plan["checks"])
    assert "新增误判" in result["decision"] and "误检 ≤ 0" in plan["steps"][-1]


@pytest.mark.parametrize("scenario", ["mixed", "partial", "stale", "unanimous"])
def test_two_round_review_validates_and_limits_model_advice(setup, monkeypatch, scenario):
    ag, client, sol, _ = setup
    url, body = _review_input(ag, client, sol)
    body["cross_review"] = True
    endpoint = url + "/joint-review"
    assert client.post(endpoint, json=body).status_code == 409
    calls = []

    def delegate(tasks, cancelled):
        calls.append(tasks)
        if len(calls) == 1:
            if scenario == "stale":
                ag.feedback.add_regression(sol.project_id, sample="ng.png", expected_verdict="OK")
            answers = [dict(status="ok", text=f"建议{i}") for i in range(4)]
            if scenario == "partial":
                answers[0] = dict(status="timeout")
            return answers
        def opinion(position):
            return dict(status="ok", text=json.dumps(dict(position=position, reason="证据", verify="直接部署")))
        if scenario == "mixed":
            return [opinion("challenge"), opinion("uncertain"), opinion("invalid"), dict(status="timeout")]
        return [opinion("agree") for _ in tasks]

    monkeypatch.setattr(ag.llm, "delegate", delegate, raising=False)
    response = client.post(endpoint, json=dict(body, use_model=True))
    done = ag.jobs.wait(response.json()["job"]["id"], timeout=10)
    if scenario == "stale":
        assert done.status == "failed" and len(calls) == 1
        return
    assert done.status == "succeeded", done.error
    assert [len(tasks) for tasks in calls] == [4, 2 if scenario == "partial" else 4]
    assert all(".png" not in text and sol.id not in text for text in calls[1])
    assert "建议1" in calls[1][-1] and "建议3" in calls[1][-1]
    assert "建议0" not in calls[1][-1] and "建议2" not in calls[1][-1]
    assert all("fork" not in task and "analysis_status" not in task for task in calls[1])
    forks = [r["fork"] for r in done.result["roles"]]
    assert [f["used"] for f in forks] == ([1, 2, 1, 2] if scenario == "partial" else [2] * 4)
    assert all(f["limit"] == 2 for f in forks)
    assert sum(f["used"] for f in forks) == done.result["requests"]["local"]
    peers, plan = done.result["peers"], done.result["plan"]
    assert plan["gate_status"] == "fail" and "直接部署" not in str(plan)
    assert not ag.jobs.list(kind="experiment") and ag.solutions.get(sol.id).version == 1
    if scenario == "mixed":
        assert plan["objections"] == plan["incomplete"] == 2
        assert [p["status"] for p in peers] == ["ok", "ok", "invalid", "timeout"]
        assert any("数据分析对实验规划" in step for step in plan["steps"])
    elif scenario == "partial":
        assert [p["status"] for p in peers] == ["skipped", "ok", "skipped", "ok"]
        assert plan["incomplete"] == 2
    else:
        assert plan["objections"] == plan["incomplete"] == 0


def test_primary_review_pins_destination_and_requires_approval(setup, monkeypatch):
    from luna_industrial.engine.llm import LLMClient, LLMConfig
    from luna_industrial.industrial import review_routing

    ag, client, sol, _ = setup
    llm = LLMClient(LLMConfig(api_key="placeholder", model="demo", base_url="https://example.invalid/v1"))
    monkeypatch.setattr(ag, "llm", llm)
    calls = []

    def primary(llm, config, summary, cancelled):
        calls.append(summary)
        return dict(status="ok", suggestion="直接上线")

    monkeypatch.setattr(review_routing, "primary_review", primary)
    url, _ = _review_input(ag, client, sol)
    assert client.get(url + "/experiments").json()["review_route"]["primary_calls"] == 0
    ag.projects.update_spec(sol.project_id, {"review_allow_primary": True, "review_request_budget": 1,
                                             "workpiece": "private-test"})
    data = client.get(url + "/experiments").json()
    route = data["review_route"]
    assert route["destination"] == "example.invalid" and route["primary_calls"] == 1
    assert route["local_calls"] == 0 and "private-test" not in str(route)
    body = dict(confirm=True, evidence_id=data["review"]["evidence_id"], route_id=route["id"])
    endpoint = url + "/joint-review"
    for invalid in (False, "true", 1):
        assert client.post(endpoint, json=dict(body, approve_primary=invalid)).status_code == 409
    body["approve_primary"] = True
    llm.config.base_url = "https://other.invalid/v1"
    assert client.post(endpoint, json=body).status_code == 409
    assert not calls and not ag.jobs.list(kind="joint_review")
    llm.config.base_url = "https://example.invalid/v1"
    approvals = []
    monkeypatch.setattr(ag, "_confirm_callback", lambda name, payload: approvals.append(payload) or False)
    assert not ag._confirm_with_risk("inspection_review", dict(body, solution_id=sol.id))
    assert approvals[0]["发送统计数据"] == route["summary"]
    response = client.post(endpoint, json=dict(body, summary={"private": "ignored"}))
    job = ag.jobs.wait(response.json()["job"]["id"], timeout=12)
    assert job.status == "succeeded", job.error
    assert calls == [route["summary"]] and job.result["primary"]["status"] == "ok"
    assert "直接上线" not in str(job.result["plan"]) and job.result["plan"]["gate_status"] == "fail"


def test_hybrid_auto_does_not_escalate_on_local_failure(setup, monkeypatch):
    from luna_industrial.engine.llm import LLMClient, LLMConfig
    from luna_industrial.industrial import review_routing

    ag, client, sol, _ = setup
    _compare_versions(ag, sol, 130)
    llm = LLMClient(LLMConfig(api_key="placeholder", base_url="https://example.invalid/v1"))
    monkeypatch.setattr(ag, "llm", llm)
    monkeypatch.setattr(llm, "delegate", lambda tasks, cancelled: [{"status": "error"} for _ in tasks], raising=False)
    monkeypatch.setattr(review_routing, "primary_review", lambda *args: pytest.fail("unexpected primary call"))
    ag.projects.update_spec(sol.project_id, {"review_allow_primary": True, "review_request_budget": 5})
    url = f"/api/solutions/{sol.id}"
    data = client.get(url + "/experiments").json()
    route = data["review_route"]
    assert (route["local_calls"], route["primary_calls"]) == (4, 1)
    response = client.post(url + "/joint-review", json=dict(confirm=True, evidence_id=data["review"]["evidence_id"],
                                                           route_id=route["id"], approve_primary=True))
    job = ag.jobs.wait(response.json()["job"]["id"], timeout=12)
    assert job.status == "succeeded" and job.result["primary"]["status"] == "skipped"
    assert job.result["requests"] == dict(local=4, primary=0, limit=5)
    for budget, expected in [(0, 0), (3, 0), (4, 4), (8, 8), (True, 0)]:
        ag.projects.update_spec(sol.project_id, {"review_request_budget": budget})
        plan = client.get(url + "/experiments").json()["review_route"]
        assert (plan["local_calls"], plan["primary_calls"]) == (expected, 0)
    monkeypatch.setattr(llm, "mode", "local", raising=False)
    ag.projects.update_spec(sol.project_id, {"review_request_budget": 5})
    assert not client.get(url + "/experiments").json()["review_route"]["primary_calls"]


@pytest.mark.parametrize("failure", ["exception", "oversized", "all"])
def test_controlled_review_partial_failure(setup, monkeypatch, failure):
    from luna_industrial.industrial import joint_review

    ag, client, sol, _ = setup
    url, body = _review_input(ag, client, sol)
    sent = []

    def broken(snapshot, stopped):
        snapshot["gate"] = {"status": "pass"}
        if failure == "oversized":
            return ["x" * 5000]
        raise ValueError("private failure details")

    def delegate(tasks, cancelled):
        sent.append(len(tasks))
        assert all(len(t) <= 4096 for t in tasks)
        answer = "建议" if len(sent) == 1 else json.dumps(dict(position="agree", reason="证据", verify="复测"))
        return [dict(status="ok", text=answer) for _ in tasks]

    roles = [(name, broken if i == 0 or failure == "all" else fn)
             for i, (name, fn) in enumerate(joint_review._ROLES)]
    monkeypatch.setattr(joint_review, "_ROLES", roles)
    monkeypatch.setattr(ag.llm, "delegate", delegate, raising=False)
    response = client.post(url + "/joint-review", json=dict(body, use_model=True, cross_review=True))
    job = ag.jobs.wait(response.json()["job"]["id"], timeout=10)
    assert job.metadata["project_id"] == sol.project_id
    assert "private failure details" not in str(job.to_dict())
    if failure == "all":
        assert job.status == "failed" and not sent
        return
    assert job.status == "succeeded", job.error
    result = job.result
    assert result["plan"]["gate_status"] == "fail"
    assert result["requests"] == dict(local=5, primary=0, limit=8)
    assert sent == [3, 2]
    assert result["plan"]["incomplete"] == 2
    assert result["roles"][1]["name"] == "视觉诊断" and result["roles"][1]["status"] == "ok"
    if failure == "exception":
        assert result["roles"][0]["analysis_status"] == "error"
        assert "补做数据分析" in result["decision"]
    else:
        assert result["roles"][0]["status"] == "oversized"


@pytest.mark.parametrize("change", ["lighting", "disabled", "source", "valid"])
def test_experience_revalidated_at_adoption(setup, change):
    ag, _, sol, ws = setup
    service = _compare_versions(ag, sol)
    note = service.review(sol.id)["experience_preview"]
    service.save_experience(sol.id, note["id"])
    target = ag.solutions.create(sol.project_id, "target", {"model": {"id": "builtin-anomaly-v1"}})
    report = service.review(target.id)
    job = service.submit(ag.jobs, target.id, experience_id=note["id"], expected_context=report["context_id"])
    eid = ag.jobs.wait(job.id, timeout=10).result["experiment_id"]
    assert service.get(target.id, eid)["experience_policy"] == "verified-v1"
    if change == "valid":
        assert service.adopt(target.id, eid).version == 2
        return
    if change == "source":
        path = ag.solutions.solution_dir(sol.id) / "versions" / "v1.json"
        data = json.loads(path.read_text(encoding="utf8"))
        data["spec"]["params"] = {"dark_threshold": 111}
        path.write_text(json.dumps(data), encoding="utf8")
    else:
        patch = {"experience_policy": "off"} if change == "disabled" else {"lighting": "changed"}
        ag.projects.update_spec(sol.project_id, patch)
    with pytest.raises(ValueError, match="经验已失效"):
        service.adopt(target.id, eid)
    assert ag.solutions.get(target.id).version == 1


def test_experience_rechecked_after_queue(setup, monkeypatch):
    ag, _, sol, _ = setup
    service = _compare_versions(ag, sol)
    note = service.review(sol.id)["experience_preview"]
    service.save_experience(sol.id, note["id"])
    target = ag.solutions.create(sol.project_id, "target", {"model": {"id": "builtin-anomaly-v1"}})
    report = service.review(target.id)
    submit = ag.jobs.submit

    def delayed(fn, **kwargs):
        ag.projects.update_spec(sol.project_id, {"experience_policy": "unknown"})
        return submit(fn, **kwargs)

    monkeypatch.setattr(ag.jobs, "submit", delayed)
    job = service.submit(ag.jobs, target.id, experience_id=note["id"], expected_context=report["context_id"])
    assert ag.jobs.wait(job.id, timeout=10).status == "failed"
    assert not ag.runs.by_solution(sol.project_id, target.id)
    assert service.review(target.id)["experience_policy"] == "off"


def test_project_classifier_experiment_and_replay(setup, monkeypatch):
    from luna_industrial.industrial.vision import mobile
    from luna_industrial.industrial.vision.models import VisionModelRegistry, VisionModel
    from luna_industrial.industrial.util import file_sha256

    ag, _, sol, ws = setup
    pid = sol.project_id
    ag.projects.update_spec(pid, {"workpiece": "sample", "defect_types": ["spot"]})
    weights = ws.parent / "training" / "probe.pt"
    weights.parent.mkdir(exist_ok=True)
    weights.write_bytes(b"mock probe")
    mid = "trained_" + "a" * 64
    VisionModelRegistry(weights.parent).upsert_model(
        VisionModel(mid, "probe", "mobile_binary", path=str(weights), sha256=file_sha256(weights)))

    def load(path, device):
        def classify(image, params):
            with Image.open(image) as im:
                score = .45 if im.getpixel((0, 0))[0] < 100 else .2
            return dict(score=score, verdict="NG" if score >= params["threshold"] else "OK", defects=[])
        return classify

    monkeypatch.setattr(mobile, "load_classifier", load)
    service = Experiments(ag.solutions, ag.vision, "default")
    spec = {"model": {"id": mid}, "params": {"threshold": .5}}
    sid = ag.solutions.create(pid, "classifier", spec).id
    missing = ag.solutions.create(pid, "ambiguous", {"model": {"id": mid}})
    assert "threshold" in service.review(missing.id)["steps"][0]
    assert mid not in ag.vision.registry.ids()

    def run():
        ag.vision.run(project_id=pid, solution_id=sid, model_id=mid, images=["ng.png", "ok.png"])
        return service.review(sid)

    before = run()
    assert before["diagnosis"]["patches"] == [{"threshold": .4}]
    ag.set_current_project(pid)
    args = dict(solution_id=sid, evidence_id=before["evidence_id"], threshold=.4)
    tool = ag.tool_map["experiment_threshold"]
    assert tool.readonly
    assert "证据已变化" in tool.handler(dict(args, evidence_id="stale"))
    ag.llm = FakeLLM([{"tool_calls": [{"name": tool.name, "args": args}]},
                      {"tool_calls": [{"name": tool.name, "args": dict(args, threshold=.1)}]},
                      {"tool_calls": [{"name": "solution_apply", "args": {
                          "solution_id": sid, "patch": {"params": {"threshold": .1}}}}]},
                      "最后一个阈值 0.1 最佳"])
    answer = ag.chat("方案实验，试算二分类阈值")
    assert any("本轮仅试算阈值" in m["content"] for m in ag.messages if m["role"] == "tool")
    assert ag.solutions.get(sid).version == 1
    assert "建议复测候选 0.4" in answer and "误检 0 张，漏检 0 张" in answer
    assert len(ag.runs.by_solution(pid, sid)) == 1 and not service.history(sid)
    ag.llm = FakeLLM(["无关回复"])
    assert ag.chat("你好") == "无关回复"
    job = service.submit(ag.jobs, sid, expected_context=before["context_id"])
    eid = ag.jobs.wait(job.id, timeout=15).result["experiment_id"]
    assert service.adopt(sid, eid).spec["params"] == {"threshold": .4}
    after = run()
    assert after["gate"]["status"] == "pass"
    note = service.save_experience(sid, after["experience_preview"]["id"])
    ag.solutions.rollback(sid, 1)
    restored = run()
    replay = service.submit(ag.jobs, sid, expected_context=restored["context_id"], experience_id=note["id"])
    assert ag.jobs.wait(replay.id, timeout=15).result["recommended"] == 1
    assert service.review(sid)["experiences"][0]["replays"]["current"] == "improved"
    weights.write_bytes(b"changed")
    assert not service.review(sid)["ready"]


def test_strategy_switch_invalidates_review_and_pins_queued_job(setup):
    ag, _, sol, _ = setup
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
    plugins = ag.vision.strategies
    plugins.activate("area-first@1", expected="diagnosis@1")
    with pytest.raises(ValueError, match="复测证据"):
        service.submit(ag.jobs, sol.id, adaptive_budget=2, expected_context=body["context_id"],
                       evidence_id=body["evidence_id"])
    review = service.review(sol.id)
    job = service.submit(ag.jobs, sol.id, adaptive_budget=2, expected_context=body["context_id"],
                         evidence_id=review["evidence_id"])
    plugins.rollback(expected="area-first@1")
    assert ag.jobs.wait(job.id, timeout=15).status == "succeeded"
    assert service.history(sol.id)[0]["adaptive"]["plugins"] == review["plugins"]
    assert service.review(sol.id)["plugins"]["version"] == "diagnosis@1"


def test_trusted_strategy_catalog_and_worker(monkeypatch):
    from luna_industrial.industrial import strategy_plugins as plugins

    monkeypatch.setenv("LUNA_EXPERIMENT_STRATEGY", "unregistered@latest")
    with pytest.raises(ValueError):
        plugins.StrategyPlugins()
    monkeypatch.delenv("LUNA_EXPERIMENT_STRATEGY")
    manager = plugins.StrategyPlugins()
    with pytest.raises(ValueError):
        manager.activate("unregistered@latest", expected="diagnosis@1")
    manager.activate("area-first@1", expected="diagnosis@1")
    with pytest.raises(ValueError):
        manager.unload(expected="diagnosis@1")
    pinned = manager.snapshot()
    manager.unload(expected="area-first@1")
    assert manager.snapshot() is plugins.DEFAULT
    patches = [{"threshold": .2}, {"min_area": 4}]
    assert pinned.diagnose(lambda: {"patches": patches})["patches"] == patches[::-1]
    assert patches[0] == {"threshold": .2}
    with pytest.raises(ValueError, match="无效"):
        plugins._permutation([["threshold"]], "print('[1]')")
    with pytest.raises(ValueError, match="失败"):
        plugins._permutation([], "raise SystemExit(2)")
    monkeypatch.setattr(plugins, "_permutation", lambda *_: (_ for _ in ()).throw(ValueError("超时")))
    assert pinned.diagnose(lambda: {"patches": patches})["patches"] == patches


@pytest.mark.parametrize("limit,budget,used,met", [(2, 4, 0, True), (1, 4, 1, True),
                                                    (0, 1, 1, False), (0, 4, 2, True)])
def test_regression_goal_stops_and_gates_adoption(setup, limit, budget, used, met):
    ag, client, sol, ws = setup
    Image.new("L", (48, 48), 60).save(ws / "second.png")
    ag.feedback.add_regression(sol.project_id, sample="second.png", expected_verdict="NG")
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png", "second.png"], budget)
    goal = {"max_fn": limit, "max_fp": 0}
    url = f"/api/solutions/{sol.id}/experiments"
    response = client.post(url, json={**body, "goal": goal})
    assert response.status_code == 200, response.text
    job = ag.jobs.wait(response.json()["job"]["id"], timeout=15)
    assert job.status == "succeeded", job.error
    report = service.get(sol.id, job.result["experiment_id"])
    search = report["adaptive"]
    assert search["used"] == used
    assert job.result["goal"] == search["goal"] == {**goal, "met": met, "fn": 2 - used, "fp": 0}
    assert search["rounds"][-1]["retained"] == search["goal"]
    assert ag.solutions.get(sol.id).version == 1
    if met and used:
        assert service.adopt(sol.id, report["id"]).version == 2
    else:
        assert report["recommended"] is None
        with pytest.raises(ValueError):
            service.adopt(sol.id, report["id"])


def test_goal_requires_explicit_bounds_and_budget(setup):
    ag, client, sol, _ = setup
    _, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
    url = f"/api/solutions/{sol.id}/experiments"
    for goal in ([], {}, {"max_fp": 1}, {"max_fn": False, "max_fp": 0}, {"max_fn": 2, "max_fp": 0},
                 {"max_fn": 0, "max_fp": -1}, {"max_fn": 0, "max_fp": 0, "other": 1}):
        assert client.post(url, json={**body, "goal": goal}).status_code == 400
    assert client.post(url, json={"confirm": True, "goal": {"max_fn": 0, "max_fp": 0}}).status_code == 400
    assert ag.jobs.list(kind="experiment") == []


@pytest.mark.parametrize("corrupt", [False, True])
def test_task_goal_handoff_verifies_result_without_new_model_call(setup, monkeypatch, corrupt):
    ag, _, sol, _ = setup
    ag.set_current_project(sol.project_id)
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
    args = {**body, "solution_id": sol.id, "goal": {"max_fn": 0, "max_fp": 0}}
    del args["confirm"]
    approvals = []
    monkeypatch.setattr(ag, "_confirm_callback", lambda name, request: approvals.append(name) or True)
    ag.discovery = None
    ag.llm = FakeLLM([{"tool_calls": [{"name": "experiment_start", "args": args},
                                      {"name": "experiment_start", "args": args}]}, "never"])
    answer = ag.chat("/task 4 多轮调参，漏检和误检均为零")
    assert "目标实验已提交" in answer
    jobs = ag.jobs.list(kind="experiment")
    assert len(jobs) == 1 and approvals == ["experiment_start"]
    job = ag.jobs.wait(jobs[0].id, timeout=15)
    assert job.status == "succeeded", job.error
    assert "回归目标达成" in ag.chat("/task-status")
    from luna_industrial.industrial.task_runtime import ProjectTask
    assert ProjectTask(ag).snapshot()["status_code"] == "goal_report"
    from luna_industrial.engine.workflow import WorkflowStore
    from luna_industrial.industrial.experiment_workflow import goal_scope

    wf = WorkflowStore(ag.projects.base_dir / "workflow.db").latest_run(goal_scope(sol.project_id))
    assert wf is not None and wf.status == "finished"
    assert wf.projection["outputs"]["verify_goal"]["met"] is True
    assert {s["step_id"] for s in WorkflowStore(ag.projects.base_dir / "workflow.db").list_steps(wf.run_id)} == {
        "wait_job", "verify_goal", "end",
    }
    if not corrupt:
        ag.feedback.add_regression(sol.project_id, sample="ng.png", expected_verdict="OK")
        assert "回归目标达成" not in ag.chat("/task-status")
        assert "证据核验失败" in ag.chat("/resume")
        assert len(ag.llm.calls) == 1
        ag.feedback.add_regression(sol.project_id, sample="ng.png", expected_verdict="NG")
    if corrupt:
        (service._root(sol.id) / (job.result["experiment_id"] + ".json")).write_text("{}")
        assert "无法核实" in ag.chat("/task-status")
        assert "无法验证" in ag.chat("/resume")
        assert len(ag.llm.calls) == 1
        return
    assert job.result["experiment_id"] in ag.chat("/resume")
    assert "没有可恢复" in ag.chat("/resume")
    assert len(ag.llm.calls) == 1 and ag.solutions.get(sol.id).version == 1


def test_goal_revalidates_evidence_when_dequeued(setup, monkeypatch):
    from luna_industrial.engine.jobs import JobManager

    ag, _, sol, _ = setup
    service, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
    jobs = JobManager(max_workers=1)
    release = threading.Event()
    jobs.submit(lambda ctx: release.wait(10))
    try:
        queued = service.submit(jobs, sol.id, adaptive_budget=2, expected_context=body["context_id"],
                                evidence_id=body["evidence_id"], goal={"max_fn": 0, "max_fp": 0})
        ag.projects.update_spec(sol.project_id, {"workpiece": "new"})
        calls = []
        monkeypatch.setattr(ag.vision, "run", lambda **kwargs: calls.append(kwargs))
        release.set()
        job = jobs.wait(queued.id, timeout=10)
        assert job.status == "failed" and "重新确认" in job.error
        assert not calls and not service.history(sol.id)
    finally:
        release.set()
        jobs.shutdown(wait=True)


def test_goal_refusal_pauses_before_another_approval(setup, monkeypatch):
    ag, _, sol, _ = setup
    ag.set_current_project(sol.project_id)
    _, body = _adaptive_request(ag, sol, ["ok.png", "ng.png"])
    args = {**body, "solution_id": sol.id, "goal": {"max_fn": 0, "max_fp": 0}}
    del args["confirm"]
    approvals = []
    monkeypatch.setattr(ag, "_confirm_callback", lambda name, request: approvals.append(request) or False)
    ag.discovery = None
    attempt = {"name": "experiment_start", "args": args}
    ag.llm = FakeLLM([{"tool_calls": [attempt, attempt]}, "never"])
    assert "已暂停" in ag.chat("/task 4 多轮调参")
    assert len(ag.llm.calls) == len(approvals) == 1
    assert approvals[0]["完整检测次数上限（含基线）"] == body["adaptive_budget"] + 1
    assert not ag.jobs.list(kind="experiment")


def test_concurrent_regression_updates_preserve_both_samples(setup, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    agent, _, sol, ws = setup
    read = agent.feedback.list_regression
    start = threading.Barrier(2)

    def slow_read(*args, **kwargs):
        entries = read(*args, **kwargs)
        time.sleep(0.08)  # Widen the read-modify-write window.
        return entries

    monkeypatch.setattr(agent.feedback, "list_regression", slow_read)

    def add(name):
        (ws / name).write_bytes((ws / "ok.png").read_bytes())
        start.wait(timeout=5)
        return agent.feedback.add_regression(sol.project_id, sample=name, expected_verdict="OK")

    with ThreadPoolExecutor(2) as pool:
        assert len(list(pool.map(add, ["a.png", "b.png"]))) == 2
    assert {r["sample"] for r in read(sol.project_id)} == {"a.png", "b.png", "ng.png", "ok.png"}


def test_adoption_holds_regression_lock_through_version_commit(setup, monkeypatch):
    from luna_industrial.engine.workflow import exclusive_run

    ag, _, sol, _ = setup
    service = Experiments(ag.solutions, ag.vision, "default")
    job = ag.jobs.wait(service.submit(ag.jobs, sol.id).id, timeout=15)
    assert job.status == "succeeded", job.error
    path = ag.feedback._regression_path(sol.project_id).with_suffix(".lock")
    apply = ag.solutions.apply

    def checked_apply(*args, **kwargs):
        with exclusive_run(path) as acquired:
            assert not acquired
        return apply(*args, **kwargs)

    monkeypatch.setattr(ag.solutions, "apply", checked_apply)
    assert service.adopt(sol.id, job.result["experiment_id"]).version == 2
    with exclusive_run(path) as acquired:
        assert acquired


def test_trial_archive_required_by_adoption_and_recovery(setup):
    from luna_industrial.industrial.job_evidence import verify_job_evidence
    from luna_industrial.industrial.samples import SampleStore

    ag, _, sol, _ = setup
    service = Experiments(ag.solutions, ag.vision, "default")
    job = ag.jobs.wait(service.submit(ag.jobs, sol.id).id, timeout=15)
    assert job.status == "succeeded", job.error
    run = ag.runs.get(job.result["decision"]["run_id"])
    archive = SampleStore(ag.projects, sol.project_id, "default").source(run.input_manifest[0])
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="归档样本"):
        service.adopt(sol.id, job.result["experiment_id"])
    with pytest.raises(ValueError, match="归档样本"):
        verify_job_evidence(ag, job, project_id=sol.project_id, user_id="default")
    assert ag.solutions.get(sol.id).version == 1


def test_history_rechecks_references_without_adopting_claims(setup):
    ag, client, sol, ws = setup
    pid = sol.project_id
    ag.set_current_project(pid)
    job = Experiments(ag.solutions, ag.vision, "default").submit(ag.jobs, sol.id, baseline_only=True)
    job = ag.jobs.wait(job.id, timeout=15)
    assert job.status == "succeeded", job.error
    eid = job.result["experiment_id"]
    rid = job.result["decision"]["run_id"]
    text = f"误报 999 张。{sol.id} v1，运行{rid}，实验{eid}，重复引用 {rid}"
    sid = ag.sessions.save(pid, messages=[{"role": "assistant", "content": text}])["id"]

    def read():
        result = client.post(f"/api/sessions/{sid}/read", json={"project_id": pid, "number": 1})
        assert result.status_code == 200
        return result.json()["references"]

    refs = read()
    assert [r["status"] for r in refs] == ["verified"] * 3
    assert "共 2 张" in refs[1]["detail"] and "999" not in str(refs)
    assert json.loads(ag._execute_tool("session_read", {"session_id": sid, "number": 1}))["references"] == refs
    original = (ws / "ng.png").read_bytes()
    (ws / "ng.png").write_bytes(b"changed")
    assert [r["status"] for r in read()] == ["verified", "invalid", "invalid"]
    (ws / "ng.png").write_bytes(original)
    assert read() == refs
    ag.solutions.apply(sol.id, {"params": {"dark_threshold": 55}})
    assert [r["status"] for r in read()] == ["historical", "historical", "invalid"]
    rolled = ag.solutions.rollback(sol.id, 1)
    assert rolled.version == 3
    assert [r["status"] for r in read()] == ["historical", "historical", "invalid"]
    other = ag.projects.create("other").id
    other_sid = ag.sessions.save(other, messages=[{"role": "user", "content": text}])["id"]
    page = client.post(f"/api/sessions/{other_sid}/read", json={"project_id": other, "number": 1}).json()
    assert [r["status"] for r in page["references"]] == ["mentioned"] * 3
    assert "共 2 张" not in str(page)
