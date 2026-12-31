"""P3：部署检查、部署包（模型/配置/自检脚本/zip）、目标机验证与验收记录。"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.util import file_sha256

from _fakes import FakeLLM


def _setup(tmp_path):
    agent = IndustrialAgent(
        llm=FakeLLM([]),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=4,
    )
    p = agent.projects.create("P", {"workpiece": "端子", "target_env": {"cuda": False, "python": "3.12"}})
    agent.set_current_project(p.id)
    ws = agent.projects.workspace(p.id)
    Image.new("RGB", (160, 160), (128, 128, 128)).save(ws / "ok.png")
    ng = Image.new("RGB", (160, 160), (128, 128, 128))
    ImageDraw.Draw(ng).rectangle([40, 40, 79, 79], fill=(5, 5, 5))
    ng.save(ws / "ng.png")
    sol = agent.solutions.create(p.id, "端子缺陷检测", {
        "model": {"id": "builtin-anomaly-v1"},
        "params": {"score_threshold": 0.5},
    }, user_id="default")
    run_id = agent.vision.run(
        model_id="builtin-anomaly-v1",
        images=["ok.png", "ng.png"],
        project_id=p.id,
        user_id="default",
        solution_id=sol.id,
    )
    return agent, p, sol, run_id, ws


def test_deployment_check_package_verify_accept(tmp_path):
    agent, p, sol, run_id, ws = _setup(tmp_path)
    check = agent.deployment.check(p.id, solution_id=sol.id, target_env={"cuda": False, "python": "3.12"})
    assert check["ok"] is True
    names = {c["name"]: c["status"] for c in check["checks"]}
    assert names["cuda"] == "pass" and names["dependencies"] == "pass" and names["model"] == "pass"
    assert names["solution_verified"] == "pass"

    # 要求 CUDA 而当前环境无 CUDA → 检查应失败
    cuda_req = agent.deployment.check(p.id, solution_id=sol.id, target_env={"cuda": True})
    assert cuda_req["ok"] is False
    assert any(c["name"] == "cuda" and c["status"] == "fail" for c in cuda_req["checks"])

    record = agent.deployment.package(p.id, solution_id=sol.id, target_env={"cuda": False, "python": "3.12"}, user_id="default")
    dep_id = record["deployment_id"]
    out_dir = Path(record["package_dir"])
    for name in ("config/config.json", "model/model.json", "run_inspect.py", "verify_install.py", "requirements.txt", "manifest.json", "deployment.json"):
        assert (out_dir / name).is_file(), name
    zip_path = Path(record["zip_path"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as zf:
        names_in_zip = set(zf.namelist())
        assert {"config/config.json", "run_inspect.py", "verify_install.py", "manifest.json"} <= names_in_zip
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((out_dir / "config/config.json").read_text(encoding="utf-8"))
    assert manifest["spec_hash"] == cfg["spec_hash"]
    assert manifest["source_run_id"] == run_id
    assert manifest["weights"] == []
    assert len(manifest["files"]) >= 4
    for item in manifest["files"]:
        assert file_sha256(out_dir / item["file"]) == item["sha256"]

    verified = agent.deployment.verify(dep_id, user_id="default")
    assert verified["verification"]["ok"] is True, verified["verification"]
    assert verified["status"] == "verified"
    assert any(c["name"] == "runner_exit" and c["status"] == "pass" for c in verified["verification"]["checks"])

    accepted = agent.deployment.accept(dep_id, expected_display="安装后显示 ok.png OK / ng.png NG", verifier="qa", user_id="default")
    assert accepted["status"] == "accepted"
    assert accepted["acceptance"]["status"] == "passed"
    assert all(c["status"] in ("pass", "warn") for c in accepted["acceptance"]["checks"])

    listed = agent.deployment.list(p.id, user_id="default")
    assert listed and listed[0]["deployment_id"] == dep_id
    assert agent.deployment.get(dep_id, user_id="default")["status"] == "accepted"

    # 工具链路
    tools = {t.name: t for t in agent.tools}
    c_out = json.loads(tools["deployment_check"].handler({"solution_id": sol.id, "target_env": {"cuda": False}}))
    assert "checks" in c_out
    p_out = json.loads(tools["deployment_package"].handler({"solution_id": sol.id, "target_env": {"cuda": False, "python": "3.12"}}))
    dep2 = p_out["deployment_id"]
    v_out = json.loads(tools["deployment_verify"].handler({"deployment_id": dep2}))
    assert v_out["verification"]["ok"] is True
    a_out = json.loads(tools["deployment_accept"].handler({"deployment_id": dep2, "expected_display": "显示 NG 标红"}))
    assert a_out["acceptance"]["status"] == "passed"


def test_deployment_server_routes(tmp_path):
    app = build_app(data_dir=tmp_path / "srv", llm=FakeLLM([]))
    client = TestClient(app)
    pid = client.post("/api/projects", json={"name": "P", "spec": {"target_env": {"cuda": False}}}).json()["project"]["id"]
    ws_path = Path(app.state.agent.projects.workspace(pid))
    Image.new("RGB", (160, 160), (128, 128, 128)).save(ws_path / "ok.png")
    sol = client.post("/api/solutions", json={
        "project_id": pid, "name": "S",
        "spec": {"model": {"id": "builtin-anomaly-v1"}, "params": {"score_threshold": 0.5}},
    }).json()["solution"]
    client.post("/api/projects/switch", json={"project_id": pid})
    # 创建一个绑定方案的 run
    app.state.agent.vision.run(model_id="builtin-anomaly-v1", images=["ok.png"], project_id=pid, solution_id=sol["id"])

    chk = client.post(f"/api/projects/{pid}/deployments/check", json={"solution_id": sol["id"], "target_env": {"cuda": False}})
    assert chk.status_code == 200 and "checks" in chk.json()
    r = client.post(f"/api/projects/{pid}/deployments", json={"solution_id": sol["id"], "target_env": {"cuda": False}})
    assert r.status_code == 400  # 缺少 confirm
    r = client.post(f"/api/projects/{pid}/deployments", json={
        "solution_id": sol["id"], "target_env": {"cuda": False, "python": "3.12"}, "confirm": True,
    })
    assert r.status_code == 200, r.text
    dep_id = r.json()["deployment_id"]
    assert client.get(f"/api/projects/{pid}/deployments").json()["deployments"][0]["deployment_id"] == dep_id
    assert client.get(f"/api/deployments/{dep_id}").json()["deployment"]["status"] == "packaged"
    v = client.post(f"/api/deployments/{dep_id}/verify")
    assert v.status_code == 200 and v.json()["deployment"]["verification"]["ok"] is True
    a = client.post(f"/api/deployments/{dep_id}/accept", json={"expected_display": "安装完成显示检测结果", "verifier": "qa"})
    assert a.status_code == 200 and a.json()["deployment"]["acceptance"]["status"] == "passed"

def test_unverified_version_cannot_inherit_run_or_pass_acceptance(tmp_path):
    agent, p, sol, old_id, _ = _setup(tmp_path)
    agent.solutions.apply(sol.id, {"params": {"score_threshold": 0.93}})
    agent.vision.run(model_id="builtin-anomaly-v1", images=["ok.png"], project_id=p.id,
                     solution_id=sol.id, params={"score_threshold": 0.2})
    check = agent.deployment.check(p.id, solution_id=sol.id)
    assert next(c for c in check["checks"] if c["name"] == "solution_verified")["status"] == "warn"
    package = agent.deployment.package(p.id, solution_id=sol.id, images=["ok.png"])
    path = Path(package["package_dir"]) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert not manifest["verified_by_run"] and manifest["source_run_id"] is None
    # An old package may already contain a stale success flag.
    manifest.update(verified_by_run=True, source_run_id=old_id, source_input_hash=agent.runs.get(old_id).input_hash)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    record = agent.deployment.accept(package["deployment_id"], expected_display="OK")
    assert record["verification"]["ok"]
    assert record["acceptance"]["status"] == "failed"
    assert [c["name"] for c in record["acceptance"]["checks"] if c["status"] == "fail"] == ["solution_verified_by_run"]


def test_model_hash_change_invalidates_evidence(tmp_path, monkeypatch):
    agent, p, sol, _, _ = _setup(tmp_path)
    model = agent.vision.registry.get("builtin-anomaly-v1")
    monkeypatch.setattr(type(model), "model_hash", lambda self: "changed")
    check = agent.deployment.check(p.id, solution_id=sol.id)
    assert next(c for c in check["checks"] if c["name"] == "solution_verified")["status"] == "warn"

def test_accept_rejects_changed_verification_samples(tmp_path):
    agent, p, sol, _, ws = _setup(tmp_path)
    package = agent.deployment.package(p.id, solution_id=sol.id)
    Image.new("RGB", (160, 160), (129, 129, 129)).save(ws / "ok.png")
    accepted = agent.deployment.accept(package["deployment_id"], expected_display="OK")
    assert accepted["verification"]["ok"] is True
    assert accepted["acceptance"]["status"] == "failed"
    assert not json.loads(agent.tool_map["solution_preview"].handler({"solution_id": sol.id}))["verified"]


def _regression(agent, pid):
    for name in ("ok", "ng"):
        agent.feedback.add_regression(pid, sample=name + ".png", expected_verdict=name.upper())


def _run_version(agent, pid, sid):
    return agent.vision.run(project_id=pid, solution_id=sid, model_id="builtin-anomaly-v1",
                            images=["ng.png", "ok.png"])


def test_gate_compares_versions_and_rechecks_labels(tmp_path):
    ag, p, sol, rid, ws = _setup(tmp_path)
    _regression(ag, p.id)
    ag.solutions.apply(sol.id, {"quality_gate": {"max_fp": 1, "max_fn": 1}})
    current = _run_version(ag, p.id, sol.id)
    check = ag.deployment.check(p.id, solution_id=sol.id)
    gate = check["quality_gate"]
    assert gate["status"] == "pass", gate
    assert gate["baseline"]["run_id"] == rid and gate["candidate"]["run_id"] == current
    assert gate["introduced"] == gate["fixed"] == []
    assert not (ws.parent / "evaluations").exists()
    package = ag.deployment.package(p.id, solution_id=sol.id)
    assert package["quality_gate"] == gate
    manifest = json.loads((Path(package["package_dir"]) / "manifest.json").read_text("utf8"))
    assert manifest["quality_gate"] == gate
    for role in ("baseline", "candidate"):
        row = gate[role]
        assert (ws.parent / "evaluations" / row["run_id"] / (row["evaluation_id"] + ".json")).is_file()
    dep = package["deployment_id"]
    assert ag.deployment.accept(dep, expected_display="OK")["status"] == "accepted"
    # Keep both classes within the configured limits so only the changed evidence blocks acceptance.
    ag.feedback.add_regression(p.id, sample="ng.png", expected_verdict="OK")
    ag.feedback.add_regression(p.id, sample="ok.png", expected_verdict="NG")
    assert ag.deployment.check(p.id, solution_id=sol.id)["quality_gate"]["status"] == "pass"
    result = ag.deployment.accept(dep, expected_display="OK")
    assert result["status"] == "acceptance_failed"
    assert any(c["name"] == "quality_gate" and c["status"] == "fail" for c in result["acceptance"]["checks"])


def test_gate_blocks_regression_despite_relaxed_limit(tmp_path):
    ag, p, sol, _, _ = _setup(tmp_path)
    _regression(ag, p.id)
    ag.solutions.apply(sol.id, {"params": {"dark_threshold": 1}, "quality_gate": {"max_fn": 1}})
    _run_version(ag, p.id, sol.id)
    check = ag.deployment.check(p.id, solution_id=sol.id)
    gate = check["quality_gate"]
    assert not check["ok"] and gate["status"] == "fail", gate
    assert gate["candidate"]["fn"] == 1 and gate["baseline"]["fn"] == 0
    assert gate["introduced"] == ["ng.png"]
    with pytest.raises(ValueError, match="增加"):
        ag.deployment.package(p.id, solution_id=sol.id)


def test_gate_blocks_missing_stale_and_corrupt_evidence(tmp_path):
    ag, p, sol, _, ws = _setup(tmp_path)
    assert ag.deployment.check(p.id, solution_id=sol.id)["quality_gate"]["status"] == "warn"
    _regression(ag, p.id)
    with pytest.raises(ValueError, match="完整回归集"):
        ag.deployment.package(p.id, solution_id=sol.id, images=["ok.png"])
    ag.feedback.add_regression(p.id, sample="ok.png", expected_verdict="NG")
    with pytest.raises(ValueError, match="漏检"):
        ag.deployment.package(p.id, solution_id=sol.id)
    (ws / "ok.png").write_bytes((ws / "ng.png").read_bytes())
    _run_version(ag, p.id, sol.id)
    with pytest.raises(ValueError, match="内容已变"):
        ag.deployment.package(p.id, solution_id=sol.id)
    (ws.parent / "regression.json").write_text("broken")
    with pytest.raises(ValueError, match="回归集损坏"):
        ag.deployment.package(p.id, solution_id=sol.id)


@pytest.mark.parametrize("name", ["ok", "ng"])
def test_single_class_cannot_pass_release_gate(tmp_path, name):
    ag, p, sol, _, _ = _setup(tmp_path)
    ag.feedback.add_regression(p.id, sample=name + ".png", expected_verdict=name.upper())
    ag.solutions.apply(sol.id, {"quality_gate": {}})
    _run_version(ag, p.id, sol.id)
    gate = ag.deployment.check(p.id, solution_id=sol.id)["quality_gate"]
    assert gate["status"] == "fail" and "证据不足" in gate["detail"]
    assert gate["candidate"]["fp"] == gate["candidate"]["fn"] == 0
    with pytest.raises(ValueError, match="证据不足"):
        ag.deployment.package(p.id, solution_id=sol.id)


def test_same_image_cannot_represent_both_classes(tmp_path):
    ag, p, sol, _, ws = _setup(tmp_path)
    (ws / "ng.png").write_bytes((ws / "ok.png").read_bytes())
    _regression(ag, p.id)
    _run_version(ag, p.id, sol.id)
    with pytest.raises(ValueError, match="冲突标注"):
        ag.deployment.package(p.id, solution_id=sol.id)


def test_partial_trial_does_not_replace_complete_evidence(tmp_path):
    ag, p, sol, rid, _ = _setup(tmp_path)
    _regression(ag, p.id)
    ag.vision.run(project_id=p.id, solution_id=sol.id, model_id="builtin-anomaly-v1", images=["ok.png"])
    check = ag.deployment.check(p.id, solution_id=sol.id)
    assert check["quality_gate"]["candidate"]["run_id"] == rid
    package = ag.deployment.package(p.id, solution_id=sol.id)
    assert package["quality_gate"] == check["quality_gate"]
    assert package["quality_gate"]["status"] == "pass"
    with pytest.raises(ValueError, match="完整回归集"):
        ag.deployment.package(p.id, solution_id=sol.id, images=["ok.png"])


def test_reverification_requires_fresh_acceptance(tmp_path):
    ag, p, sol, _, _ = _setup(tmp_path)
    _regression(ag, p.id)
    dep = ag.deployment.package(p.id, solution_id=sol.id)["deployment_id"]
    first = ag.deployment.accept(dep, expected_display="OK")
    assert first["status"] == "accepted"
    assert first["acceptance"]["verification_id"] == first["verification"]["id"]
    failed = ag.deployment.verify(dep, workspace=str(tmp_path))
    assert failed["status"] == "verification_failed"
    assert failed["acceptance"] is None
    assert failed["acceptance_history"][0]["acceptance"] == first["acceptance"]
    second = ag.deployment.accept(dep, expected_display="OK")
    assert second["status"] == "accepted"
    assert second["acceptance"]["verification_id"] != first["verification"]["id"]
    ag.deployment.verify(dep)
    fresh = ag.deployment.get(dep)
    assert fresh["status"] == "verified" and fresh["acceptance"] is None
    assert fresh["acceptance_history"][-1]["acceptance"] == second["acceptance"]


def test_gate_requires_configured_evidence(tmp_path):
    ag, p, sol, _, _ = _setup(tmp_path)
    ag.solutions.apply(sol.id, {"quality_gate": {}})
    with pytest.raises(ValueError, match="建立回归集"):
        ag.deployment.package(p.id, solution_id=sol.id)
    _regression(ag, p.id)
    ag.solutions.apply(sol.id, {"quality_gate": {"max_fp": True}})
    with pytest.raises(ValueError, match="非负整数"):
        ag.deployment.package(p.id, solution_id=sol.id)
    ag.solutions.apply(sol.id, {"quality_gate": {"max_fp": 0}})
    _run_version(ag, p.id, sol.id)
    with pytest.raises(ValueError, match="试跑 v3"):
        ag.deployment.package(p.id, solution_id=sol.id)
    ag.solutions.apply(sol.id, {"quality_gate": {"baseline_version": 1}})
    _run_version(ag, p.id, sol.id)
    assert ag.deployment.check(p.id, solution_id=sol.id)["quality_gate"]["status"] == "pass"


def test_gate_rejects_damaged_snapshot(tmp_path):
    ag, p, sol, _, ws = _setup(tmp_path)
    _regression(ag, p.id)
    package = ag.deployment.package(p.id, solution_id=sol.id)
    row = package["quality_gate"]["candidate"]
    path = ws.parent / "evaluations" / row["run_id"] / (row["evaluation_id"] + ".json")
    snapshot = json.loads(path.read_text("utf8"))
    snapshot["metrics"]["fn"] = 20
    path.write_text(json.dumps(snapshot))
    for _ in range(2):
        result = ag.deployment.accept(package["deployment_id"], expected_display="OK")
        assert result["status"] == "acceptance_failed"
        assert any(c["name"] == "quality_gate" and c["status"] == "fail" for c in result["acceptance"]["checks"])
        path.unlink(missing_ok=True)


def test_corrupt_archive_blocks_acceptance_even_without_regression(tmp_path):
    from luna_industrial.industrial.samples import SampleStore

    ag, p, sol, rid, ws = _setup(tmp_path)
    package = ag.deployment.package(p.id, solution_id=sol.id)
    run = ag.runs.get(rid)
    source = run.input_manifest[0]
    archive = SampleStore(ag.projects, p.id, "default").source(source)
    original = archive.read_bytes()
    archive.write_bytes(b"damaged")
    assert (ws / source["file"]).read_bytes() == original
    assert not json.loads(ag.tool_map["solution_preview"].handler({"solution_id": sol.id}))["verified"]
    accepted = ag.deployment.accept(package["deployment_id"], expected_display="OK")
    assert accepted["acceptance"]["status"] == "failed"
    assert ag.runs.get(rid).status == "succeeded"
    archive.write_bytes(original)
    assert ag.deployment.accept(package["deployment_id"], expected_display="OK")["status"] == "accepted"


@pytest.mark.parametrize("change", ["version_body", "sample_id"])
def test_background_and_preview_reject_inconsistent_evidence(tmp_path, change):
    ag, p, sol, rid, _ = _setup(tmp_path)
    binding = ag.vision.resolve_binding(project_id=p.id, solution_id=sol.id,
                                        model_id="builtin-anomaly-v1", images=["ok.png", "ng.png"])
    ag.vision.verify_background_run(rid, project_id=p.id, expected=binding)
    if change == "version_body":
        version_path = ag.solutions.solution_dir(sol.id) / "versions" / "v1.json"
        raw = json.loads(version_path.read_text(encoding="utf-8"))
        raw["spec"]["params"]["score_threshold"] = 0.8
        version_path.write_text(json.dumps(raw), encoding="utf-8")
    else:
        run = ag.runs.get(rid)
        run.results[0]["sample_id"] = run.results[1]["sample_id"]
        ag.runs._save(run)
    with pytest.raises(ValueError):
        ag.vision.verify_background_run(rid, project_id=p.id, expected=binding)
    assert not json.loads(ag.tool_map["solution_preview"].handler({"solution_id": sol.id}))["verified"]
