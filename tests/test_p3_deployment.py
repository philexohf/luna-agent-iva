"""P3：部署检查、部署包（模型/配置/自检脚本/zip）、目标机验证与验收记录。"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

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
