"""Project task checkpoints use local test doubles only."""

import json
import threading

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from _fakes import FakeLLM
from luna_industrial.engine.jobs import Job
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.task_runtime import ProjectTask, _exclusive


def call(name, **args):
    return {"tool_calls": [{"name": name, "args": args}]}


def agent_for(root, *script, pid=None, **kwargs):
    a = IndustrialAgent(llm=FakeLLM(list(script)), data_dir=root, **kwargs)
    a.set_current_project(pid or a.projects.create("demo").id)
    return a


def test_budget_restart_and_terminal_state(tmp_path):
    a = agent_for(tmp_path, call("vision_models"))
    assert "暂停" in a.chat("/task 1 读取检测模型")
    assert len(a.llm.calls) == 1
    storage = json.dumps(ProjectTask(a).store.dump_all(), ensure_ascii=False)
    assert "读取检测模型" not in storage
    b = agent_for(tmp_path, "done", pid=a.current_project_id)
    assert "vision_models" in b.chat("/task-status")
    assert "未完成" in b.chat("/task other")
    b._session_approvals.add("old")
    assert b.chat("/resume 2") == "done"
    assert not b._session_approvals and b.task_window is None
    assert "累计 2 轮" in b.chat("/task-status")
    snapshot = ProjectTask(b).snapshot()
    assert snapshot["rounds"] == 2 and snapshot["segment_rounds"] == 1
    assert snapshot["finished_at"] and snapshot["status_code"] == "finished"
    assert "没有可恢复" in b.chat("/resume")
    assert len(b.llm.calls) == 1


@pytest.mark.parametrize("change,expected", [
    ("tools", "工具不可用"), ("solution", "版本"), ("project", "需求"),
    ("history", "会话"), ("pending", "禁止重放"), ("owner", "无法验证"),
])
def test_resume_checks_before_model_call(tmp_path, change, expected):
    a = agent_for(tmp_path, call("vision_models"))
    pid = a.current_project_id
    a.chat("/task 1 查看模型")
    if change == "tools":
        a._tools_enabled = False
        task = ProjectTask(a)
        task._load()
        assert expected in task._resume_error()
        assert len(a.llm.calls) == 1
        return
    if change == "solution":
        a.solutions.create(pid, "new", {})
    elif change == "project":
        a.projects.update_spec(pid, {"workpiece": "new"})
    elif change == "history":
        a.replace_history([])
    else:
        task = ProjectTask(a)
        task._load()
        task.data[change] = "other"
        task._save()
    assert expected in a.chat("/resume")
    assert len(a.llm.calls) == 1


def _image(agent, name="ng.png"):
    workspace = agent.projects.workspace(agent.current_project_id)
    img = Image.new("RGB", (100, 100), (128, 128, 128))
    ImageDraw.Draw(img).rectangle([10, 10, 49, 49], fill=(5, 5, 5))
    img.save(workspace / name)
    return workspace / name


def test_background_vision_evidence_verified_before_resume(tmp_path):
    a = agent_for(
        tmp_path,
        call("vision_run", model_id="builtin-anomaly-v1", images=["ng.png"], background=True),
        "done",
        confirm=lambda *_: True,
    )
    _image(a)
    a.chat("/task 1 后台检测")
    jobs = a.jobs.list(kind="vision_run")
    assert len(jobs) == 1
    job = a.jobs.wait(jobs[0].id, timeout=10)
    assert job.status == "succeeded", job.error
    assert job.result["status"] == "succeeded"
    assert a.runs.get(job.result["run_id"]).status == "succeeded"
    assert "未解决" not in a.chat("/task-status")
    task = ProjectTask(a)
    task._load()
    assert task.data["job_evidence"][job.id]["verified"] is True
    assert task.data["job_evidence"][job.id]["run_id"] == job.result["run_id"]
    assert f"job/{job.id}" not in task.data.get("failures", {})
    assert a.chat("/resume") == "done"
    task._load()
    assert task.data["state"] == "finished"
    assert task.data["job_evidence"][job.id]["verified"] is True


def test_background_vision_evidence_change_blocks_and_recovers(tmp_path):
    a = agent_for(
        tmp_path,
        call("vision_run", model_id="builtin-anomaly-v1", images=["ng.png"], background=True),
        "done",
        confirm=lambda *_: True,
    )
    image_path = _image(a)
    original = image_path.read_bytes()
    a.chat("/task 1 后台检测")
    job = a.jobs.list(kind="vision_run")[0]
    job = a.jobs.wait(job.id, timeout=10)
    assert job.status == "succeeded", job.error
    a.chat("/task-status")
    task = ProjectTask(a)
    task._load()
    assert task.data["job_evidence"][job.id]["verified"] is True

    image_path.write_bytes(b"changed-input")
    status = a.chat("/task-status")
    assert "核实运行记录" in status
    task._load()
    assert task.data["failures"][f"job/{job.id}"] == "evidence"
    assert task.data["job_evidence"][job.id]["verified"] is False
    assert task.snapshot()["status_code"] == "evidence_invalid"
    calls = len(a.llm.calls)
    blocked = a.chat("/resume")
    assert "证据核验失败" in blocked
    assert len(a.llm.calls) == calls

    image_path.write_bytes(original)
    assert a.chat("/resume") == "done"
    task._load()
    assert task.data["state"] == "finished"
    assert task.data["job_evidence"][job.id]["verified"] is True
    assert f"job/{job.id}" not in task.data.get("failures", {})


def test_stop_and_cancel_are_distinct(tmp_path):
    stop = threading.Event()
    def interrupt(_):
        stop.set()
        return "incomplete"
    a = agent_for(tmp_path, interrupt)
    a.chat("/task 查看模型", cancel_event=stop)
    assert "暂停" in a.chat("/task-status")
    assert "已取消" in a.chat("/cancel-task")
    assert "没有可恢复" in a.chat("/resume")
    assert len(a.llm.calls) == 1


def test_exception_is_resumable(tmp_path):
    def fail(_):
        raise RuntimeError("offline")
    a = agent_for(tmp_path, call("vision_models"), fail, "done")
    with pytest.raises(RuntimeError, match="offline"):
        a.chat("/task 3 检查模型")
    assert "vision_models" in a.chat("/task-status")
    assert a.chat("/resume") == "done"


def test_device_commands_never_replayed(tmp_path):
    calls = []
    action = call("camera_capture", camera_id="test")
    a = agent_for(tmp_path, action, action, "end", confirm=lambda *_: True)
    a.tool_map["camera_capture"].handler = lambda args: calls.append(args) or '{"ok":true}'
    a.chat("/task 1 相机采集")
    a.chat("/resume")
    assert len(calls) == 1
    assert any("禁止下发设备" in m["content"] for m in a.messages if m["role"] == "tool")


def test_legacy_phase_checkpoint_still_loads(tmp_path):
    a = agent_for(tmp_path, call("vision_models"), "done")
    a.chat("/task 1 查看模型")
    task = ProjectTask(a)
    task._load()
    legacy = dict(task.data)
    legacy["schema"] = 1
    legacy["phase"] = "plan"
    task.store.delete_scope(a.current_project_id)
    task.path.parent.mkdir(parents=True, exist_ok=True)
    task.path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    assert a.chat("/resume") == "done"
    assert ProjectTask(a).snapshot()["state"] == "finished"


def test_resume_requires_job_receipt_and_new_approval(tmp_path):
    approvals = []
    a = agent_for(tmp_path, call("vision_run", model_id="test", images=["1.png"]),
                  call("project_update", patch={"workpiece": "test"}), "done",
                  confirm=lambda name, _: approvals.append(name) or True)
    a.tool_map["vision_run"].handler = lambda _: '{"job_id":"j1","status":"queued"}'
    job = Job(id="j1", owner=a.user_id, kind="vision_run", metadata={"project_id": a.current_project_id})
    a.jobs._jobs[job.id] = job
    a.chat("/task 1 检测并更新项目需求")
    assert ProjectTask(a).snapshot()["status_code"] == "waiting_job"
    assert "等待后台作业" in a.chat("/task-status")
    assert "queued" in a.chat("/resume")
    job.status = "succeeded"
    job.metadata["project_id"] = "else"
    assert ProjectTask(a).snapshot()["status_code"] == "job_blocked"
    assert "unknown" in a.chat("/resume")
    job.metadata["project_id"] = a.current_project_id
    assert ProjectTask(a).snapshot()["status_code"] == "pending_verification"
    a.chat("/task-status")
    status = json.loads(a.tool_map["system_status"].handler({"section": "tasks"}))["tasks"]
    assert status["recent_jobs"][0]["evidence_state"] == "status_only"
    assert status["recent_jobs"][0]["evidence_verified"] is None
    assert a.chat("/resume") == "done"
    assert approvals == ["vision_run", "project_update"]


def test_invalid_budget_and_concurrent_worker(tmp_path):
    a = agent_for(tmp_path, max_turns=3)
    for text in ("/task 0 demo", "/task 4 demo", "/task -2 demo"):
        assert "预算" in a.chat(text)
    with _exclusive(ProjectTask(a).path.with_suffix(".lock")) as locked:
        assert locked
        assert "其他会话" in a.chat("/task 1 demo")
    assert not a.llm.calls


def test_successful_write_cannot_repeat_after_resume(tmp_path):
    approvals = []
    update = call("project_update", patch={"workpiece": "demo"})
    a = agent_for(tmp_path, update, update, "done", confirm=lambda name, _: approvals.append(name) or True)
    a.chat("/task 1 更新项目")
    a.chat("/resume")
    assert approvals == ["project_update"]
    assert any("已有成功回执" in m["content"] for m in a.messages if m["role"] == "tool")


def test_web_budget_and_status(tmp_path):
    llm = FakeLLM([call("vision_models"), "finished"])
    app = build_app(data_dir=tmp_path, llm=llm)
    agent = app.state.agent
    pid = agent.projects.create("demo").id
    agent.set_current_project(pid)
    client = TestClient(app)

    def post(text):
        return client.post("/api/chat", json={"message": text, "project_id": pid}).text

    assert "暂停" in post("/task 1 检查检测模型")
    assert "vision_models" in post("/task-status")
    state = json.loads(agent.tool_map["system_status"].handler({"section": "tasks"}))
    assert state["tasks"]["checkpoint"]["last_success_round"] == 1
    snapshot = client.get(f"/api/projects/{pid}/task").json()["task"]
    assert snapshot["state"] == "paused" and snapshot["status_code"] == "round_limit"
    assert snapshot["status_label"] in post("/task-status")
    assert snapshot == state["tasks"]["checkpoint"]
    diagnosis = json.loads(agent.tool_map["system_diagnose"].handler({"target": "tasks"}))
    assert diagnosis["evidence"]["tasks"]["checkpoint"]["status_code"] == "round_limit"
    step = ProjectTask(agent).store.list_steps(snapshot["id"])[0]
    assert step["status"] == "paused" and step["error_class"] is None
    assert "finished" in post("/resume 2")
    assert len(llm.calls) == 2


def test_sse_commands_are_local(tmp_path):
    a = build_app(data_dir=tmp_path, llm=FakeLLM()).state.agent
    a.set_current_project(a.projects.create("demo").id)
    events = list(a.stream("/task-status"))
    assert any(kind == "text" and "没有任务" in text for kind, text in events)
    assert not a.llm.calls


def test_failed_receipt_survives_unrelated_success_and_text(tmp_path):
    a = agent_for(tmp_path, call("vision_models"), call("solution_list"), "已完成",
                  call("vision_models"), "已修复")
    handler = a.tool_map["vision_models"].handler
    a.tool_map["vision_models"].handler = lambda _: '{"ok":false,"status":"failed"}'
    assert "任务暂停" in a.chat("/task 查看模型和方案")
    snapshot = ProjectTask(a).snapshot()
    assert snapshot["failures"] == {"vision_models": "execution"}
    assert snapshot["last_success"] == "solution_list"
    assert "核对执行记录" in a.chat("/task-status")
    a.tool_map["vision_models"].handler = handler
    assert a.chat("/resume") == "已修复"
    assert ProjectTask(a).snapshot()["state"] == "finished"


def test_task_cannot_accept_missing_run(tmp_path):
    a = agent_for(tmp_path, confirm=lambda *_: True)
    sid = a.solutions.create(a.current_project_id, "trial", {}).id
    a.llm = FakeLLM([call("vision_run", model_id="demo", images=["part.png"], solution_id=sid),
                     "检测已通过"])
    a.tool_map["vision_run"].handler = lambda _: '{"ok":true,"status":"succeeded","run_id":"missing"}'
    assert "任务暂停" in a.chat("/task 运行检测")
    snapshot = ProjectTask(a).snapshot()
    assert list(snapshot["failures"].values()) == ["evidence"]
    assert not snapshot.get("last_success")


def test_request_persisted_before_dispatch_and_private_receipt(tmp_path):
    def inspect(_):
        checkpoint_task = ProjectTask(a)
        checkpoint_task._load()
        checkpoint = checkpoint_task.data
        request = checkpoint["decisions"][-1]
        assert request["round"] == 1 and request["receipts"] == []
        assert request["revision"] == checkpoint["revision"]
        assert len(request["context_hash"]) == len(request["tools_hash"]) == 64
        return call("project_update", patch={"workpiece": "private-part"})

    a = agent_for(tmp_path, inspect, confirm=lambda *_: True)
    a.chat("/task 1 更新项目 private-goal")
    task = ProjectTask(a)
    task._load()
    raw = json.dumps(task.store.dump_all(), ensure_ascii=False)
    assert "private-goal" not in raw and "private-part" not in raw
    data = task.data
    request = data["decisions"][0]
    assert request["receipts"][0]["action_hash"] == data["effects"][0]
    assert "intent" not in data and "pending" not in data
    assert request["decision_id"] in a.chat("/task-status")
    events = [t for t in a.projects.list_traces(a.current_project_id) if t["type"].startswith("decision.")]
    assert [e["type"] for e in events] == ["decision.request", "decision.receipt"]
    assert all(e["detail"]["decision_id"] == request["decision_id"] for e in events)


def test_no_model_dispatch_without_request_checkpoint(tmp_path, monkeypatch):
    a = agent_for(tmp_path, "never called")
    def fail(self):
        raise OSError("write failed")
    monkeypatch.setattr(ProjectTask, "_save", fail)
    with pytest.raises(OSError, match="write failed"):
        a.chat("/task test")
    assert not a.llm.calls and a.task_window is None


def test_unknown_write_result_blocks_batch_and_restart(tmp_path):
    first = call("project_update", patch={"workpiece": "x"})
    first["tool_calls"].append(call("project_update", patch={"workpiece": "y"})["tool_calls"][0])
    a = agent_for(tmp_path, first, "never called", confirm=lambda *_: True)
    calls = []

    def lost(args):
        task = ProjectTask(a)
        task._load()
        intent = task.data["intent"]
        calls.append(intent)
        raise RuntimeError("lost acknowledgement")

    a.tool_map["project_update"].handler = lost
    assert "禁止自动重放" in a.chat("/task 3 更新项目")
    assert len(calls) == len(a.llm.calls) == 1
    b = agent_for(tmp_path, "never called", pid=a.current_project_id)
    assert "禁止重放" in b.chat("/resume")
    assert not b.llm.calls


def test_project_jobs_and_evidence_refresh(tmp_path):
    app = build_app(data_dir=tmp_path, llm=FakeLLM([
        call("vision_run", model_id="builtin-anomaly-v1", images=["ng.png"], background=True)
    ]))
    a = app.state.agent
    a._confirm_callback = lambda *_: True
    pid = a.projects.create("demo").id
    other = a.projects.create("other").id
    a.set_current_project(pid)
    image = _image(a)
    a.chat("/task 1 后台检测")
    job = a.jobs.wait(a.jobs.list(kind="vision_run")[0].id, timeout=10)
    url = f"/api/projects/{pid}/task"
    with TestClient(app) as client:
        assert client.get(f"/api/jobs?project_id={other}").json()["jobs"] == []
        assert client.get(f"/api/jobs?project_id={pid}").json()["jobs"][0]["id"] == job.id
        task = client.get(url).json()["task"]
        assert task["job_states"] == {job.id: "succeeded"}
        endpoint = url + "/verify"
        assert client.post(endpoint, json={"task_id": "stale"}).status_code == 409
        payload = {"task_id": task["id"]}
        with _exclusive(ProjectTask(a).path.with_suffix(".lock")):
            assert client.post(endpoint, json=payload).status_code == 409
        assert client.post(endpoint, json=payload).json()["task"]["job_evidence"][job.id]["verified"]
        image.write_bytes(b"changed")
        assert not client.post(endpoint, json=payload).json()["task"]["job_evidence"][job.id]["verified"]
        assert len(a.llm.calls) == 1


def test_running_interrupted_and_uncertain_are_distinct(tmp_path):
    agent = agent_for(tmp_path, call("vision_models"))
    agent.chat("/task 1 检查模型")
    task = ProjectTask(agent)
    task._load()
    task.data.update(state="running")
    task.data.pop("pause_reason", None)
    task._save()
    with _exclusive(task.path.with_suffix(".lock")) as locked:
        assert locked
        assert ProjectTask(agent).snapshot()["status_code"] == "running"
    snapshot = ProjectTask(agent).snapshot()
    assert snapshot["state"] == "running" and snapshot["status_code"] == "interrupted"
    assert task.refresh_evidence(snapshot["id"])["status_code"] == "interrupted"
    assert snapshot["status_label"] in agent.chat("/task-status")
    task.data.update(pending="camera_capture")
    task._save()
    assert ProjectTask(agent).snapshot()["status_code"] == "uncertain"
    assert "禁止重放" in agent.chat("/resume")
    assert len(agent.llm.calls) == 1


def test_cancelled_task_keeps_independent_job_and_terminal_state(tmp_path):
    agent = agent_for(tmp_path, call("vision_run", model_id="test", images=["1.png"]),
                      confirm=lambda *_: True)
    agent.tool_map["vision_run"].handler = lambda _: '{"job_id":"j","status":"queued"}'
    job = Job(id="j", owner=agent.user_id, kind="vision_run", metadata={"project_id": agent.current_project_id})
    agent.jobs._jobs[job.id] = job
    agent.chat("/task 1 检测")
    assert "独立运行" in agent.chat("/cancel-task")
    snapshot = ProjectTask(agent).snapshot()
    assert snapshot["status_code"] == "cancelled"
    assert snapshot["job_states"] == {"j": "queued"}
    job.status = "failed"
    assert ProjectTask(agent).snapshot()["status_code"] == "cancelled"
    assert "没有可恢复" in agent.chat("/resume")
