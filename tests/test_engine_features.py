"""引擎增强：统一审批闸门、空回复 nudge、参数校验、异步任务管理器。"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from luna_industrial.engine.agent import AgentCore
from luna_industrial.engine.jobs import JobManager
from luna_industrial.engine.tools import ApprovalTier, Tool, is_failed_result
from luna_industrial.industrial.agent import IndustrialAgent

from _fakes import FakeLLM


class _MiniAgent(AgentCore):
    def __init__(self, tmp_path, handler, confirm=None, **kwargs):
        super().__init__(
            llm=FakeLLM([]),
            agent_root=str(tmp_path / "agent"),
            log_enabled=False,
            **kwargs,
        )
        self.system_prompt = ""
        self._custom = Tool(
            name="risky",
            description="risk tool",
            parameters={},
            handler=handler,
            approval_tier=ApprovalTier.ASK,
        )
        self._all_tools = [self._custom]
        self.tool_map = {"risky": self._custom}
        self.approval_callback = confirm

    @property
    def tools(self):
        return self._all_tools


def test_engine_central_approval_gate_fails_closed(tmp_path):
    calls = []

    def handler(args):
        calls.append(args)
        return "executed"

    agent_deny = _MiniAgent(tmp_path, handler, confirm=None)
    out = agent_deny._execute_tool("risky", {})
    assert out.startswith("安全拒绝") and is_failed_result(out)
    assert calls == []

    agent_no = _MiniAgent(tmp_path / "b", handler, confirm=lambda _n, _a: False)
    out = agent_no._execute_tool("risky", {})
    assert out.startswith("安全拒绝") and calls == []

    agent_yes = _MiniAgent(tmp_path / "c", handler, confirm=lambda _n, _a: True)
    assert agent_yes._execute_tool("risky", {}) == "executed"
    assert calls == [{}]


def test_industrial_confirm_called_once_not_twice(tmp_path):
    confirm_calls = []

    def confirm(name, args):
        confirm_calls.append(name)
        return True

    agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "vision_run", "args": {"model_id": "builtin-anomaly-v1", "images": ["ng.png"]}}]},
            "完成",
        ]),
        data_dir=tmp_path / "data",
        confirm=confirm,
        max_turns=4,
    )
    p = agent.projects.create("P")
    agent.set_current_project(p.id)
    img = Image.new("RGB", (100, 100), (128, 128, 128))
    ImageDraw.Draw(img).rectangle([10, 10, 49, 49], fill=(5, 5, 5))
    img.save(agent.projects.workspace(p.id) / "ng.png")
    assert "完成" in agent.chat("试跑")
    assert confirm_calls.count("vision_run") == 1


def test_engine_tool_validate_types_and_enum():
    tool = Tool(
        name="t",
        description="d",
        parameters={
            "n": {"type": "number"},
            "arr": {"type": "array"},
            "obj": {"type": "object"},
            "mode": {"type": "string", "enum": ["a", "b"]},
        },
        handler=lambda _a: "",
    )
    assert tool.validate({"n": 1.5, "arr": [1], "obj": {"x": 1}, "mode": "a"}) is None
    assert "number" in tool.validate({"n": True, "arr": [], "obj": {}, "mode": "a"})
    assert "number" in tool.validate({"n": "1.5", "arr": [], "obj": {}, "mode": "a"})
    assert "array" in tool.validate({"n": 1, "arr": "x", "obj": {}, "mode": "a"})
    assert "object" in tool.validate({"n": 1, "arr": [], "obj": [1], "mode": "a"})
    assert "取值非法" in tool.validate({"n": 1, "arr": [], "obj": {}, "mode": "c"})


def test_empty_response_nudge_retries_then_succeeds(tmp_path):
    llm = FakeLLM(["", "有效回答"])
    agent = IndustrialAgent(llm=llm, data_dir=tmp_path / "data", confirm=lambda *_: True, max_turns=4)
    answer = agent.chat("你好")
    assert answer == "有效回答"
    assert len(llm.calls) == 2
    assert any(m.get("role") == "system" and "空" in str(m.get("content")) for m in agent.messages)


def test_empty_response_twice_returns_safe_notice(tmp_path):
    llm = FakeLLM(["", ""])
    agent = IndustrialAgent(llm=llm, data_dir=tmp_path / "data", confirm=lambda *_: True, max_turns=4)
    answer = agent.chat("你好")
    assert "空响应" in answer
    assert len(llm.calls) == 2


def test_job_manager_lifecycle_progress_cancel_and_persistence(tmp_path):
    events = []
    manager = JobManager(max_workers=1, state_dir=tmp_path / "jobs", event_callback=lambda ev, job: events.append(ev))

    def work(ctx):
        ctx.update(progress=0.5, message="half")
        return {"value": 42}

    job = manager.submit(work, owner="alice", kind="demo")
    done = manager.wait(job.id, owner="alice", timeout=5)
    assert done.status == "succeeded" and done.result == {"value": 42} and done.progress == 1.0
    assert manager.get(job.id, owner="alice").status == "succeeded"
    assert "job.started" in events and "job.succeeded" in events
    assert len(manager.list(owner="alice")) == 1

    started = threading.Event()

    def blocking(ctx):
        started.set()
        ctx.cancel_event.wait(timeout=5)
        return "should-not-win"

    job2 = manager.submit(blocking, owner="alice", kind="slow")
    assert started.wait(timeout=3)
    assert manager.cancel(job2.id, owner="alice") is True
    cancelled = manager.wait(job2.id, owner="alice", timeout=5)
    assert cancelled.status == "cancelled"
    assert manager.cancel(job2.id, owner="alice") is False
    manager.shutdown(wait=True)

    # 持久化：重启后历史任务仍在，未结束任务标为 failed（进程中断）
    path = tmp_path / "jobs" / "jobs"
    (path / "job_orphan.json").write_text(json.dumps({
        "id": "job_orphan", "owner": "alice", "kind": "demo", "status": "running"
    }), encoding="utf-8")
    manager2 = JobManager(max_workers=1, state_dir=tmp_path / "jobs")
    assert manager2.get(job.id, owner="alice").status == "succeeded"
    orphan = manager2.get("job_orphan", owner="alice")
    assert orphan.status == "failed" and "中断" in (orphan.error or "")
    manager2.shutdown(wait=True)


def test_background_vision_run_and_job_tools(tmp_path):
    agent = IndustrialAgent(
        llm=FakeLLM([
            {"tool_calls": [{"name": "vision_run", "args": {
                "model_id": "builtin-anomaly-v1", "images": ["ng.png"], "background": True
            }}]},
            "已提交后台任务",
        ]),
        data_dir=tmp_path / "data",
        confirm=lambda *_: True,
        max_turns=4,
    )
    p = agent.projects.create("P")
    agent.set_current_project(p.id)
    img = Image.new("RGB", (100, 100), (128, 128, 128))
    ImageDraw.Draw(img).rectangle([10, 10, 49, 49], fill=(5, 5, 5))
    img.save(agent.projects.workspace(p.id) / "ng.png")
    assert "已提交后台任务" in agent.chat("后台试跑")
    tool_msgs = [m["content"] for m in agent.messages if m.get("role") == "tool"]
    payload = json.loads(tool_msgs[0])
    assert payload["ok"] is True and payload["job_id"]
    job = agent.jobs.wait(payload["job_id"], owner="default", timeout=5)
    assert job.status == "succeeded"
    run_id = job.result["run_id"]
    assert agent.runs.get(run_id).status == "succeeded"
    status_tool = next(t for t in agent.tools if t.name == "job_status")
    status = json.loads(status_tool.handler({"job_id": payload["job_id"]}))
    assert status["job"]["status"] == "succeeded"
    listing = json.loads(next(t for t in agent.tools if t.name == "job_list").handler({}))
    assert any(j["id"] == payload["job_id"] for j in listing["jobs"])

def test_queued_cancellation_emits_once_and_survives_restart(tmp_path):
    import threading
    import pytest
    release = threading.Event()
    events = []
    jobs = JobManager(max_workers=1, state_dir=tmp_path,
                      event_callback=lambda name, job: events.append((name, job.id)))
    jobs.submit(lambda ctx: release.wait(5))
    try:
        queued = jobs.submit(lambda ctx: pytest.fail("cancelled work ran"))
        assert jobs.cancel(queued.id)
        assert not jobs.cancel(queued.id)
    finally:
        release.set()
        jobs.shutdown(wait=True)
    assert events.count(("job.cancelled", queued.id)) == 1
    restored = JobManager(state_dir=tmp_path)
    try:
        assert restored.get(queued.id).status == "cancelled"
        assert not restored.cancel(queued.id)
        with pytest.raises(KeyError):
            restored.cancel(queued.id, owner="another")
    finally:
        restored.shutdown(wait=True)


@pytest.mark.parametrize("where", ["guard", "approval", "exception", "unload", "identity", "replacement"])
def test_dispatch_declines_changed_request(tmp_path, where):
    calls = []
    args = {"payload": {"nested": [1]}}

    def guard(name, request):
        if where == "guard":
            request["payload"]["nested"].append(2)
        if where == "exception":
            raise RuntimeError()

    def approve(name, request):
        if where == "approval":
            request["payload"]["nested"].append(2)
        if where == "unload":
            assert remove()
        if where == "identity":
            agent.user_id = "other"
        if where == "replacement":
            agent._custom.handler = lambda _: calls.append("replacement")
        return True

    agent = _MiniAgent(tmp_path, calls.append, approve)
    agent._custom.parameters["payload"] = {"type": "object"}
    remove = agent.add_tool_hook("guard", guard)
    assert agent._execute_tool("risky", args).startswith("安全拒绝")
    assert args == {"payload": {"nested": [1]}} and not calls


def test_advisories_observers_and_handler_get_private_arguments(tmp_path):
    from luna_industrial.engine.tools import is_tool_approved

    seen = []
    def observe(name, args, *result):
        seen.append((args["item"].pop(), is_tool_approved(name, {"item": [1]})))
        raise RuntimeError()

    def handle(args):
        assert is_tool_approved("risky", args)
        args["item"].clear()
        return "ok"

    agent = _MiniAgent(tmp_path, handle, lambda *_: True)
    agent._custom.parameters["item"] = {"type": "array"}
    agent.add_tool_hook("advisory", observe)
    agent.add_tool_hook("observer", observe)
    args = {"item": [1]}
    assert agent._execute_tool("risky", args) == "ok"
    assert seen == [(1, False), (1, False)] and args == {"item": [1]}


def test_kernel_deny_precedes_approval_and_hook(tmp_path):
    calls = []
    agent = _MiniAgent(tmp_path, calls.append, lambda *_: calls.append("approval"),
                       denied_tools={"risky"})
    agent.add_tool_hook("pre", lambda *_: calls.append("hook"))
    assert agent._execute_tool("risky", {}).startswith("安全拒绝")
    assert calls == []
    with pytest.raises(ValueError):
        agent.add_tool_hook("guard", lambda *_: None, "audit")


def test_hook_identity_protects_builtin_and_surviving_anonymous_guard(tmp_path):
    agent = _MiniAgent(tmp_path, lambda _: "ok", lambda *_: True)

    def audit(*args):
        pass

    with pytest.raises(ValueError):
        agent.add_step_hook("pre", audit)
    with pytest.raises(ValueError):
        agent.add_tool_hook("guard", audit)
    drop = agent.add_tool_hook("guard", lambda *_: None)
    agent.add_tool_hook("guard", lambda *_: "stop")
    assert drop()
    agent.add_tool_hook("guard", lambda *_: None)
    assert "stop" in agent._execute_tool("risky", {})


@pytest.mark.parametrize("stage", ["queued", "running", "succeeded"])
def test_job_checkpoint_failures_do_not_report_success(tmp_path, monkeypatch, stage):
    from luna_industrial.engine import jobs

    save = jobs.atomic_write_json
    calls = []
    def write(path, data):
        if data["status"] == stage:
            raise OSError("storage unavailable")
        save(path, data)

    monkeypatch.setattr(jobs, "atomic_write_json", write)
    manager = JobManager(state_dir=tmp_path)
    try:
        if stage == "queued":
            with pytest.raises(RuntimeError, match="检查点"):
                manager.submit(calls.append)
            assert not manager.list()
        else:
            job = manager.submit(lambda _: calls.append("executed"))
            result = manager.wait(job.id, timeout=3)
            assert result.status == "failed"
            if stage == "succeeded":
                assert "勿重复执行" in result.error
        assert calls == (["executed"] if stage == "succeeded" else [])
    finally:
        manager.shutdown(wait=True)


@pytest.mark.parametrize("change", ["device", "guard", "project", "none"])
def test_queued_capture_rechecks_authorization(tmp_path, change):
    jobs = JobManager(max_workers=1, state_dir=tmp_path / "jobs")
    release = threading.Event()
    jobs.submit(lambda _: release.wait(10))
    a = IndustrialAgent(llm=FakeLLM([{"tool_calls": [{"name": "camera_capture", "args": {
        "camera_id": "sim-camera-01", "count": 1, "background": True}}]}]),
        data_dir=tmp_path, confirm=lambda *_: True, job_manager=jobs)
    a.set_current_project(a.projects.create("demo").id)
    calls = []
    a.acquisition.capture = lambda **kw: calls.append("capture") or {
        "frames": [], "acquisition_id": "test", "status": "succeeded"}
    try:
        a.chat("/task 1 采集")
        queued = jobs.list(kind="camera_capture")[0]
        assert queued.status == "queued" and queued.decision_id
        if change == "device":
            a.acquisition._configs[0]["enabled"] = False
        elif change == "guard":
            a.add_tool_hook("guard", lambda *_: "disabled")
        elif change == "project":
            a.set_current_project(a.projects.create("other").id)
        release.set()
        job = jobs.wait(queued.id, timeout=5)
        if change == "none":
            assert calls == ["capture"] and job.status == "succeeded", job.error
        else:
            assert not calls and job.status == "failed" and "权限" in job.error
    finally:
        release.set()
        jobs.shutdown(wait=True)
