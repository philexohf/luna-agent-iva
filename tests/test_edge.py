import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from luna_industrial.engine.edge import Admission, EdgeLLM, configured_client
from luna_industrial.engine.llm import LLMClient, LLMConfig
from luna_industrial.industrial.chat import build_session
from luna_industrial.industrial.compressor import IndustrialCompressor
from luna_industrial.industrial.server import build_app


URL = "http://127.0.0.1:12345/v1"


def client(mode="hybrid"):
    return EdgeLLM(LLMConfig(api_key="primary-placeholder"), mode=mode, url=URL,
                   model="demo", slots=Admission(2), timeout=2)


def fake_stream(request):
    args = json.loads(request.content)
    answer = args["messages"][-1]["content"]
    chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
              {"choices": [{"index": 0, "delta": {"content": answer}}]},
              {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}]
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                          text="".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n")


def mock_local(llm, handler):
    llm.local.close()
    llm.local = OpenAI(api_key="local", base_url=URL, max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_default_and_explicit_mode(monkeypatch):
    monkeypatch.delenv("LUNA_EDGE_MODE", raising=False)
    assert type(configured_client(LLMConfig())) is LLMClient
    monkeypatch.setenv("LUNA_EDGE_MODEL", "demo")
    monkeypatch.setenv("LUNA_EDGE_MODE", "hybrid")
    monkeypatch.delenv("LUNA_EDGE_URL", raising=False)
    with pytest.raises(ValueError):
        configured_client(LLMConfig())
    monkeypatch.setenv("LUNA_EDGE_URL", URL)
    monkeypatch.setenv("LUNA_EDGE_MODE", "typo")
    with pytest.raises(ValueError):
        configured_client(LLMConfig())


@pytest.mark.parametrize("url", ["https://example.com/v1", "http://127.0.0.1:9000@invalid/v1",
                                 "http://localhost:9999/v1", "http://127.0.0.1:8000/v1?token=x"])
def test_reject_unsafe_local_url(url):
    with pytest.raises(ValueError):
        EdgeLLM(LLMConfig(), mode="local", url=url, model="test")


def test_hybrid_separates_usage_and_metrics(tmp_path, monkeypatch):
    llm = client()
    messages = [{"role": "user", "content": "private-example"}]
    primary_calls = []

    def primary(self, messages, **kwargs):
        primary_calls.append(messages)
        return iter([])

    monkeypatch.setattr(LLMClient, "chat_stream", primary)
    mock_local(llm, fake_stream)
    assert llm.chat(messages) == ""
    assert IndustrialCompressor(llm)._call_llm("private-example", "").endswith("private-example")
    assert llm._text(messages, local_only=True) == "private-example"
    assert llm.last_usage.provider == "edge"
    assert llm.last_usage.total_tokens == 5
    assert len(primary_calls) == 1
    with TestClient(build_app(data_dir=tmp_path, llm=llm)) as app:
        report = app.get("/api/edge/metrics").json()
        assert [x["route"] for x in report["requests"]] == ["deepseek", "edge", "edge"]
        assert "private-example" not in json.dumps(report)


def test_parallel_tool_isolated_and_ordered(tmp_path):
    llm = client()
    barrier = threading.Barrier(2)

    def handler(request):
        args = json.loads(request.content)
        assert len(args["messages"]) == 2 and "tools" not in args
        assert args["model"] == "demo"
        barrier.wait(timeout=1)
        return fake_stream(request)

    mock_local(llm, handler)
    session = build_session(data_dir=tmp_path, llm=llm)
    tool = session.agent.tool_map["parallel_review"]
    assert tool.readonly and tool.effective_approval_tier().value == "ask"
    results = json.loads(tool.handler({"tasks": ["A", "B"]}))["results"]
    assert [r["text"] for r in results] == ["A", "B"]
    assert llm.last_usage is None and llm.slots.active == 0
    assert len(llm.metrics()) == 2


def test_local_failure_never_falls_back(monkeypatch):
    llm = client("local")
    monkeypatch.setattr(LLMClient, "_ensure_client", lambda self: pytest.fail("cloud request"))
    mock_local(llm, lambda request: httpx.Response(503))
    assert llm.delegate(["private"]) == [{"status": "error"}]
    assert llm.metrics()[0]["status"] == "error"
    assert llm.slots.active == 0
    assert llm.delegate(["private"], cancelled=lambda: True) == [{"status": "cancelled"}]
    with pytest.raises(ValueError):
        llm.delegate(["x"]*9)


def test_queue_timeout_and_cancel_release():
    slots = Admission(1)
    stop = threading.Event()
    with slots.slot(False, time.monotonic()+1, stop):
        with pytest.raises(TimeoutError):
            with slots.slot(True, time.monotonic()+.01, stop):
                pytest.fail("capacity exceeded")
        stop.set()
        with pytest.raises(TimeoutError):
            with slots.slot(False, time.monotonic()+1, stop):
                pytest.fail("cancelled")
    assert not slots.active and not any(slots.queues)


def test_local_chat_and_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("LUNA_EDGE_MODE", "local")
    monkeypatch.setenv("LUNA_EDGE_MODEL", "demo")
    monkeypatch.setenv("LUNA_EDGE_URL", URL)
    monkeypatch.delenv("LUNA_EDGE_TOOLS", raising=False)
    session = build_session(data_dir=tmp_path)
    calls = []

    def record(request):
        calls.append(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer local"
        return fake_stream(request)

    mock_local(session.llm, record)
    session.llm.update_config(provider="deepseek", api_key="primary-placeholder")
    assert session.agent._current_model_name() == "demo"
    session.agent.chat("demo")
    assert len(calls) == 1 and "tools" not in calls[0]
    assert calls[0]["model"] == "demo" and session.llm._client is None
    with TestClient(build_app(data_dir=tmp_path, llm=session.llm)) as app:
        assert app.get("/api/settings").json()["edge_mode"] == "local"
        assert app.get("/api/info").json()["model"] == "demo"


def test_close_and_transport_timeout():
    llm = client("local")
    mock_local(llm, fake_stream)
    stream = llm.chat_stream([{"role": "user", "content": "example"}])
    next(stream)
    stream.close()
    assert llm.slots.active == 0
    assert llm.metrics()[-1]["status"] == "cancelled"

    def timeout(request):
        raise httpx.ReadTimeout("test", request=request)

    mock_local(llm, timeout)
    assert llm.delegate(["x"]) == [{"status": "timeout"}]
    assert llm.slots.active == 0


def test_joint_review_uses_parallel_local_workers_without_history(tmp_path, monkeypatch):
    from PIL import Image

    llm = client()
    monkeypatch.setattr(LLMClient, "_ensure_client", lambda self: pytest.fail("unexpected cloud request"))
    barrier = threading.Barrier(2)
    prompts = []

    def handler(request):
        args = json.loads(request.content)
        assert len(args["messages"]) == 2 and "tools" not in args
        prompts.append(args["messages"][-1]["content"])
        barrier.wait(timeout=3)
        return fake_stream(request)

    mock_local(llm, handler)
    app = build_app(data_dir=tmp_path, llm=llm)
    ag = app.state.agent
    project = ag.projects.create("private-project")
    files = ["private-ok.png", "private-ng.png"]
    for file, label, level in zip(files, ("OK", "NG"), (120, 45)):
        Image.new("RGB", (48, 48), (level,) * 3).save(ag.projects.workspace(project.id) / file)
        ag.feedback.add_regression(project.id, sample=file, expected_verdict=label)
    model = "builtin-anomaly-v1"
    sol = ag.solutions.create(project.id, "private-solution", {"model": {"id": model}})
    ag.vision.run(project_id=project.id, solution_id=sol.id, model_id=model, images=files)
    with TestClient(app) as api:
        url = f"/api/solutions/{sol.id}"
        data = api.get(url + "/experiments").json()
        assert data["local_review"]
        response = api.post(url + "/joint-review", json={
            "confirm": True, "evidence_id": data["review"]["evidence_id"], "use_model": True})
        job = ag.jobs.wait(response.json()["job"]["id"], timeout=12)
        assert job.status == "succeeded", job.error
        assert len(set(prompts)) == 4 and all("private-" not in text for text in prompts)
        assert all(role["status"] == "ok" for role in job.result["roles"])
        assert api.get(url + "/experiments").json()["joint_review"]["id"] == job.id
        assert len(llm.metrics()) == 4 and all(row["route"] == "edge" for row in llm.metrics())
        assert llm.slots.active == 0
    ag.jobs.shutdown()


@pytest.mark.parametrize("failure", [False, True])
def test_review_primary_request_is_bounded_and_isolated(monkeypatch, failure):
    from luna_industrial.industrial import review_routing

    requests, usage = [], []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(503) if failure else fake_stream(request)

    from types import SimpleNamespace

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(review_routing, "httpx", SimpleNamespace(
        Client=lambda **kw: httpx.Client(transport=transport, **kw)))
    llm = LLMClient(LLMConfig(api_key="fake", model="demo", base_url="https://example.invalid/v1",
                              extra={"tools": ["private"], "max_tokens": 9999}))
    llm.usage_callback = usage.append
    assert review_routing.primary_review(llm, llm.config, {}, lambda: True)["status"] == "cancelled"
    assert not usage and not requests
    result = review_routing.primary_review(llm, llm.config, {"fn": 1}, lambda: False)
    assert result["status"] == ("error" if failure else "ok")
    assert len(requests) == 1 and requests[0]["max_tokens"] == 1024
    assert len(requests[0]["messages"]) == 2 and "tools" not in requests[0]
    assert json.loads(requests[0]["messages"][1]["content"]) == {"fn": 1}
    assert llm.last_usage is None and len(usage) == 1 and usage[0].request_type == "review"


def test_auto_review_avoids_unnecessary_model_calls():
    from luna_industrial.industrial.review_routing import prepare

    llm = client()
    review = dict(evidence_id="test", request_budget=8, allow_primary=True, ok=1, ng=1,
                  unique_images=2, errors=[{}], gate={"candidate": {"fn": 1, "fp": 0}})
    assert prepare(review, llm)[0]["local_calls"] == 4
    for patch in (dict(errors=[]), dict(unique_images=1), dict(ng=0, unique_images=1),
                  dict(request_budget=0), dict(gate={"candidate": None})):
        route, primary = prepare({**review, **patch}, llm)
        assert primary is None and route["local_calls"] == route["primary_calls"] == 0
    llm.local.close()


def test_worker_reasoning_opt_in_and_truncated_output(monkeypatch):
    monkeypatch.setenv("LUNA_EDGE_WORKER_REASONING", "none")
    llm = client("local")
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return fake_stream(request)
        chunk = {"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": "length"}]}
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    mock_local(llm, handler)
    assert llm.summarize_local([{"role": "user", "content": "summary"}]) == "summary"
    assert "reasoning_effort" not in requests[0]
    assert llm.delegate(["check"]) == [{"status": "error"}]
    assert requests[1]["reasoning_effort"] == "none"
    assert llm.metrics()[-1]["status"] == "truncated"
    assert llm.slots.active == 0
