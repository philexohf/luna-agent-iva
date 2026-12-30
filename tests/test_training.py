import json
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from _fakes import FakeLLM
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.training import TrainingService
from luna_industrial.industrial.vision import mobile


@pytest.fixture
def fixture(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    ag = app.state.agent
    p = ag.projects.create("train")
    ws = ag.projects.workspace(p.id)
    rows = []
    for i, split in enumerate(("train", "val", "test")):
        for j, label in enumerate(("OK", "NG")):
            name = f"{split}_{label}.png"
            Image.new("RGB", (48, 48), (i*30, j*90, 100)).save(ws / name)
            rows.append(dict(file=name, split=split, group=str(i), label=label))
    (ws/"data.json").write_text(json.dumps({"name": "trial", "samples": rows}))
    with TestClient(app) as client:
        yield ag, p.id, rows, client
    ag.jobs.shutdown()


def test_snapshot_split_guards(fixture):
    ag, pid, rows, _ = fixture
    service = TrainingService(ag.projects, pid, "default")
    with pytest.raises(ValueError, match="分组"):
        service.create("bad", [dict(rows[0], group="2"), *rows[1:]])
    with pytest.raises(ValueError, match="重复"):
        service.create("bad", rows + rows[:1])
    with pytest.raises(ValueError, match="区域"):
        service.create("bad", [*rows[:-1], dict(rows[-1], roi=[0, 0, 1, 1])])
    with pytest.raises(ValueError, match="均需"):
        service.create("bad", rows[:-1])
    with pytest.raises(ValueError, match="label"):
        service.create("bad", [dict(rows[0], label=0), *rows[1:]])
    with pytest.raises(KeyError):
        TrainingService(ag.projects, pid, "other")
    assert service.create("trial", rows) == service.create("trial", rows[::-1])
    with pytest.raises(ValueError):
        service.from_file("../project.json")
    with pytest.raises(ValueError):
        service.register("../bad")


def test_training_and_scoped_register(fixture, monkeypatch):
    ag, pid, rows, client = fixture
    url = f"/api/projects/{pid}/training"
    for action in ("import", "start", "register"):
        assert client.post(url + "/" + action, json={}).status_code == 400
    ds = client.post(url + "/import", json={"confirm": True, "manifest": "data.json"}).json()["dataset"]
    assert ds["counts"]["train"]["NG"] == 1
    ws = ag.projects.workspace(pid)
    (ws/rows[0]["file"]).unlink()

    def fit(samples, read, progress):
        progress(.5, "train")
        assert all(read(s) for s in samples)
        return b"test-checkpoint", {"selected": "full"}

    monkeypatch.setattr(mobile, "fit", fit)
    job = client.post(url+"/start", json={"confirm": True, "dataset_id": ds["id"]}).json()["job"]
    done = ag.jobs.wait(job["id"], timeout=10)
    assert done.status == "succeeded", done.error
    assert not client.get(url).json()["models"]
    payload = {"confirm": True, "training_id": done.result["id"]}
    mid = client.post(url+"/register", json=payload).json()["model_id"]
    assert client.get(url).json()["models"] == [mid]
    assert mid not in ag.vision.registry.ids()
    other = ag.projects.create("another")
    with pytest.raises(ValueError):
        ag.vision.run(project_id=other.id, model_id=mid, images=["test_OK.png"])
    monkeypatch.setattr(mobile, "load_classifier", lambda *_: lambda *_args: dict(
        verdict="OK", score=.01, defects=[], width=48, height=48))
    rid = ag.vision.run(project_id=pid, model_id=mid, images=["test_OK.png"])
    assert ag.vision.get_run(rid).results[0]["verdict"] == "OK"
    next((ws.parent/"training"/"weights").glob("*.pt")).write_bytes(b"changed")
    assert client.post(url+"/register", json=payload).status_code == 400
    with pytest.raises(ValueError):
        ag.vision.run(project_id=pid, model_id=mid, images=["test_OK.png"])


def test_invalid_manifest_and_tool_approvals(fixture):
    ag, pid, rows, client = fixture
    url = f"/api/projects/{pid}/training"
    for path in (None, "../project.json", "missing.json", "test_OK.png"):
        assert client.post(url+"/import", json={"confirm": True, "manifest": path}).status_code == 400
    service = TrainingService(ag.projects, pid, "default")
    rows[1]["roi"] = [.1, .2, .6, .7]
    ds = service.create("test", rows)
    with pytest.raises(ValueError, match="归属"):
        service.submit(ag.jobs, ds["id"], "foreign")
    tools = {tool.name: tool for tool in ag.tools}
    assert tools["training_list"].readonly
    for name in ("dataset_import", "training_start", "training_register"):
        assert not tools[name].readonly
    history = json.loads(tools["training_list"].handler({"project_id": pid}))
    assert history["dataset"][0]["id"] == ds["id"]
    assert "samples" not in history["dataset"][0]


def test_local_views():
    image = Image.new("RGB", (200, 100))
    assert len(mobile.views(image)) == 6
    assert mobile.views(image, [0, 0, .05, .05])[0].size == (50, 50)


@pytest.mark.parametrize("backend", ["finetune", "detect", "segment"])
def test_backend_contract(fixture, monkeypatch, backend):
    ag, pid, rows, client = fixture
    service = TrainingService(ag.projects, pid, "default")
    if backend != "finetune":
        ds = service.create("missing", rows)
        with pytest.raises(ValueError, match="polygons"):
            service.submit(ag.jobs, ds["id"], "default", backend)
        for row in rows:
            if row["label"] == "NG":
                row["polygons"] = [[[.2, .1], [.8, .1], [.5, .9]]]
    dataset = service.create("version", rows)
    def mock_fit(samples, read, progress, *, epochs, segment=None):
        assert epochs == 2
        assert segment == {"finetune": None, "detect": False, "segment": True}[backend]
        return b"checkpoint", {"selected": backend}
    if backend == "finetune":
        monkeypatch.setattr(mobile, "finetune", mock_fit)
    else:
        import sys
        from types import SimpleNamespace
        import luna_industrial.industrial.vision as vision
        fake = SimpleNamespace(fit=mock_fit)
        monkeypatch.setitem(sys.modules, vision.__name__ + ".spatial", fake)
        monkeypatch.setattr(vision, "spatial", fake, raising=False)
    url = f"/api/projects/{pid}/training/start"
    payload = {"confirm": True, "dataset_id": dataset["id"], "backend": backend}
    for invalid in (False, 0, 101, 1.2):
        assert client.post(url, json=dict(payload, epochs=invalid)).status_code == 400
    assert client.post(url, json=dict(payload, backend="other")).status_code == 400
    job = client.post(url, json=dict(payload, epochs=2)).json()["job"]
    record = ag.jobs.wait(job["id"], timeout=10).result
    assert record["backend"] == backend and record["epochs"] == 2
    model = service.register(record["id"])
    assert model.framework == ("mobile_binary" if backend == "finetune" else "local_yolo")


@pytest.mark.parametrize("polygon", [[[0, 0], [0, .5], [0, .9]], [[1, 2], [0, 0], [1, 0]],
                                      [[True, 0], [0, 1], [0, 0]], [], "bad"])
def test_invalid_regions(fixture, polygon):
    ag, pid, rows, _ = fixture
    rows[1]["polygons"] = [polygon]
    with pytest.raises(ValueError, match="多边形"):
        TrainingService(ag.projects, pid, "default").create("bad", rows)

def test_training_reconnect_and_duplicate_submission(fixture, monkeypatch):
    import threading
    ag, pid, rows, client = fixture
    service = TrainingService(ag.projects, pid, "default")
    dataset = service.create("test", rows)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def train(samples, read, progress):
        calls.append(1)
        entered.set()
        assert release.wait(5)
        return b"candidate", {"selected": "full"}

    monkeypatch.setattr(mobile, "fit", train)
    url = f"/api/projects/{pid}/training"
    data = {"confirm": True, "dataset_id": dataset["id"]}
    job = client.post(url + "/start", json=data).json()["job"]
    try:
        assert entered.wait(3)
        again = client.post(url + "/start", json=data).json()["job"]
        assert job["id"] == again["id"]
        assert [j["id"] for j in client.get(url).json()["active"]] == [job["id"]]
        other = ag.projects.create("other")
        assert not client.get(f"/api/projects/{other.id}/training").json()["active"]
        tool = ag.tool_map["training_list"]
        assert json.loads(tool.handler({"project_id": pid}))["active"][0]["id"] == job["id"]
        cancel = client.post("/api/jobs/" + job["id"] + "/cancel").json()
        assert cancel["cancelled"] and cancel["job"]["cancel_requested"]
        assert not ag.jobs.cancel(job["id"])
    finally:
        release.set()
    assert ag.jobs.wait(job["id"], timeout=5).status == "cancelled"
    assert not client.get(url).json()["active"]
    assert not service.history()["training"] and len(calls) == 1
    retry = service.submit(ag.jobs, dataset["id"], "default")
    assert retry.id != job["id"]
    assert ag.jobs.wait(retry.id, timeout=5).status == "succeeded"


def test_cannot_cancel_during_training_publication(fixture, monkeypatch):
    import threading
    ag, pid, rows, _ = fixture
    service = TrainingService(ag.projects, pid, "default")
    dataset = service.create("test", rows)
    monkeypatch.setattr(mobile, "fit", lambda *args: (b"candidate", {"selected": "full"}))
    entered, release = threading.Event(), threading.Event()
    original = service._save

    def save(kind, record):
        entered.set()
        assert release.wait(5)
        return original(kind, record)

    monkeypatch.setattr(service, "_save", save)
    job = service.submit(ag.jobs, dataset["id"], "default")
    try:
        assert entered.wait(3)
        assert ag.jobs.get(job.id).finalizing
        assert not ag.jobs.cancel(job.id)
    finally:
        release.set()
    finished = ag.jobs.wait(job.id, timeout=5)
    assert finished.status == "succeeded" and not finished.finalizing
    assert service.history()["training"][0]["job_id"] == job.id
