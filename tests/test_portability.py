"""Deployment options and dataset profiles work without local models or private data."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest
from PIL import Image

from luna_industrial.industrial.vision.runtime import checkpoint_path, training_device


def test_training_device(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: False, device_count=lambda: 2)
    torch = SimpleNamespace(cuda=cuda)
    monkeypatch.delenv("LUNA_TRAIN_DEVICE", raising=False)
    assert training_device(torch) == "cpu"
    cuda.is_available = lambda: True
    assert training_device(torch) == "cuda"
    for device in ("cpu", "cuda", "cuda:1"):
        monkeypatch.setenv("LUNA_TRAIN_DEVICE", device)
        assert training_device(torch) == device
    for device in ("cuda:2", "other"):
        monkeypatch.setenv("LUNA_TRAIN_DEVICE", device)
        with pytest.raises(ValueError):
            training_device(torch)


def test_checkpoint_directory(monkeypatch, tmp_path):
    torch = SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: str(tmp_path)))
    name = "net-" + hashlib.sha256(b"demo").hexdigest()[:8] + ".pth"
    weights = SimpleNamespace(url="https://example.invalid/" + name)
    monkeypatch.delenv("LUNA_CHECKPOINT_DIR", raising=False)
    cached = tmp_path / "checkpoints" / name
    cached.parent.mkdir()
    cached.write_bytes(b"demo")
    assert checkpoint_path(torch, weights) == cached
    monkeypatch.setenv("LUNA_CHECKPOINT_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        checkpoint_path(torch, weights)
    path = tmp_path / name
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        checkpoint_path(torch, weights)
    path.write_bytes(b"demo")
    assert checkpoint_path(torch, weights) == path


def test_custom_dataset_profile(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from dataset_profile import archives, load_profile, pairs
    from vision_review import audit

    monkeypatch.delenv("LUNA_DATASET_PROFILE", raising=False)
    with pytest.raises(ValueError, match="dataset.json"):
        load_profile(tmp_path)
    cfg = dict(archives="*.zip", image_dir="raw", annotation_dir="labels",
               annotators=["first", "second"], tasks=["edge"], aliases={"line": "edge"},
               allow_empty=True)
    local = tmp_path / "custom.local.json"
    local.write_text(json.dumps(cfg), encoding="utf8")
    monkeypatch.setenv("LUNA_DATASET_PROFILE", str(local))
    img = BytesIO()
    Image.new("RGB", (8, 8)).save(img, "PNG")
    obj = dict(valid=True, attribute="line", pointList=[dict(x=x, y=y) for x, y in [(1, 1), (1, 3), (3, 3)]])
    with zipfile.ZipFile(tmp_path / "one.zip", "w") as archive:
        archive.writestr("prefix/raw/unit one/a.png", img.getvalue())
        for who, items in zip(cfg["annotators"], ([obj], [])):
            doc = dict(width=8, height=8, valid=True, step_1=dict(result=items))
            archive.writestr(f"prefix/labels/{who}/unit one/a.png.json", json.dumps(doc))
    profile = load_profile(tmp_path)
    archive, = archives(tmp_path, profile)
    row, = pairs(archive, profile)
    assert row[1] == "unit one"
    assert not list(pairs(archive, dict(profile, allow_empty=False)))
    queue, _ = audit(tmp_path, tmp_path / "out")
    assert [(r["task"], r["state"]) for r in queue] == [("edge", "A")]
    with pytest.raises(ValueError):
        archives(tmp_path, dict(profile, archives="../*.zip"))
    monkeypatch.delenv("LUNA_DATASET_PROFILE")
    local.rename(tmp_path / "dataset.json")
    assert load_profile(tmp_path) == profile
    (tmp_path / "dataset.json").write_text(json.dumps(dict(cfg, annotators=["single"])), encoding="utf8")
    with pytest.raises(ValueError, match="two"):
        load_profile(tmp_path)


def test_basic_cli_without_engine_dependencies(tmp_path):
    import subprocess
    import sys

    cli = Path(__file__).resolve().parents[1] / "cli.py"
    result = subprocess.run([sys.executable, "-S", str(cli), "projects", "--data-dir", str(tmp_path)],
                            capture_output=True, check=True, timeout=15)
    assert json.loads(result.stdout) == {"projects": []}


def test_serve_uses_web_approval_broker(tmp_path, monkeypatch):
    import uvicorn
    from luna_industrial.industrial.cli import main
    from luna_industrial.industrial import server
    from _fakes import FakeLLM

    build = server.build_app
    launched = []
    monkeypatch.setattr(server, "build_app", lambda **kw: build(llm=FakeLLM([]), **kw))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: launched.append(app))
    assert main(["serve", "--data-dir", str(tmp_path)]) == 0
    assert len(launched) == 1
    launched[0].state.agent.jobs.shutdown()
