"""模型管理（注册/上传/持久化）与 LLM 设置热切换测试。"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from fastapi.testclient import TestClient

from luna_industrial.engine.llm import LLMClient, LLMConfig
from luna_industrial.industrial.llm_settings import load_settings, resolve_api_key, save_settings
from luna_industrial.industrial.server import build_app
from luna_industrial.industrial.vision.models import VisionModel, VisionModelRegistry

from _fakes import FakeLLM


def test_model_registry_upsert_persist_and_remove(tmp_path):
    base = tmp_path / "data"
    weights = base / "models" / "my-yolo" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"fake-weights")
    reg = VisionModelRegistry(base)
    model = VisionModel(
        id="my-yolo", name="自定义 YOLO", framework="ultralytics",
        path=str(weights), sha256="x" * 64, labels=["a", "b"],
        input_spec={"conf": 0.25},
    )
    reg.upsert_model(model)
    assert (base / "models" / "models.json").is_file()
    reg2 = VisionModelRegistry(base)
    loaded = reg2.get("my-yolo")
    assert loaded.name == "自定义 YOLO" and loaded.framework == "ultralytics"
    assert Path(loaded.path) == weights.resolve()
    assert loaded.labels == ["a", "b"]
    reg2.remove_model("my-yolo")
    assert all(m["id"] != "my-yolo" for m in VisionModelRegistry(base).list_models())
    try:
        reg2.remove_model("builtin-anomaly-v1")
        assert False
    except ValueError:
        pass


def test_models_api_upload_register_delete(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=FakeLLM([]))
    client = TestClient(app)
    raw = b"dummy-model-bytes-123"
    r = client.post("/api/models", json={
        "id": "my-onnx",
        "name": "My ONNX",
        "framework": "onnx",
        "filename": "model.onnx",
        "content_base64": base64.b64encode(raw).decode("ascii"),
        "labels": "OK,NG",
        "input_spec": {"imgsz": 640},
    })
    assert r.status_code == 200, r.text
    m = r.json()["model"]
    assert m["id"] == "my-onnx" and m["available"] is True and m["labels"] == ["OK", "NG"]
    assert Path(m["path"]).is_file()
    listing = client.get("/api/models").json()["models"]
    assert any(x["id"] == "my-onnx" for x in listing)
    info = client.get("/api/info").json()
    assert any(x["id"] == "my-onnx" for x in info["models"])
    # 已有路径注册
    r = client.post("/api/models", json={
        "id": "by-path", "name": "By Path", "framework": "ultralytics",
        "path": "models/my-onnx/model.onnx", "labels": ["x"],
    })
    assert r.status_code == 200, r.text
    assert r.json()["model"]["input_spec"]["conf"] == 0.25
    # 数据目录内绝对路径可用，目录外绝对路径拒绝
    inside = (tmp_path / "data" / "models" / "my-onnx" / "model.onnx").resolve()
    r = client.post("/api/models", json={
        "id": "by-abs-path", "name": "By Abs Path", "framework": "onnx",
        "path": str(inside), "labels": ["x"],
    })
    assert r.status_code == 200, r.text
    outside = tmp_path / "outside.onnx"
    outside.write_bytes(b"outside")
    r = client.post("/api/models", json={
        "id": "outside", "name": "Outside", "framework": "onnx",
        "path": str(outside.resolve()), "labels": ["x"],
    })
    assert r.status_code == 400 and "数据目录" in r.json()["detail"]
    assert client.delete("/api/models/by-abs-path").status_code == 200
    assert client.delete("/api/models/my-onnx").status_code == 200
    assert client.delete("/api/models/builtin-anomaly-v1").status_code == 400
    assert client.delete("/api/models/nope").status_code == 404


def test_llm_settings_files_and_env_fallback(tmp_path, monkeypatch):
    base = tmp_path / "data"
    save_settings(base, provider="deepseek", model="deepseek-v4.1", base_url="https://x/v1", api_key="sk-secret")
    loaded = load_settings(base)
    assert loaded["provider"] == "deepseek" and loaded["model"] == "deepseek-v4.1"
    assert resolve_api_key(base, "deepseek") == "sk-secret"
    # 其他 provider 无保存 key 时回退环境变量
    monkeypatch.setenv("DASHSCOPE_API_KEY", "env-qwen-key")
    assert resolve_api_key(base, "qwen") == "env-qwen-key"


def test_settings_api_hot_update(tmp_path):
    data_dir = tmp_path / "data"
    llm = LLMClient(LLMConfig(provider="deepseek", model="deepseek-chat", api_key="dummy"))
    app = build_app(data_dir=data_dir, llm=llm)
    client = TestClient(app)
    s = client.get("/api/settings").json()
    assert s["provider"] == "deepseek" and s["model"] == "deepseek-chat"
    assert any(p["id"] == "deepseek" for p in s["providers"])
    deepseek_models = {m["id"] for m in next(p for p in s["providers"] if p["id"] == "deepseek")["models"]}
    assert {"deepseek-flash", "deepseek-v4-pro"} <= deepseek_models

    r = client.post("/api/settings", json={
        "provider": "deepseek", "model": "deepseek-v4.1", "api_key": "sk-test-secret",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "deepseek-v4.1" and body["multimodal"] is True and body["has_api_key"] is True
    assert "sk-test-secret" not in r.text
    assert client.get("/api/info").json()["model"] == "deepseek-v4.1"
    assert client.get("/api/info").json()["multimodal"] is True
    info = client.get("/api/settings").json()
    assert info["model"] == "deepseek-v4.1" and info["has_api_key"] is True
    # 持久化检查：key 在独立文件且不在 settings.json
    assert json.loads((data_dir / "llm_settings.json").read_text(encoding="utf-8"))["model"] == "deepseek-v4.1"
    assert "sk-test-secret" not in (data_dir / "llm_settings.json").read_text(encoding="utf-8")
    assert resolve_api_key(data_dir, "deepseek") == "sk-test-secret"

    # 切换 provider 到 qwen
    r = client.post("/api/settings", json={"provider": "qwen", "model": "qwen-plus", "api_key": "qwen-key"})
    assert r.status_code == 200, r.text
    assert r.json()["provider"] == "qwen" and r.json()["model"] == "qwen-plus"
    assert llm.config.provider == "qwen" and llm.config.effective_model() == "qwen-plus"
    assert llm.config.api_key == "qwen-key"
    assert resolve_api_key(data_dir, "deepseek") == "sk-test-secret"
