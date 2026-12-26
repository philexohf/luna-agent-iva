"""多模态：模型能力判定、图片上传接口、历史图片裁剪与非法输入校验。"""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from luna_industrial.engine.llm import model_supports_images
from luna_industrial.industrial.server import build_app

from _fakes import FakeLLM


def _png_data_url() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 130, 140)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_model_supports_images_rules(monkeypatch):
    assert model_supports_images("deepseek-v4.1") is True
    assert model_supports_images("deepseek-v4.1-flash") is True
    assert model_supports_images("deepseek-v4-flash-vision-exp") is True
    assert model_supports_images("gpt-4o") is True
    assert model_supports_images("qwen2.5-vl-72b") is True
    assert model_supports_images("claude-3-7-sonnet") is True
    assert model_supports_images("deepseek-chat") is False
    assert model_supports_images("deepseek-v4-pro") is False
    assert model_supports_images("deepseek-flash") is True
    monkeypatch.setenv("LUNA_VISION_MODELS", "my-custom-multimodal-model,special-omni")
    assert model_supports_images("my-custom-multimodal-model-v2") is True
    assert model_supports_images("special-omni") is True


def _multimodal_llm(script):
    llm = FakeLLM(script)
    llm.config = SimpleNamespace(
        resolve_route=lambda: SimpleNamespace(context_tokens=128_000, model="deepseek-v4.1"),
        effective_model=lambda: "deepseek-v4.1",
    )
    return llm


def test_info_reports_model_and_multimodal(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=_multimodal_llm([]))
    client = TestClient(app)
    info = client.get("/api/info").json()
    assert info["model"] == "deepseek-v4.1"
    assert info["multimodal"] is True


def test_chat_accepts_valid_image_and_forwards_image_part(tmp_path):
    llm = _multimodal_llm(["我看到了一张图片"])
    app = build_app(data_dir=tmp_path / "data", llm=llm)
    client = TestClient(app)
    url = _png_data_url()
    with client.stream("POST", "/api/chat", json={"message": "这张图有什么缺陷？", "images": [url]}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "我看到了一张图片" in body
    assert llm.calls, "FakeLLM 未被调用"
    messages = llm.calls[0]["messages"]
    user_msgs = [m for m in messages if m.get("role") == "user"]
    assert user_msgs
    content = user_msgs[-1]["content"]
    assert isinstance(content, list)
    assert any(part.get("type") == "image_url" and part["image_url"]["url"] == url for part in content)
    assert any(part.get("type") == "text" and "缺陷" in part.get("text", "") for part in content)


def test_chat_rejects_invalid_image_and_non_multimodal_model(tmp_path):
    app = build_app(data_dir=tmp_path / "data", llm=_multimodal_llm([]))
    client = TestClient(app)
    r = client.post("/api/chat", json={"message": "x", "images": ["data:image/png;base64,not-valid!!!"]})
    assert r.status_code == 400 and "无效图片" in r.json()["error"]
    r = client.post("/api/chat", json={"message": "x", "images": [_png_data_url()] * 9})
    assert r.status_code == 400 and "最多" in r.json()["error"]
    r = client.post("/api/chat", json={"message": "", "images": []})
    assert r.status_code == 400

    # 非多模态模型拒绝图片
    app2 = build_app(data_dir=tmp_path / "data2", llm=FakeLLM([]))
    client2 = TestClient(app2)
    r = client2.post("/api/chat", json={"message": "看图", "images": [_png_data_url()]})
    assert r.status_code == 400 and "不支持图片" in r.json()["error"]
