"""LLM 运行期设置持久化：provider/model/base_url 与按 provider 存储的 API Key。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..engine.llm import LLMConfig
from .chat import load_api_key
from .util import atomic_write_json, read_json

_SETTINGS_FILE = "llm_settings.json"
_KEYS_FILE = "llm_api_keys.json"


def load_settings(
    data_dir: str | Path,
    *,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base = Path(data_dir).resolve()
    saved = read_json(base / _SETTINGS_FILE, {})
    result = dict(defaults or {})
    if isinstance(saved, dict):
        for key in ("provider", "model", "base_url"):
            if saved.get(key) not in (None, ""):
                result[key] = str(saved[key])
    return result


def save_settings(
    data_dir: str | Path,
    *,
    provider: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    base = Path(data_dir).resolve()
    settings = {
        "provider": str(provider or "").strip(),
        "model": str(model or "").strip(),
        "base_url": str(base_url or "").strip(),
        "updated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
    }
    atomic_write_json(base / _SETTINGS_FILE, settings)
    if api_key is not None and str(api_key).strip():
        keys = read_json(base / _KEYS_FILE, {})
        if not isinstance(keys, dict):
            keys = {}
        keys[settings["provider"]] = str(api_key).strip()
        atomic_write_json(base / _KEYS_FILE, keys)
    return settings


def resolve_api_key(data_dir: str | Path, provider: str) -> str:
    base = Path(data_dir).resolve()
    keys = read_json(base / _KEYS_FILE, {})
    if isinstance(keys, dict):
        saved = keys.get(provider)
        if isinstance(saved, str) and saved.strip():
            return saved.strip()
    try:
        route = LLMConfig(provider=provider).resolve_route()
        env_value = os.environ.get(route.api_key_env, "").strip()
        if env_value:
            return env_value
    except Exception:  # noqa: BLE001
        pass
    try:
        from .chat import LOCAL_KEY_FILE

        if LOCAL_KEY_FILE.is_file():
            data = json.loads(LOCAL_KEY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                key = data.get(provider) or (data.get("keys") or {}).get(provider) or ""
                if isinstance(key, str) and key.strip():
                    return key.strip()
    except Exception:  # noqa: BLE001
        pass
    if provider == "deepseek":
        try:
            return load_api_key(required=False)
        except Exception:  # noqa: BLE001
            return ""
    return ""
