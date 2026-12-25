"""统一密钥解析与脱敏：env / 文件 / 内联引用，不把密钥写入配置或日志。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

_REDACTED = "***"


class SecretProvider:
    """解析 secret 引用并支持脱敏。

    引用格式：
      - `env:VAR_NAME`：环境变量
      - `file:/path/to/secret.txt`：文件内容（trim）
      - `secret:KEY`：从配置的 JSON 密钥文件中读取 KEY
      - 其他字符串：按环境变量名解析（兼容旧行为）
    """

    def __init__(
        self,
        *,
        secret_files: Iterable[str | os.PathLike[str]] = (),
        env: dict[str, str] | None = None,
    ):
        self._files = [Path(p) for p in secret_files]
        self._env = dict(env) if env is not None else None
        self._resolved: set[str] = set()

    def _getenv(self, name: str) -> str:
        if self._env is not None:
            return str(self._env.get(name, "") or "")
        return os.environ.get(name, "")

    def _load_json(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def get(self, ref: str) -> str:
        ref = str(ref or "").strip()
        if not ref:
            return ""
        value = ""
        if ref.startswith("env:"):
            value = self._getenv(ref[4:])
        elif ref.startswith("file:"):
            path = Path(ref[5:]).expanduser()
            if path.is_file():
                try:
                    value = path.read_text(encoding="utf-8").strip()
                except OSError:
                    value = ""
        elif ref.startswith("secret:"):
            key = ref[7:]
            for path in self._files:
                data = self._load_json(path)
                candidate = data.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    value = candidate.strip()
                    break
        else:
            value = self._getenv(ref)
        if value:
            self._resolved.add(value)
        return value

    def redact(self, text: Any, extra: Iterable[str] = ()) -> str:
        out = str(text)
        secrets = set(self._resolved) | {str(x) for x in extra if x}
        for secret in sorted(secrets, key=len, reverse=True):
            if len(secret) >= 4:
                out = out.replace(secret, _REDACTED)
        return out

    def redact_obj(self, value: Any, extra: Iterable[str] = ()) -> Any:
        if isinstance(value, str):
            return self.redact(value, extra)
        if isinstance(value, dict):
            return {k: self.redact_obj(v, extra) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact_obj(v, extra) for v in value]
        return value
