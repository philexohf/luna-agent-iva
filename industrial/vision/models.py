"""视觉模型注册表：权重哈希、可用性检查。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..util import atomic_write_json, file_sha256, read_json, stable_hash


@dataclass
class VisionModel:
    id: str
    name: str
    framework: str = "builtin"
    version: str = "1.0"
    path: str = ""
    sha256: str = ""
    input_spec: dict[str, Any] = field(default_factory=dict)
    labels: list[str] = field(default_factory=lambda: ["OK", "NG"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VisionModel":
        return cls(
            id=str(data["id"]),
            name=str(data.get("name") or data["id"]),
            framework=str(data.get("framework", "builtin")),
            version=str(data.get("version", "1.0")),
            path=str(data.get("path", "")),
            sha256=str(data.get("sha256", "")),
            input_spec=dict(data.get("input_spec") or {}),
            labels=list(data.get("labels") or ["OK", "NG"]),
        )

    def model_hash(self) -> str:
        if self.path:
            p = Path(self.path)
            if p.is_file():
                return file_sha256(p)
            return self.sha256
        return self.sha256 or stable_hash({
            "id": self.id,
            "name": self.name,
            "framework": self.framework,
            "version": self.version,
        })

    def available(self) -> bool:
        if self.framework == "builtin":
            try:
                import PIL  # noqa: F401
                import numpy  # noqa: F401
            except ImportError:
                return False
            return True
        if self.path:
            p = Path(self.path)
            if not p.is_file():
                return False
            if self.sha256 and file_sha256(p) != self.sha256:
                return False
            return True
        return False


class VisionModelRegistry:
    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir).resolve() if base_dir else None
        self._models: dict[str, VisionModel] = {}
        self._register_defaults()
        if self.base_dir is not None:
            self._load_custom()

    def _register_defaults(self) -> None:
        self.register(VisionModel(
            id="builtin-anomaly-v1",
            name="内置确定性异常检测",
            framework="builtin",
            version="1.0",
            input_spec={"formats": [".png", ".jpg", ".jpeg", ".bmp", ".webp"]},
            labels=["OK", "NG"],
        ))

    def _load_custom(self) -> None:
        if self.base_dir is None:
            return
        data = read_json(self.base_dir / "models" / "models.json", [])
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("id"):
                    model = VisionModel.from_dict(item)
                    if not model.path or not Path(model.path).is_absolute():
                        if model.path:
                            model.path = str((self.base_dir / model.path).resolve())
                    self._models[model.id] = model

    def register(self, model: VisionModel) -> VisionModel:
        if not model.id:
            raise ValueError("参数错误: 模型 id 不能为空")
        self._models[model.id] = model
        return model

    def _custom_file(self) -> Path | None:
        if self.base_dir is None:
            return None
        return self.base_dir / "models" / "models.json"

    def _persist_custom(self) -> None:
        path = self._custom_file()
        if path is None:
            return
        entries: list[dict[str, Any]] = []
        for model in sorted(self._models.values(), key=lambda m: m.id):
            if model.framework == "builtin":
                continue
            data = model.to_dict()
            raw_path = str(model.path or "")
            if raw_path:
                try:
                    p = Path(raw_path).resolve()
                    data["path"] = p.relative_to(self.base_dir.resolve()).as_posix() if self.base_dir else raw_path
                except ValueError:
                    data["path"] = raw_path
            entries.append(data)
        atomic_write_json(path, entries)

    def upsert_model(self, model: VisionModel) -> VisionModel:
        if not model.id:
            raise ValueError("参数错误: 模型 id 不能为空")
        if model.framework == "builtin" and model.id == "builtin-anomaly-v1":
            raise ValueError("参数错误: 内置模型不可覆盖")
        self._models[model.id] = model
        self._persist_custom()
        return model

    def remove_model(self, model_id: str) -> None:
        model = self._models.get(model_id)
        if model is None:
            raise KeyError(f"视觉模型不存在: {model_id}")
        if model.framework == "builtin":
            raise ValueError("参数错误: 内置模型不可删除")
        del self._models[model_id]
        self._persist_custom()

    def get(self, model_id: str) -> VisionModel:
        model = self._models.get(model_id)
        if model is None:
            raise KeyError(f"视觉模型不存在: {model_id}")
        return model

    def list_models(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for model in sorted(self._models.values(), key=lambda m: m.id):
            data = model.to_dict()
            data["available"] = model.available()
            data["model_hash"] = model.model_hash()
            items.append(data)
        return items

    def ids(self) -> list[str]:
        return sorted(self._models)
