"""Project-local, append-only sample metadata and content-addressed image bytes."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path

from .project import ProjectStore
from .util import canonical_json, file_sha256, now_iso, read_json, resolve_within, stable_hash


def publish_once(path: Path, data: bytes) -> None:
    """Publish a complete file atomically without replacing an existing record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        name.write_bytes(data)
        try:
            os.link(name, path)
        except FileExistsError:
            pass
    finally:
        name.unlink(missing_ok=True)


@dataclass(frozen=True)
class SampleRecord:
    id: str
    project_id: str
    file: str
    sha256: str
    size: int
    format: str
    created_at: str
    camera_id: str | None = None
    acquisition_id: str | None = None

    def manifest(self) -> dict:
        return {"file": self.file, "size": self.size, "sha256": self.sha256, "sample_id": self.id}


class SampleStore:
    def __init__(self, projects: ProjectStore, project_id: str, user_id: str):
        self.workspace = projects.workspace(project_id, owner=user_id)
        self.root = self.workspace.parent / "samples"
        self.pid = project_id

    def archive(self, file: str, data: bytes, *, camera_id=None, acquisition_id=None) -> SampleRecord:
        from PIL import Image

        digest = hashlib.sha256(data).hexdigest()
        sid = "sample_" + stable_hash([self.pid, file, digest])
        meta = self.root / "records" / f"{sid}.json"
        if not meta.exists():
            try:
                with Image.open(BytesIO(data)) as image:
                    fmt = image.format
                    image.verify()
            except (OSError, SyntaxError, ValueError) as exc:
                raise ValueError(f"无法归档损坏的图片: {file}") from exc
            if fmt not in {"PNG", "JPEG", "BMP", "WEBP"}:
                raise ValueError(f"不支持的图片格式: {file}")
            rec = SampleRecord(sid, self.pid, file, digest, len(data), fmt, now_iso(), camera_id, acquisition_id)
            blob = self.path(rec)
            if not blob.exists():
                publish_once(blob, data)
            elif file_sha256(blob) != digest:
                raise ValueError("样本库内容校验失败")
            publish_once(meta, canonical_json(asdict(rec)).encode())
        stored = self.get(sid)
        if stored.size != len(data) or file_sha256(self.path(stored)) != digest:
            raise ValueError("样本库内容校验失败")
        return stored

    def path(self, rec: SampleRecord) -> Path:
        ext = {"PNG": "png", "JPEG": "jpg", "BMP": "bmp", "WEBP": "webp"}[rec.format]
        return self.root / "blobs" / rec.sha256[:2] / f"{rec.sha256}.{ext}"

    def get(self, sid: str) -> SampleRecord:
        if not re.fullmatch(r"sample_[0-9a-f]{64}", sid):
            raise KeyError(sid)
        raw = read_json(self.root / "records" / f"{sid}.json")
        if not raw:
            raise KeyError(sid)
        try:
            rec = SampleRecord(**raw)
        except TypeError as exc:
            raise ValueError("样本元数据损坏") from exc
        if (rec.project_id != self.pid or rec.id != sid or not isinstance(rec.sha256, str)
                or not re.fullmatch("[0-9a-f]{64}", rec.sha256)
                or "sample_" + stable_hash([self.pid, rec.file, rec.sha256]) != sid):
            raise ValueError("样本元数据校验失败")
        return rec

    def source(self, item: dict) -> Path:
        if not item.get("sample_id"):
            return resolve_within(self.workspace, item["file"])
        rec = self.get(item["sample_id"])
        if rec.file != item["file"] or rec.sha256 != item["sha256"]:
            raise ValueError("运行记录与归档样本不一致")
        return self.path(rec)

    def verify_sources(self, manifest: list[dict], *, workspace: bool = False) -> None:
        """Training uses archived inputs. Live detection also requires the working copy."""
        for item in manifest:
            try:
                source = self.source(item)
                if file_sha256(source) != item["sha256"]:
                    raise ValueError("归档样本内容已变化")
                if workspace and item.get("sample_id"):
                    current = resolve_within(self.workspace, item["file"])
                    if file_sha256(current) != item["sha256"]:
                        raise ValueError(f"输入样本已变化: {item['file']}")
            except (KeyError, OSError, TypeError, AttributeError) as exc:
                raise ValueError("原始样本不可核验") from exc

    def read(self, item: dict) -> bytes:
        data = self.source(item).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("原始样本内容已变化")
        return data
