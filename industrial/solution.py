"""方案对象与版本化存储：draft → previewing → exported → archived。"""

from __future__ import annotations

import uuid
from functools import wraps
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .project import ProjectStore
from .util import (
    atomic_write_json,
    check_revision,
    write_lock,
    deep_diff,
    deep_merge,
    file_sha256,
    now_iso,
    read_json,
    safe_segment,
    stable_hash,
)

ALLOWED_STATUS = ("draft", "previewing", "exported", "archived")
ARTIFACT_KINDS = ("script", "report", "exe")


@dataclass
class Solution:
    id: str
    project_id: str
    name: str
    owner: str
    version: int = 0
    status: str = "draft"
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Solution":
        return cls(
            id=str(data["id"]),
            project_id=str(data["project_id"]),
            name=str(data["name"]),
            owner=str(data.get("owner", "default")),
            version=int(data.get("version", 0)),
            status=str(data.get("status", "draft")),
            created_at=str(data.get("created_at", now_iso())),
            updated_at=str(data.get("updated_at", now_iso())),
        )


@dataclass
class SolutionVersion:
    solution_id: str
    version: int
    spec: dict[str, Any]
    spec_hash: str
    created_by: str
    reason: str
    created_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SolutionVersion":
        return cls(
            solution_id=str(data["solution_id"]),
            version=int(data["version"]),
            spec=dict(data.get("spec") or {}),
            spec_hash=str(data["spec_hash"]),
            created_by=str(data.get("created_by", "default")),
            reason=str(data.get("reason", "")),
            created_at=str(data.get("created_at", now_iso())),
        )


@dataclass
class Artifact:
    id: str
    solution_id: str
    version: int
    kind: str
    path: str
    sha256: str
    size: int
    created_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Artifact":
        return cls(
            id=str(data["id"]),
            solution_id=str(data["solution_id"]),
            version=int(data["version"]),
            kind=str(data["kind"]),
            path=str(data["path"]),
            sha256=str(data["sha256"]),
            size=int(data.get("size", 0)),
            created_at=str(data.get("created_at", now_iso())),
        )


def _serialized_edit(fn):
    @wraps(fn)
    def wrapped(self, sid, *args, **kwargs):
        sdir, _ = self._find_dir(sid, kwargs.get("user_id", "default"))
        with write_lock(sdir / "solution.json"):
            return fn(self, sid, *args, **kwargs)
    return wrapped


class SolutionStore:
    def __init__(self, projects: ProjectStore):
        self.projects = projects

    def _solution_dir(self, project_id: str, sid: str) -> Path:
        return self.projects.base_dir / "projects" / safe_segment(project_id, "project_id") / "solutions" / safe_segment(sid, "solution_id")

    def _find_dir(self, sid: str, user_id: str) -> tuple[Path, dict[str, Any]]:
        for project in self.projects.list(owner=user_id):
            sdir = self._solution_dir(project.id, sid)
            meta = read_json(sdir / "solution.json")
            if isinstance(meta, dict):
                return sdir, meta
        raise KeyError(f"方案不存在: {sid}")

    def _save(self, sdir: Path, solution: Solution) -> None:
        atomic_write_json(sdir / "solution.json", solution.to_dict())

    def _load(self, sid: str, user_id: str) -> tuple[Path, Solution]:
        sdir, meta = self._find_dir(sid, user_id)
        return sdir, Solution.from_dict(meta)

    def _next_version(self, sdir: Path, solution: Solution) -> int:
        versions_dir = sdir / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)
        existing = [int(p.stem[1:]) for p in versions_dir.glob("v*.json") if p.stem[1:].isdigit()]
        return max(existing, default=0) + 1

    def _write_version(
        self,
        sdir: Path,
        sid: str,
        spec: dict[str, Any],
        *,
        user_id: str,
        reason: str,
    ) -> SolutionVersion:
        version = self._next_version(sdir, None)  # type: ignore[arg-type]
        record = SolutionVersion(
            solution_id=sid,
            version=version,
            spec=dict(spec),
            spec_hash=stable_hash(spec),
            created_by=user_id,
            reason=reason,
        )
        atomic_write_json(sdir / "versions" / f"v{version}.json", record.to_dict())
        return record

    def create(
        self,
        project_id: str,
        name: str,
        spec: dict[str, Any] | None = None,
        *,
        user_id: str = "default",
        sid: str | None = None,
    ) -> Solution:
        self.projects.get(project_id, owner=user_id)
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("参数错误: 方案名称不能为空")
        solution_id = safe_segment(sid, "solution_id") if sid else f"sol_{uuid.uuid4().hex[:12]}"
        sdir = self._solution_dir(project_id, solution_id)
        sdir.mkdir(parents=True, exist_ok=True)
        with write_lock(sdir / "solution.json"):
            if (sdir / "solution.json").exists():
                raise ValueError(f"参数错误: 方案已存在: {solution_id}")
            (sdir / "versions").mkdir(parents=True, exist_ok=True)
            solution = Solution(
                id=solution_id,
                project_id=project_id,
                name=clean,
                owner=user_id,
                version=0,
                status="draft",
            )
            first = self._write_version(sdir, solution_id, dict(spec or {}), user_id=user_id, reason="创建草稿")
            solution.version = first.version
            self._save(sdir, solution)
        self.projects.trace(project_id, "solution.create", solution_id, owner=user_id)
        return solution

    def get(self, sid: str, *, user_id: str = "default") -> Solution:
        _, solution = self._load(sid, user_id)
        return solution

    def list(self, project_id: str, *, user_id: str = "default") -> list[Solution]:
        self.projects.get(project_id, owner=user_id)
        root = self.projects.base_dir / "projects" / safe_segment(project_id, "project_id") / "solutions"
        items: list[Solution] = []
        if not root.is_dir():
            return items
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            meta = read_json(entry / "solution.json")
            if isinstance(meta, dict):
                items.append(Solution.from_dict(meta))
        return items

    def list_versions(self, sid: str, *, user_id: str = "default") -> list[SolutionVersion]:
        sdir, _ = self._load(sid, user_id)
        versions_dir = sdir / "versions"
        items: list[SolutionVersion] = []
        if not versions_dir.is_dir():
            return items
        for path in sorted(versions_dir.glob("v*.json"), key=lambda p: int(p.stem[1:]) if p.stem[1:].isdigit() else 0):
            data = read_json(path)
            if isinstance(data, dict):
                items.append(SolutionVersion.from_dict(data))
        return items

    def get_version(self, sid: str, version: int, *, user_id: str = "default") -> SolutionVersion:
        sdir, _ = self._load(sid, user_id)
        data = read_json(sdir / "versions" / f"v{int(version)}.json")
        if not isinstance(data, dict):
            raise KeyError(f"方案版本不存在: {sid} v{version}")
        return SolutionVersion.from_dict(data)

    def current_spec(self, sid: str, *, user_id: str = "default") -> tuple[int, dict[str, Any], str]:
        solution = self.get(sid, user_id=user_id)
        if solution.version <= 0:
            raise KeyError(f"方案没有版本: {sid}")
        ver = self.get_version(sid, solution.version, user_id=user_id)
        return solution.version, ver.spec, ver.spec_hash

    @_serialized_edit
    def apply(
        self,
        sid: str,
        patch: dict[str, Any],
        *,
        reason: str = "",
        user_id: str = "default",
        expected_version: int | None = None,
    ) -> SolutionVersion:
        if not isinstance(patch, dict):
            raise ValueError("参数错误: patch 应为对象")
        sdir, solution = self._load(sid, user_id)
        check_revision(expected_version, solution.version, "方案版本")
        current = self.get_version(sid, solution.version, user_id=user_id)
        spec = deep_merge(current.spec, patch)
        record = self._write_version(sdir, sid, spec, user_id=user_id, reason=reason or "apply patch")
        solution.version = record.version
        if solution.status in ("exported", "archived"):
            solution.status = "draft"
        solution.updated_at = now_iso()
        self._save(sdir, solution)
        self.projects.trace(solution.project_id, "solution.apply", f"{sid} v{record.version}", owner=user_id)
        return record

    def diff(self, sid: str, v1: int, v2: int, *, user_id: str = "default") -> list[dict[str, Any]]:
        old = self.get_version(sid, v1, user_id=user_id)
        new = self.get_version(sid, v2, user_id=user_id)
        return deep_diff(old.spec, new.spec)

    @_serialized_edit
    def rollback(self, sid: str, version: int, *, user_id: str = "default", reason: str = "",
                 expected_version: int | None = None) -> SolutionVersion:
        sdir, solution = self._load(sid, user_id)
        check_revision(expected_version, solution.version, "方案版本")
        target = self.get_version(sid, version, user_id=user_id)
        record = self._write_version(
            sdir, sid, target.spec, user_id=user_id, reason=reason or f"回滚到 v{version}"
        )
        solution.version = record.version
        if solution.status in ("exported", "archived"):
            solution.status = "draft"
        solution.updated_at = now_iso()
        self._save(sdir, solution)
        self.projects.trace(solution.project_id, "solution.rollback", f"{sid} → v{record.version}", owner=user_id)
        return record

    @_serialized_edit
    def set_status(self, sid: str, status: str, *, user_id: str = "default",
                   expected_version: int | None = None) -> Solution:
        if status not in ALLOWED_STATUS:
            raise ValueError(f"参数错误: status 必须是 {ALLOWED_STATUS} 之一")
        sdir, solution = self._load(sid, user_id)
        check_revision(expected_version, solution.version, "方案版本")
        if solution.status == "archived" and status != "draft":
            raise ValueError("参数错误: 已归档方案只能恢复到 draft")
        if status == "exported" and solution.version <= 0:
            raise ValueError("参数错误: 方案没有可导出的版本")
        solution.status = status
        solution.updated_at = now_iso()
        self._save(sdir, solution)
        self.projects.trace(solution.project_id, "solution.status", f"{sid} → {status}", owner=user_id)
        return solution

    def solution_dir(self, sid: str, *, user_id: str = "default") -> Path:
        sdir, _ = self._load(sid, user_id)
        return sdir

    @_serialized_edit
    def record_artifact(
        self,
        sid: str,
        version: int,
        kind: str,
        path: str,
        *,
        user_id: str = "default",
    ) -> Artifact:
        if kind not in ARTIFACT_KINDS:
            raise ValueError(f"参数错误: kind 必须是 {ARTIFACT_KINDS} 之一")
        sdir, solution = self._load(sid, user_id)
        self.get_version(sid, version, user_id=user_id)
        target = Path(path).resolve()
        project_dir = self.projects.base_dir / "projects" / safe_segment(solution.project_id, "project_id")
        try:
            target.relative_to(project_dir / "solutions" / safe_segment(sid, "solution_id"))
        except ValueError as exc:
            raise ValueError("安全拒绝: 制品必须位于方案目录内") from exc
        if not target.is_file():
            raise ValueError(f"参数错误: 制品文件不存在: {path}")
        artifact = Artifact(
            id=f"art_{uuid.uuid4().hex[:12]}",
            solution_id=sid,
            version=int(version),
            kind=kind,
            path=str(target),
            sha256=file_sha256(target),
            size=target.stat().st_size,
        )
        artifacts = read_json(sdir / "artifacts.json", [])
        if not isinstance(artifacts, list):
            artifacts = []
        artifacts.append(artifact.to_dict())
        atomic_write_json(sdir / "artifacts.json", artifacts)
        self.projects.trace(solution.project_id, "solution.artifact", f"{sid} v{version} {kind}", owner=user_id)
        return artifact

    def list_artifacts(self, sid: str, *, user_id: str = "default") -> list[Artifact]:
        sdir, _ = self._load(sid, user_id)
        data = read_json(sdir / "artifacts.json", [])
        if not isinstance(data, list):
            return []
        return [Artifact.from_dict(item) for item in data if isinstance(item, dict)]
