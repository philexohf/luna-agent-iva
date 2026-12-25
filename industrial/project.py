"""项目对象与存储：工作区、项目记忆、项目事件 trace。"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .util import (
    atomic_write_json,
    atomic_write_text,
    deep_merge,
    now_iso,
    read_json,
    resolve_within,
    safe_segment,
)

MEMORY_SECTIONS = (
    "项目目标",
    "关键参数（已验证）",
    "已验证结论",
    "未验证推测",
    "失败尝试与原因",
    "未决项",
)

_DEFAULT_MEMORY = (
    "# 项目记忆\n\n"
    + "\n\n".join(f"## {section}\n" for section in MEMORY_SECTIONS)
    + "\n"
)

_SENSITIVE_NAMES = {
    "api_key.json",
    ".env",
    "id_rsa",
    "id_ed25519",
    ".git-credentials",
    "servers.json",
    "secrets.json",
}
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".db", ".sqlite", ".sqlite3")


def _is_sensitive_name(path: Path) -> bool:
    low = path.name.lower()
    if low in _SENSITIVE_NAMES or low.startswith(".") and "key" in low:
        return True
    return low.endswith(_SENSITIVE_SUFFIXES)


@dataclass
class Project:
    id: str
    name: str
    owner: str
    root: str
    spec: dict[str, Any] = field(default_factory=dict)
    status: str = "active"
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Project":
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            owner=str(data.get("owner", "default")),
            root=str(data["root"]),
            spec=dict(data.get("spec") or {}),
            status=str(data.get("status", "active")),
            created_at=str(data.get("created_at", now_iso())),
            updated_at=str(data.get("updated_at", now_iso())),
        )

    def card(self) -> str:
        lines = [
            f"- 项目: {self.name} ({self.id})",
            f"- 工作区: {self.root}",
            f"- 状态: {self.status}",
        ]
        if self.spec:
            lines.append(f"- 需求 spec: {json.dumps(self.spec, ensure_ascii=False)}")
        return "\n".join(lines)


class ProjectStore:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir).resolve()
        self.projects_root = self.base_dir / "projects"
        self.projects_root.mkdir(parents=True, exist_ok=True)

    def _project_dir(self, pid: str) -> Path:
        return self.projects_root / safe_segment(pid, "project_id")

    def _load(self, pid: str) -> Project:
        path = self._project_dir(pid) / "project.json"
        data = read_json(path)
        if not isinstance(data, dict):
            raise KeyError(f"项目不存在: {pid}")
        return Project.from_dict(data)

    def _save(self, project: Project) -> None:
        self._project_dir(project.id).mkdir(parents=True, exist_ok=True)
        atomic_write_json(self._project_dir(project.id) / "project.json", project.to_dict())

    def create(
        self,
        name: str,
        spec: dict[str, Any] | None = None,
        *,
        owner: str = "default",
        pid: str | None = None,
    ) -> Project:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("参数错误: 项目名称不能为空")
        project_id = safe_segment(pid, "project_id") if pid else f"prj_{uuid.uuid4().hex[:12]}"
        pdir = self._project_dir(project_id)
        if (pdir / "project.json").exists():
            raise ValueError(f"参数错误: 项目已存在: {project_id}")
        workspace = pdir / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        for sub in ("sessions", "traces", "runs", "solutions"):
            (pdir / sub).mkdir(parents=True, exist_ok=True)
        project = Project(
            id=project_id,
            name=clean_name,
            owner=str(owner or "default"),
            root=str(workspace),
            spec=dict(spec or {}),
        )
        self._save(project)
        self._ensure_memory(project_id)
        self.trace(project_id, "project.create", clean_name, owner=project.owner)
        return project

    def get(self, pid: str, *, owner: str | None = None) -> Project:
        project = self._load(pid)
        if owner is not None and project.owner != str(owner):
            raise KeyError(f"项目不存在: {pid}")
        return project

    def delete(self, pid: str, *, owner: str | None = None) -> Project:
        project = self.get(pid, owner=owner)
        pdir = self._project_dir(project.id)
        if pdir.exists():
            shutil.rmtree(pdir)
        return project

    def list(self, *, owner: str | None = None) -> list[Project]:
        items: list[Project] = []
        for entry in sorted(self.projects_root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            try:
                project = self._load(entry.name)
            except KeyError:
                continue
            if owner is not None and project.owner != str(owner):
                continue
            items.append(project)
        return items

    def update_spec(
        self,
        pid: str,
        patch: dict[str, Any],
        *,
        owner: str | None = None,
    ) -> Project:
        if not isinstance(patch, dict):
            raise ValueError("参数错误: patch 应为对象")
        project = self.get(pid, owner=owner)
        project.spec = deep_merge(project.spec, patch)
        project.updated_at = now_iso()
        self._save(project)
        self.trace(pid, "project.update", json.dumps(patch, ensure_ascii=False)[:200], owner=project.owner)
        return project

    def memory_path(self, pid: str) -> Path:
        return self._project_dir(pid) / "memory.md"

    def _ensure_memory(self, pid: str) -> None:
        path = self.memory_path(pid)
        if not path.is_file():
            atomic_write_text(path, _DEFAULT_MEMORY)

    def read_memory(self, pid: str, *, owner: str | None = None) -> str:
        self.get(pid, owner=owner)
        self._ensure_memory(pid)
        return self.memory_path(pid).read_text(encoding="utf-8")

    def update_memory(
        self,
        pid: str,
        section: str,
        text: str,
        *,
        owner: str | None = None,
        mode: str = "append",
    ) -> str:
        project = self.get(pid, owner=owner)
        if section not in MEMORY_SECTIONS:
            raise ValueError(f"参数错误: section 必须是 {list(MEMORY_SECTIONS)} 之一")
        if mode not in ("append", "replace"):
            raise ValueError("参数错误: mode 只支持 append / replace")
        content = self.read_memory(pid, owner=project.owner)
        marker = f"## {section}"
        lines = content.splitlines()
        try:
            start = lines.index(marker)
        except ValueError:
            lines.extend(["", marker])
            start = len(lines) - 1
        end = len(lines)
        for i in range(start + 1, len(lines)):
            if lines[i].startswith("## "):
                end = i
                break
        body = [ln for ln in lines[start + 1 : end] if ln.strip()]
        new_text = str(text or "").strip()
        if mode == "append":
            body.append(new_text)
        else:
            body = [new_text]
        outlined = [marker, ""]
        for item in body:
            if item:
                outlined.append(item)
        outlined.append("")
        new_lines = lines[: start] + outlined + lines[end:]
        new_content = "\n".join(new_lines).rstrip() + "\n"
        atomic_write_text(self.memory_path(pid), new_content)
        self.trace(pid, "memory.update", f"{section} via {mode}", owner=project.owner)
        return new_content

    def workspace(self, pid: str, *, owner: str | None = None) -> Path:
        project = self.get(pid, owner=owner)
        path = Path(project.root)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def workspace_file(self, pid: str, rel: str, *, owner: str | None = None) -> Path:
        workspace = self.workspace(pid, owner=owner)
        return resolve_within(workspace, rel)

    def read_workspace_file(self, pid: str, rel: str, *, owner: str | None = None) -> str:
        path = self.workspace_file(pid, rel, owner=owner)
        if _is_sensitive_name(path):
            raise ValueError(f"安全拒绝: 不允许读取凭据或数据库文件: {rel}")
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return path.read_text(encoding="utf-8", errors="replace")

    def list_workspace(self, pid: str, *, owner: str | None = None) -> list[dict[str, Any]]:
        workspace = self.workspace(pid, owner=owner)
        items: list[dict[str, Any]] = []
        for path in sorted(workspace.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(workspace).as_posix()
            items.append({
                "path": rel,
                "size": path.stat().st_size,
                "readable": not _is_sensitive_name(path),
            })
        return items

    def clear_workspace(self, pid: str, *, owner: str | None = None) -> int:
        workspace = self.workspace(pid, owner=owner)
        removed = 0
        for child in list(workspace.iterdir()):
            if child.is_dir() and not child.is_symlink():
                removed += sum(1 for p in child.rglob("*") if p.is_file())
                shutil.rmtree(child)
            else:
                child.unlink()
                removed += 1
        self.trace(pid, "workspace.clear", f"removed {removed} files", owner=owner)
        return removed

    def trace_path(self, pid: str) -> Path:
        return self._project_dir(pid) / "traces" / f"{now_iso()[:10]}.jsonl"

    def trace(
        self,
        pid: str,
        event_type: str,
        summary: str = "",
        detail: dict[str, Any] | None = None,
        *,
        owner: str | None = None,
    ) -> None:
        project = self.get(pid, owner=owner)
        path = self.trace_path(pid)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": now_iso(),
            "type": event_type,
            "summary": summary,
            "detail": detail or {},
            "user_id": project.owner,
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def list_traces(self, pid: str, *, limit: int = 100) -> list[dict[str, Any]]:
        traces_dir = self._project_dir(pid) / "traces"
        if not traces_dir.is_dir():
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(traces_dir.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records[-limit:]
