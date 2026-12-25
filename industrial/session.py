"""项目会话存储：保存 / 加载 / 导出 / 自动存档。"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from .project import ProjectStore
from .util import atomic_write_json, atomic_write_text, now_iso, read_json, safe_segment

MAX_SESSIONS_PER_PROJECT = 20


class SessionStore:
    def __init__(self, projects: ProjectStore):
        self.projects = projects

    def _dir(self, project_id: str, user_id: str) -> Path:
        self.projects.get(project_id, owner=user_id)
        path = self.projects.base_dir / "projects" / safe_segment(project_id, "project_id") / "sessions"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def autosave(self, project_id: str, messages: list[dict[str, Any]], *, user_id: str = "default") -> None:
        path = self._dir(project_id, user_id) / "_autosave.json"
        atomic_write_json(path, {
            "id": "_autosave",
            "project_id": project_id,
            "owner": user_id,
            "updated_at": now_iso(),
            "messages": messages,
        })

    def load_autosave(self, project_id: str, *, user_id: str = "default") -> list[dict[str, Any]]:
        data = read_json(self._dir(project_id, user_id) / "_autosave.json")
        if not isinstance(data, dict):
            return []
        return list(data.get("messages") or [])

    def save(
        self,
        project_id: str,
        name: str = "",
        *,
        messages: list[dict[str, Any]],
        user_id: str = "default",
        sid: str | None = None,
    ) -> dict[str, Any]:
        sdir = self._dir(project_id, user_id)
        session_id = safe_segment(sid, "session_id") if sid else f"ses_{uuid.uuid4().hex[:10]}"
        record = {
            "id": session_id,
            "project_id": project_id,
            "owner": user_id,
            "name": str(name or "").strip() or session_id,
            "updated_at": now_iso(),
            "messages": messages,
        }
        atomic_write_json(sdir / f"{session_id}.json", record)
        self._trim(sdir)
        return record

    def _trim(self, sdir: Path) -> None:
        named = [p for p in sdir.glob("ses_*.json") if p.is_file()]
        if len(named) <= MAX_SESSIONS_PER_PROJECT:
            return
        named.sort(key=lambda p: p.stat().st_mtime)
        for path in named[: len(named) - MAX_SESSIONS_PER_PROJECT]:
            try:
                path.unlink()
            except OSError:
                pass

    def list(self, project_id: str, *, user_id: str = "default") -> list[dict[str, Any]]:
        sdir = self._dir(project_id, user_id)
        items: list[dict[str, Any]] = []
        for path in sorted(sdir.glob("ses_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = read_json(path)
            if not isinstance(data, dict):
                continue
            items.append({
                "id": data.get("id", path.stem),
                "name": data.get("name", path.stem),
                "updated_at": data.get("updated_at", ""),
                "message_count": len(data.get("messages") or []),
            })
        return items

    def load(self, project_id: str, session_id: str, *, user_id: str = "default") -> dict[str, Any]:
        sdir = self._dir(project_id, user_id)
        if session_id == "_autosave":
            data = read_json(sdir / "_autosave.json")
        else:
            data = read_json(sdir / f"{safe_segment(session_id, 'session_id')}.json")
        if not isinstance(data, dict):
            raise KeyError(f"会话不存在: {session_id}")
        if str(data.get("owner", user_id)) != str(user_id):
            raise KeyError(f"会话不存在: {session_id}")
        return data

    def delete(self, project_id: str, session_id: str, *, user_id: str = "default") -> None:
        sdir = self._dir(project_id, user_id)
        path = sdir / f"{safe_segment(session_id, 'session_id')}.json"
        if not path.is_file():
            raise KeyError(f"会话不存在: {session_id}")
        path.unlink()

    def export_markdown(self, project_id: str, session_id: str, *, user_id: str = "default") -> str:
        data = self.load(project_id, session_id, user_id=user_id)
        lines = [f"# 会话 {data.get('name', session_id)}", ""]
        for msg in data.get("messages") or []:
            role = msg.get("role", "?")
            content = msg.get("content")
            if not isinstance(content, str):
                content = "" if content is None else str(content)
            if role in ("user", "assistant"):
                lines.extend([f"## {role}", "", content.strip(), ""])
        return "\n".join(lines).rstrip() + "\n"

    def write_export(self, project_id: str, session_id: str, path: str | Path, *, user_id: str = "default") -> Path:
        target = Path(path)
        atomic_write_text(target, self.export_markdown(project_id, session_id, user_id=user_id))
        return target
