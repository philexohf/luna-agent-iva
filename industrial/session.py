"""项目会话存储：保存 / 加载 / 导出 / 自动存档。"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from .project import ProjectStore
from .session_search import SessionIndex
from .util import atomic_write_json, atomic_write_text, now_iso, read_json, safe_segment, write_lock

MAX_SESSIONS_PER_PROJECT = 20


class SessionStore:
    def __init__(self, projects: ProjectStore):
        self.projects = projects
        self._lock = threading.RLock()
        self._index: SessionIndex | None = None
        self.max_sessions = int(os.getenv("LUNA_MAX_SESSIONS_PER_PROJECT") or MAX_SESSIONS_PER_PROJECT)
        if self.max_sessions < 1:
            raise ValueError("LUNA_MAX_SESSIONS_PER_PROJECT 必须是正整数")

    def _sync(self, folder, pid, uid):
        if self._index is None or self._index.scope != (pid, uid):
            if self._index is not None:
                self._index.db.close()
            self._index = SessionIndex((pid, uid))
        self._index.sync(folder)
        return self._index

    def search(self, project_id, query, *, user_id="default", limit=10):
        folder = self._dir(project_id, user_id)
        with self._lock, write_lock(folder / "history"):
            return self._sync(folder, project_id, user_id).search(query, limit)

    def read_message(self, project_id, sid, number, *, user_id="default", offset=0):
        folder = self._dir(project_id, user_id)
        with self._lock, write_lock(folder / "history"):
            return self._sync(folder, project_id, user_id).read(sid, number, offset)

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
        with self._lock, write_lock(sdir / "history"):
            atomic_write_json(sdir / f"{session_id}.json", record)
            if self._index and self._index.scope == (project_id, user_id):
                self._index.drop(session_id)
            self._trim(sdir)
        return record

    def _trim(self, sdir: Path) -> None:
        named = [p for p in sdir.glob("ses_*.json") if p.is_file()]
        if len(named) <= self.max_sessions:
            return
        named.sort(key=lambda p: p.stat().st_mtime)
        for path in named[: len(named) - self.max_sessions]:
            try:
                path.unlink()
                if self._index and self._index.scope[0] == sdir.parent.name:
                    self._index.drop(path.stem)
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
        with self._lock, write_lock(sdir / "history"):
            if not path.is_file():
                raise KeyError(f"会话不存在: {session_id}")
            path.unlink()
            if self._index and self._index.scope == (project_id, user_id):
                self._index.drop(session_id)

    def export_markdown(
        self, project_id: str, session_id: str, *, user_id: str = "default", base_url: str = ""
    ) -> str:
        data = self.load(project_id, session_id, user_id=user_id)
        messages = list(data.get("messages") or [])
        lines = [
            f"# 会话：{data.get('name', session_id)}",
            "",
            f"- 项目：{data.get('project_id', project_id)}",
            f"- 导出时间：{now_iso()}",
            f"- 消息数：{len(messages)}",
            "",
            "---",
            "",
        ]
        tool_names: dict[str, str] = {}
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            content = msg.get("content")
            if role == "system":
                continue
            if role == "user":
                text = _content_text(content)
                lines.extend(["## 用户", "", text or "（空）", "", "---", ""])
            elif role == "assistant":
                text = _content_text(content)
                reasoning = str(msg.get("reasoning_content") or "").strip()
                tool_calls = [tc for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict)]
                if not (text or reasoning or tool_calls):
                    continue
                lines.extend(["## 助手", ""])
                if reasoning:
                    lines.extend(["### 思考过程", "", _quote(reasoning), ""])
                if text:
                    lines.extend([text, ""])
                for tc in tool_calls:
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    tname = str(fn.get("name") or tc.get("name") or "tool")
                    tc_id = str(tc.get("id") or "")
                    if tc_id:
                        tool_names[tc_id] = tname
                    raw = fn.get("arguments") or tc.get("arguments") or "{}"
                    if isinstance(raw, str):
                        try:
                            args_text = json.dumps(json.loads(raw), ensure_ascii=False, indent=2)
                        except Exception:  # noqa: BLE001 - 非法 JSON 原样保留
                            args_text = raw
                    else:
                        args_text = json.dumps(raw, ensure_ascii=False, indent=2)
                    lines.extend([
                        f"### 工具调用 `{tname}`",
                        "",
                        _code_block(_clip(args_text, 4000), "json"),
                        "",
                    ])
                lines.extend(["---", ""])
            elif role == "tool":
                result = _content_text(content)
                tname = tool_names.get(str(msg.get("tool_call_id") or ""), "工具")
                lines.extend([
                    f"### 工具结果 `{tname}`",
                    "",
                    _code_block(_clip(result or "（空）", 8000), "text"),
                    "",
                    "---",
                    "",
                ])
        text = "\n".join(lines).rstrip() + "\n"
        if base_url:
            base = base_url.rstrip("/")
            text = re.sub(r"\]\((/api/[^)\s]+)\)", lambda m: f"]({base}{m.group(1)})", text)
        return text

    def write_export(
        self, project_id: str, session_id: str, path: str | Path, *, user_id: str = "default", base_url: str = ""
    ) -> Path:
        target = Path(path)
        atomic_write_text(
            target, self.export_markdown(project_id, session_id, user_id=user_id, base_url=base_url)
        )
        return target


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                if part.strip():
                    parts.append(part.strip())
                continue
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "")
            if ptype == "text":
                value = str(part.get("text") or "").strip()
                if value:
                    parts.append(value)
            elif ptype in ("image_url", "input_image"):
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, dict) else image
                url = str(url or "")
                if url.startswith(("/api/", "http://", "https://")):
                    parts.append(f"![图片]({url})")
                else:
                    parts.append("_[图片：base64 数据已省略]_")
            elif ptype:
                parts.append(f"_[{ptype}]_")
        return "\n\n".join(parts).strip()
    return str(content).strip()


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line.strip() else ">" for line in text.splitlines())


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n…（已截断，原文共 {len(text)} 字符）"


def _code_block(text: str, lang: str) -> str:
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{lang}\n{text}\n{fence}"
