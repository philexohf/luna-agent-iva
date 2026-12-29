"""技能库：可复用的 Markdown SOP 技能卡（内置 + 全局 + 项目级）。

技能回答“按什么流程做”，与 MCP（外部工具接入）、知识库 RAG（事实资料检索）互补。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from .project import ProjectStore
from .util import atomic_write_text, resolve_within, safe_segment

_ALLOWED_SUFFIX = ".md"
_MAX_CHARS = 50_000


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    raw = str(text or "")
    if not raw.startswith("---"):
        return {}, raw
    lines = raw.splitlines()
    end = None
    for i in range(1, min(len(lines), 40)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, raw
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        if key:
            meta[key] = value.strip().strip('"').strip("'")
    body = "\n".join(lines[end + 1 :]).lstrip("\n")
    return meta, body


def _meta_from_text(text: str, filename: str) -> dict[str, str]:
    meta, body = _parse_frontmatter(text)
    name = meta.get("name", "").strip()
    if not name:
        for line in body.splitlines():
            if line.strip().startswith("# "):
                name = line.strip()[2:].strip()
                break
    if not name:
        name = Path(filename).stem
    description = meta.get("description", "").strip()
    if not description:
        for line in body.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and stripped != "---":
                description = stripped[:120]
                break
    return {"name": name, "description": description, "body": body}


class SkillStore:
    def __init__(
        self,
        projects: ProjectStore,
        *,
        data_dir: str | Path,
        builtin_dir: str | Path | None = None,
    ):
        self.projects = projects
        self.base_dir = Path(data_dir).resolve()
        self.builtin_dir = (
            Path(builtin_dir).resolve()
            if builtin_dir is not None
            else Path(__file__).resolve().parent / "prompts" / "skills"
        )
        self._lock = threading.RLock()

    # ---------- 目录 ----------

    def global_dir(self, *, create: bool = True) -> Path:
        path = self.base_dir / "skills"
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def project_dir(self, project_id: str, *, owner: str | None = None, create: bool = True) -> Path:
        self.projects.get(project_id, owner=owner)
        path = self.base_dir / "projects" / safe_segment(project_id, "project_id") / "skills"
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def _scope_dir(self, scope: str, project_id: str | None, user_id: str | None, *, create: bool = True) -> Path:
        if scope == "builtin":
            return self.builtin_dir
        if scope == "global":
            return self.global_dir(create=create)
        if scope == "project":
            if not project_id:
                raise ValueError("参数错误: 项目级技能需要 project_id")
            return self.project_dir(project_id, owner=user_id, create=create)
        raise ValueError("参数错误: scope 只支持 builtin / global / project")

    @staticmethod
    def _safe_stem(name: str) -> str:
        raw = str(name or "").strip()
        if raw.lower().endswith(_ALLOWED_SUFFIX):
            raw = raw[: -len(_ALLOWED_SUFFIX)]
        clean = safe_segment(raw, "技能名称")
        if len(clean) > 80:
            raise ValueError("参数错误: 技能名称过长")
        return clean

    def _file_for(self, scope: str, name: str, project_id: str | None, user_id: str | None) -> Path:
        directory = self._scope_dir(scope, project_id, user_id)
        filename = self._safe_stem(name) + _ALLOWED_SUFFIX
        return resolve_within(directory, filename)

    def _entry(self, scope: str, path: Path) -> dict[str, Any]:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            st = path.stat()
        except OSError:
            text = ""
            st = None
        meta = _meta_from_text(text, path.name)
        return {
            "name": meta["name"],
            "description": meta["description"],
            "scope": scope,
            "file": path.name,
            "size": st.st_size if st else 0,
            "modified": str(int(st.st_mtime)) if st else "",
            "readonly": scope == "builtin",
        }

    def _scan(self, scope: str, project_id: str | None, user_id: str | None) -> list[dict[str, Any]]:
        directory = self._scope_dir(scope, project_id, user_id, create=False)
        if not directory.is_dir():
            return []
        items = [self._entry(scope, p) for p in sorted(directory.glob(f"*{_ALLOWED_SUFFIX}")) if p.is_file()]
        return items

    def list_skills(
        self,
        project_id: str | None = None,
        *,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        items.extend(self._scan("builtin", None, user_id))
        items.extend(self._scan("global", None, user_id))
        if project_id:
            items.extend(self._scan("project", project_id, user_id))
        return items

    def summary(self, project_id: str | None = None, *, user_id: str | None = None) -> dict[str, Any]:
        builtin = self._scan("builtin", None, user_id)
        global_items = self._scan("global", None, user_id)
        project_items = self._scan("project", project_id, user_id) if project_id else []
        return {
            "project_id": project_id,
            "builtin_count": len(builtin),
            "global_count": len(global_items),
            "project_count": len(project_items),
            "skills": builtin + global_items + project_items,
        }

    def read_skill(
        self,
        name: str,
        *,
        scope: str | None = None,
        project_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        raw = str(name or "").strip()
        if not raw:
            raise ValueError("参数错误: 缺少技能名称")
        scopes = [scope] if scope else (["project", "global", "builtin"] if project_id else ["global", "builtin"])
        for sc in scopes:
            if not sc:
                continue
            try:
                candidate = self._file_for(sc, raw, project_id, user_id)
            except ValueError:
                continue
            if candidate.is_file():
                return self._read_path(candidate, sc)
            try:
                directory = self._scope_dir(sc, project_id, user_id)
            except (ValueError, KeyError):
                continue
            for path in sorted(directory.glob(f"*{_ALLOWED_SUFFIX}")):
                if not path.is_file():
                    continue
                if _meta_from_text(path.read_text(encoding="utf-8", errors="replace"), path.name)["name"] == raw:
                    return self._read_path(path, sc)
        raise ValueError(f"技能不存在: {raw}")

    @staticmethod
    def _read_path(path: Path, scope: str) -> dict[str, Any]:
        text = path.read_text(encoding="utf-8", errors="replace")
        meta = _meta_from_text(text, path.name)
        return {
            "name": meta["name"],
            "description": meta["description"],
            "scope": scope,
            "file": path.name,
            "content": text,
            "readonly": scope == "builtin",
        }

    def save_skill(
        self,
        name: str,
        content: str,
        *,
        description: str = "",
        scope: str = "project",
        project_id: str | None = None,
        user_id: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        if scope == "builtin":
            raise ValueError("不允许修改内置技能")
        if scope not in ("global", "project"):
            raise ValueError("参数错误: scope 只支持 global / project")
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("参数错误: 技能名称不能为空")
        text = str(content or "")
        if not text.strip():
            raise ValueError("参数错误: 技能内容不能为空")
        if len(text) > _MAX_CHARS:
            raise ValueError(f"参数错误: 技能内容超出上限（{_MAX_CHARS} 字符）")
        if not _parse_frontmatter(text)[0]:
            desc = str(description or "").replace("\n", " ").strip()
            text = f"---\nname: {clean_name}\ndescription: {desc}\n---\n\n{text.lstrip()}"
        target = self._file_for(scope, clean_name, project_id, user_id)
        with self._lock:
            if target.exists() and not overwrite:
                raise ValueError(f"技能已存在: {clean_name}（如需覆盖请传 overwrite=true）")
            atomic_write_text(target, text)
        meta = _meta_from_text(text, target.name)
        if scope == "project" and project_id:
            self.projects.trace(
                project_id,
                "skill.save",
                clean_name,
                {"scope": scope, "file": target.name, "overwrite": overwrite},
                owner=user_id,
            )
        return {
            "ok": True,
            "name": meta["name"],
            "description": meta["description"],
            "scope": scope,
            "file": target.name,
            "size": len(text),
        }

    def delete_skill(
        self,
        name: str,
        *,
        scope: str = "project",
        project_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        if scope == "builtin":
            raise ValueError("不允许删除内置技能")
        if scope not in ("global", "project"):
            raise ValueError("参数错误: scope 只支持 global / project")
        target = self._file_for(scope, name, project_id, user_id)
        with self._lock:
            if not target.is_file():
                raise ValueError(f"技能不存在: {name}")
            target.unlink()
        if scope == "project" and project_id:
            self.projects.trace(project_id, "skill.delete", name, {"scope": scope}, owner=user_id)
        return {"ok": True, "name": name, "scope": scope}

    def catalog(self, *, project_id: str | None = None, user_id: str | None = None, limit: int = 24) -> str:
        items = self.list_skills(project_id, user_id=user_id)[: max(1, int(limit))]
        if not items:
            return ""
        lines = [
            "## 可用技能（Skills）",
            "技能是“怎么做”的流程规范；遇到匹配任务时先调用 skill_read 读取对应技能正文并严格按其步骤执行。",
        ]
        scope_label = {"builtin": "内置", "global": "全局", "project": "项目"}
        for item in items:
            desc = f"：{item['description']}" if item.get("description") else ""
            lines.append(f"- [{scope_label.get(item['scope'], item['scope'])}] {item['name']}{desc}")
        return "\n".join(lines)
