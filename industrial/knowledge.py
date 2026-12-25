"""工业知识库服务：全局规范 + 项目文档，双路检索复用 engine.rag.KnowledgeBase。

默认仅使用 BM25（零模型依赖，离线可用）；设置环境变量 `LUNA_RAG_MODEL`
（例如 `BAAI/bge-small-zh-v1.5` 且本地有权重）可启用向量召回 + RRF 融合。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from ..engine.rag import KnowledgeBase, iter_rag_docs
from .project import ProjectStore
from .util import atomic_write_text, now_iso, resolve_within, safe_segment

_MAX_DOC_CHARS = 1_000_000
_ALLOWED_SUFFIX = (".md", ".txt")


class KnowledgeService:
    def __init__(
        self,
        projects: ProjectStore,
        *,
        data_dir: str | Path,
        model_name: str | None = None,
        top_k: int = 4,
        chunk_max: int = 1200,
        chunk_overlap: int = 100,
    ):
        self.projects = projects
        self.base_dir = Path(data_dir).resolve()
        self.model_name = os.environ.get("LUNA_RAG_MODEL", "") if model_name is None else model_name
        self.top_k = max(1, int(top_k))
        self.chunk_max = max(200, int(chunk_max))
        self.chunk_overlap = max(0, int(chunk_overlap))
        self._kbs: dict[str, tuple[tuple[Any, ...], KnowledgeBase]] = {}
        self._lock = threading.Lock()

    # ---------- 目录与索引 ----------

    def global_dir(self) -> Path:
        path = self.base_dir / "RAG"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def project_dir(self, project_id: str, *, owner: str | None = None) -> Path:
        self.projects.get(project_id, owner=owner)
        path = (
            self.base_dir
            / "projects"
            / safe_segment(project_id, "project_id")
            / "knowledge"
        )
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _scope_key(self, scope: str, project_id: str | None) -> str:
        return f"project:{project_id}" if scope == "project" else "global"

    def _scope_dir(self, scope: str, project_id: str | None, owner: str | None) -> Path:
        if scope == "global":
            return self.global_dir()
        if not project_id:
            raise ValueError("参数错误: 项目级知识库需要 project_id")
        return self.project_dir(project_id, owner=owner)

    @staticmethod
    def _signature(directory: Path) -> tuple[Any, ...]:
        items: list[tuple[str, int, int]] = []
        for rel in iter_rag_docs(str(directory)):
            path = directory / rel
            try:
                st = path.stat()
            except OSError:
                continue
            items.append((rel, st.st_mtime_ns, st.st_size))
        return tuple(items)

    def _build_kb(self, scope: str, project_id: str | None, owner: str | None) -> tuple[KnowledgeBase, tuple[Any, ...]]:
        directory = self._scope_dir(scope, project_id, owner)
        sig = self._signature(directory)
        key = self._scope_key(scope, project_id)
        with self._lock:
            cached = self._kbs.get(key)
            if cached is not None and cached[0] == sig:
                return cached[1], sig
            if scope == "global":
                kb = KnowledgeBase(
                    project_root=str(self.base_dir),
                    rag_dir="RAG",
                    model_name=self.model_name,
                    top_k=self.top_k,
                    chunk_max=self.chunk_max,
                    chunk_overlap=self.chunk_overlap,
                    cache_dir="rag_index",
                    index_max_sections=500,
                )
            else:
                pdir = self.base_dir / "projects" / safe_segment(str(project_id), "project_id")
                kb = KnowledgeBase(
                    project_root=str(pdir),
                    rag_dir="knowledge",
                    model_name=self.model_name,
                    top_k=self.top_k,
                    chunk_max=self.chunk_max,
                    chunk_overlap=self.chunk_overlap,
                    cache_dir="knowledge_index",
                    index_max_sections=500,
                )
            kb.load(rebuild=True)
            self._kbs[key] = (sig, kb)
            return kb, sig

    def invalidate(self, scope: str | None = None, project_id: str | None = None) -> None:
        with self._lock:
            if scope is None:
                self._kbs.clear()
            else:
                self._kbs.pop(self._scope_key(scope, project_id), None)

    # ---------- 文档管理 ----------

    def _safe_doc_name(self, name: str) -> str:
        raw = str(name or "").strip().replace("\\", "/")
        if not raw:
            raise ValueError("参数错误: 文档名称不能为空")
        parts = [p for p in raw.split("/") if p not in ("", ".")]
        if not parts or any(p == ".." for p in parts):
            raise ValueError(f"参数错误: 文档名称非法: {name}")
        for p in parts:
            safe_segment(p, "文档名称")
        last = parts[-1]
        if not last.lower().endswith(_ALLOWED_SUFFIX):
            parts[-1] = last + ".md"
        return "/".join(parts)

    def list_documents(
        self,
        project_id: str | None = None,
        *,
        user_id: str | None = None,
        include_global: bool = True,
    ) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        scopes: list[tuple[str, Path]] = []
        if include_global:
            scopes.append(("global", self.global_dir()))
        if project_id:
            scopes.append(("project", self.project_dir(project_id, owner=user_id)))
        for scope, directory in scopes:
            for rel in iter_rag_docs(str(directory)):
                path = directory / rel
                try:
                    st = path.stat()
                except OSError:
                    continue
                docs.append({
                    "scope": scope,
                    "project_id": project_id if scope == "project" else None,
                    "name": rel,
                    "size": st.st_size,
                    "modified": str(int(st.st_mtime)),
                })
        return docs

    def add_document(
        self,
        name: str,
        content: str,
        *,
        scope: str = "project",
        project_id: str | None = None,
        user_id: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        if scope not in ("project", "global"):
            raise ValueError("参数错误: scope 只支持 project / global")
        text = str(content or "")
        if not text.strip():
            raise ValueError("参数错误: 文档内容不能为空")
        if len(text) > _MAX_DOC_CHARS:
            raise ValueError(f"参数错误: 文档超过大小上限 {_MAX_DOC_CHARS} 字符")
        directory = self._scope_dir(scope, project_id, user_id)
        rel = self._safe_doc_name(name)
        target = resolve_within(directory, rel)
        if target.exists() and not overwrite:
            raise ValueError(f"参数错误: 文档已存在: {rel}（如需覆盖请传 overwrite=true）")
        atomic_write_text(target, text)
        self.invalidate(scope, project_id)
        if scope == "project" and project_id:
            self.projects.trace(
                project_id,
                "knowledge.add",
                rel,
                {"scope": scope, "size": len(text), "overwrite": overwrite},
                owner=user_id,
            )
        kb, _ = self._build_kb(scope, project_id, user_id)
        return {
            "ok": True,
            "scope": scope,
            "project_id": project_id if scope == "project" else None,
            "name": rel,
            "size": len(text),
            "chunks": len(kb.chunks),
        }

    def delete_document(
        self,
        name: str,
        *,
        scope: str = "project",
        project_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        if scope not in ("project", "global"):
            raise ValueError("参数错误: scope 只支持 project / global")
        directory = self._scope_dir(scope, project_id, user_id)
        rel = self._safe_doc_name(name)
        target = resolve_within(directory, rel)
        if not target.is_file():
            raise ValueError(f"参数错误: 文档不存在: {rel}")
        target.unlink()
        parent = target.parent
        root = directory.resolve()
        while parent != root and parent.is_dir():
            try:
                if any(parent.iterdir()):
                    break
                parent.rmdir()
                parent = parent.parent
            except OSError:
                break
        self.invalidate(scope, project_id)
        if scope == "project" and project_id:
            self.projects.trace(project_id, "knowledge.delete", rel, {"scope": scope}, owner=user_id)
        return {"ok": True, "scope": scope, "name": rel}

    # ---------- 检索 ----------

    def search(
        self,
        query: str,
        *,
        project_id: str | None = None,
        user_id: str | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        q = str(query or "").strip()
        if not q:
            raise ValueError("参数错误: query 不能为空")
        k = max(1, min(20, int(top_k or self.top_k)))
        targets: list[tuple[str, str | None]] = [("global", None)]
        if project_id:
            targets.append(("project", project_id))
        hits: list[dict[str, Any]] = []
        for scope, pid in targets:
            directory = self._scope_dir(scope, pid, user_id)
            if not iter_rag_docs(str(directory)):
                continue
            kb, _ = self._build_kb(scope, pid, user_id)
            for hit in kb.search(q, top_k=k):
                # 引擎 RRF 会给零命中 chunk 也分配名次分；这里过滤掉真正无相关性的结果
                if float(hit.bm25) <= 0 and float(hit.vector) <= 0:
                    continue
                hits.append({
                    "scope": scope,
                    "project_id": pid,
                    "section": hit.section,
                    "text": hit.text,
                    "score": round(float(hit.score), 6),
                    "bm25": round(float(hit.bm25), 6),
                    "vector": round(float(hit.vector), 6),
                })
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:k]

    def summary(self, project_id: str | None = None, *, user_id: str | None = None) -> dict[str, Any]:
        docs = self.list_documents(project_id, user_id=user_id)
        return {
            "global_docs": sum(1 for d in docs if d["scope"] == "global"),
            "project_docs": sum(1 for d in docs if d["scope"] == "project"),
            "model": self.model_name or "bm25-only",
            "documents": docs,
        }
