"""存储后端抽象协议 — 定义 MemoryStore 和 SessionManager 的接口契约。

当前实现：FileBackend（磁盘文件读写）。
将来可替换为 PostgresBackend / RedisBackend 等，调用方只依赖 ABC 接口。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class MemoryHit:
    topic: str
    content: str
    score: int = 0


class MemoryBackend(ABC):
    """记忆存储后端抽象。

    实现由装配层提供（引擎只定义契约，不含任何领域语义）。
    """

    @abstractmethod
    def save(self, topic: str, content: str, append: bool = True) -> str: ...

    @abstractmethod
    def search(self, query: str) -> list[MemoryHit]: ...

    @abstractmethod
    def topics(self) -> list[str]: ...

    @abstractmethod
    def delete(self, topic: str) -> bool: ...

    @abstractmethod
    def set_namespace(self, namespace: str) -> None: ...


class SessionBackend(ABC):
    """会话存储后端抽象。

    实现由装配层提供（引擎只定义契约，不含任何领域语义）。

    `profile` 是**中性的会话分组维度**（旧版叫 `style`，即"样式"——
    领域语义不应进引擎契约，故改名）。`mode` 同理：原默认值 `"default"` 已改为
    `"default"`，具体取值由装配层定义。
    """

    @abstractmethod
    def save(self, messages: list[dict[str, Any]], profile: str, phase: str, title: str,
             compaction: dict[str, Any] | None = None) -> str: ...

    @abstractmethod
    def load(self, session_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def list_sessions(self, profile: str | None = None) -> list[dict[str, Any]]: ...

    @abstractmethod
    def delete(self, session_id: str) -> bool: ...

    @abstractmethod
    def load_autosave(self, profile: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def save_autosave(self, messages: list[dict[str, Any]], profile: str, phase: str, title: str,
                      compaction: dict[str, Any] | None = None,
                      mode: str = "default") -> str: ...

    @abstractmethod
    def clear_autosave(self, profile: str | None = None) -> None: ...

    @abstractmethod
    def export_markdown(self, session_id: str) -> str | None: ...
