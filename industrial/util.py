"""应用层通用工具：规范化 JSON、哈希、原子写、深合并/深比较、路径守卫。"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

FAILED_PREFIX = "参数错误: "
FAILED_EXEC = "工具执行异常: "
FAILED_DENY = "安全拒绝: "


class WriteConflict(ValueError):
    """Another writer changed the record or is still committing it."""


def check_revision(expected: int | None, current: int, subject: str) -> None:
    if expected is None:
        return  # Compatibility for callers without an optimistic concurrency token.
    if type(expected) is not int or expected < 0:
        raise ValueError("预期版本必须是非负整数")
    if expected != current:
        raise WriteConflict(f"{subject}已变更，请刷新后重新核对")


@contextmanager
def write_lock(target: Path):
    """Lock a stable sibling: atomic replacement changes the data file's inode."""
    from ..engine.workflow import exclusive_run

    deadline = time.monotonic() + 5
    while True:
        with exclusive_run(target.with_suffix(".lock")) as acquired:
            if acquired:
                yield
                return
        if time.monotonic() >= deadline:
            raise WriteConflict("数据正在更新，请稍后重试")
        time.sleep(0.02)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path: str | os.PathLike[str], text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def atomic_write_json(path: str | os.PathLike[str], data: Any) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))


def read_json(path: str | os.PathLike[str], default: Any = None) -> Any:
    p = Path(path)
    if not p.is_file():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def deep_diff(old: Any, new: Any, prefix: str = "") -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in old:
                changes.append({"path": path, "old": None, "new": new[key], "kind": "added"})
            elif key not in new:
                changes.append({"path": path, "old": old[key], "new": None, "kind": "removed"})
            else:
                changes.extend(deep_diff(old[key], new[key], path))
        return changes
    if isinstance(old, list) and isinstance(new, list):
        if old != new:
            changes.append({"path": prefix, "old": old, "new": new, "kind": "changed"})
        return changes
    if old != new:
        changes.append({"path": prefix, "old": old, "new": new, "kind": "changed"})
    return changes


def resolve_within(root: str | os.PathLike[str], rel: str | os.PathLike[str]) -> Path:
    root_path = Path(root).resolve()
    candidate = (root_path / rel).resolve()
    try:
        candidate.relative_to(root_path)
    except ValueError as exc:
        raise ValueError(f"路径越出工作区: {rel}") from exc
    return candidate


def safe_segment(value: str, name: str = "id") -> str:
    text = str(value or "").strip()
    if not text or text in (".", ".."):
        raise ValueError(f"{name} 非法")
    if any(ch in text for ch in '/\\:*?"<>|') or ".." in text:
        raise ValueError(f"{name} 含非法字符")
    return text
