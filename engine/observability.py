"""可观测性上下文：跨线程/调用链传递 trace_id，用于审计与日志关联。"""

from __future__ import annotations

import contextvars
import uuid
from contextlib import contextmanager
from typing import Iterator

_TRACE_ID: contextvars.ContextVar[str] = contextvars.ContextVar("luna_trace_id", default="")


def new_trace_id(prefix: str = "tr") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def get_trace_id() -> str:
    return _TRACE_ID.get() or ""


def set_trace_id(trace_id: str) -> contextvars.Token:
    return _TRACE_ID.set(str(trace_id or ""))


def reset_trace_id(token: contextvars.Token) -> None:
    _TRACE_ID.reset(token)


@contextmanager
def trace_context(trace_id: str | None = None) -> Iterator[str]:
    tid = trace_id or new_trace_id()
    token = set_trace_id(tid)
    try:
        yield tid
    finally:
        reset_trace_id(token)
