"""On-demand, read-only agent information. Domain adapters supply the content."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Callable, Iterable, Mapping

from .tools import ApprovalTier, CostHint, CostTier, Tool


def read_sections(sections: Mapping[str, Callable[[], object]], names: Iterable[str] | None = None) -> dict:
    """Collect independent observations without forwarding raw provider exceptions."""
    result = {"observed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for name in sections if names is None else names:
        try:
            result[name] = sections[name]()
        except Exception:
            result[name] = {"state": "unknown", "reason": "读取失败"}
    return result


def system_tools(overview: Callable[[], str], sections: Mapping[str, Callable[[], object]]) -> list[Tool]:
    """Read only requested sections. Never forward raw provider exceptions to the model."""
    def describe(_args):
        try:
            return overview() or "系统架构文档不可用，请勿推测。"
        except (OSError, UnicodeError):
            return "系统架构文档不可用，请勿推测。"

    def status(args):
        section = args.get("section", "all")
        if not isinstance(section, str) or (section != "all" and section not in sections):
            return json.dumps({"error": "未知状态分区", "sections": list(sections)}, ensure_ascii=False)
        result = read_sections(sections, None if section == "all" else [section])
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))

    free = CostHint(CostTier.FREE, note="只读本地信息")
    return [
        Tool(name="system_overview", description="按需读取本系统架构、模块职责、调用关系和能力边界，不含实时状态。",
             parameters={}, handler=describe, readonly=True, cost_hint=free, approval_tier=ApprovalTier.ALLOW),
        Tool(name="system_status", description="读取当前会话可见的运行状态。按需选择分区，默认全部。不主动探测外部服务。",
             parameters={"section": {"type": "string", "enum": ["all", *sections], "optional": True,
                                     "description": "状态分区，省略返回全部"}},
             handler=status, readonly=True, cost_hint=free, approval_tier=ApprovalTier.ALLOW),
    ]
