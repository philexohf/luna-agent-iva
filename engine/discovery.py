"""Per-agent, turn-local tool selection. Selection never grants permissions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

from .messages import content_text
from .tools import ApprovalTier, CostHint, CostTier, Tool


@dataclass(frozen=True)
class ToolGroup:
    # Entries ending in "_" are prefixes, all others are exact tool names.
    members: str
    keywords: str

    def includes(self, name: str) -> bool:
        return any(name.startswith(k) if k.endswith("_") else name == k for k in self.members.split())


class ToolDiscovery:
    def __init__(self, groups: dict[str, ToolGroup], allowed: Callable[[], set[str]]):
        self.groups = groups
        self.allowed = allowed
        self.selected: set[str] = set()

    def catalog(self, names: set[str]) -> dict[str, set[str]]:
        groups = {key: {n for n in names if group.includes(n)} for key, group in self.groups.items()}
        groups["other"] = names.difference(*groups.values())
        return {key: members for key, members in groups.items() if members}

    def _match(self, text: str, names: set[str], groups: dict[str, set[str]]) -> set[str]:
        text = text.casefold()
        words = set(re.findall(r"[a-z0-9_]+", text))
        found = {name for name in names if name.casefold() in words}
        for key, spec in self.groups.items():
            if any((term in words if term.isascii() else term in text) for term in spec.keywords.split()):
                found.update(groups.get(key, ()))
        return found

    def begin(self, text: str, history: list[dict]) -> None:
        """Short follow-ups reuse only the previous request's routing cues."""
        self.selected.clear()
        if text.strip().casefold().rstrip("。！.!") in {"继续", "下一步", "执行", "接着做", "继续执行", "continue"}:
            for message in reversed(history):
                if message.get("role") == "assistant":
                    for call in message.get("tool_calls") or []:
                        name = call.get("function", {}).get("name")
                        if isinstance(name, str):
                            self.selected.add(name)
                if message.get("role") == "user":
                    self.include(content_text(message.get("content")))
                    break
        self.include(text)

    def include(self, text: str) -> None:
        names = self.allowed()
        groups = self.catalog(names)
        self.selected.update(groups.get("common", ()))
        self.selected.update(self._match(text, names, groups))

    def discover(self, args: dict) -> str:
        names = self.allowed()
        groups = self.catalog(names)
        query = args.get("query", "").strip()
        if not query:
            return json.dumps({k: sorted(v) for k, v in groups.items()}, ensure_ascii=False)
        if query in names:
            found = {query}
        elif query.casefold() in groups:
            found = groups[query.casefold()]
        else:
            found = self._match(query, names, groups)
        if not found:
            return json.dumps({"matched": [], "groups": list(groups),
                               "hint": "请省略 query 查看当前阶段目录，再按工具名或组名加载。"}, ensure_ascii=False)
        self.selected.update(found)
        return json.dumps({"next_request": sorted(found)}, ensure_ascii=False)

    def tool(self) -> Tool:
        return Tool(
            name="discover_tools",
            description="按需加载当前阶段的工具。留空列目录，传工具名、组名或关键词加载，下一次模型请求生效。不会执行目标工具。",
            parameters={"query": {"type": "string", "optional": True,
                                  "description": "工具名、关键词或组名：" + ", ".join(self.groups)}},
            handler=self.discover, readonly=True, cost_hint=CostHint(CostTier.FREE),
            approval_tier=ApprovalTier.ALLOW,
        )
