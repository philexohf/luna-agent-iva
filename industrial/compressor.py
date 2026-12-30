"""项目事实摘要压缩器：区分已验证事实与未验证推测。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..engine.messages import content_text

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "compressor.md"

_FALLBACK_TEMPLATE = """### 项目目标
{goal}

### 当前方案（solution_id / version / spec_hash）
未提供

### 已验证事实（来自执行记录，标注 run_id）
未提供

### 未验证推测（每条强制标注 [未验证]）
[未验证] 摘要生成不可用，以下为原始对话摘录：{excerpt}

### 失败尝试与原因
未提供

### 未决项
未提供"""


class IndustrialCompressor:
    """兼容 engine.AgentCore 的 duck-typed 压缩器：summarize(to_summarize, prior_summary=...)."""

    def __init__(self, llm: Any = None, *, chat_fn: Callable[..., str] | None = None):
        self.llm = llm
        self._chat_fn = chat_fn

    def _prompt(self) -> str:
        try:
            return _PROMPT_PATH.read_text(encoding="utf-8")
        except OSError:
            return "请把工业视觉检测对话压缩为项目事实摘要，区分已验证事实与未验证推测。"

    def _call_llm(self, text: str, prior: str) -> str:
        system = self._prompt()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"先前摘要：\n{prior or '无'}\n\n待压缩内容：\n{text}"},
        ]
        if self._chat_fn is not None:
            return str(self._chat_fn(messages) or "").strip()
        if hasattr(self.llm, "summarize_local"):
            return self.llm.summarize_local(messages)
        if self.llm is not None and hasattr(self.llm, "chat"):
            return str(self.llm.chat(messages) or "").strip()
        return ""

    def summarize(self, to_summarize: Any, prior_summary: str = "") -> str:
        if isinstance(to_summarize, list):
            # Never send image bytes, private reasoning or full tool arguments to the summarizer.
            lines = []
            for msg in to_summarize:
                if not isinstance(msg, dict):
                    continue
                body = content_text(msg.get("content"))
                if len(body) > 3000:
                    body = body[:2200] + "…[已截断]…" + body[-700:]
                lines.append(f"{msg.get('role', '')}: {body}")
            text = "\n".join(lines)
            if len(text) > 24000:
                text = text[:6000] + "\n[中段省略]\n" + text[-17500:]
        else:
            text = str(to_summarize or "")
        if not text.strip():
            return prior_summary or ""
        try:
            summary = self._call_llm(text, prior_summary)
        except Exception:  # noqa: BLE001 - 摘要失败必须可降级
            summary = ""
        if not summary:
            excerpt = " ".join(text.split())[:600]
            goal = "见原始对话"
            summary = _FALLBACK_TEMPLATE.format(goal=goal, excerpt=excerpt)
        return self._ensure_sections(summary)

    @staticmethod
    def _ensure_sections(summary: str) -> str:
        required = (
            "项目目标",
            "当前方案（solution_id / version / spec_hash）",
            "已验证事实（来自执行记录，标注 run_id）",
            "未验证推测（每条强制标注 [未验证]）",
            "失败尝试与原因",
            "未决项",
        )
        out = summary.rstrip()
        for section in required:
            if f"### {section}" not in out:
                filler = "[未验证] 未提供" if section.startswith("未验证推测") else "未提供"
                out += f"\n\n### {section}\n{filler}"
        return out + "\n"
