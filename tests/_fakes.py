"""测试用脚本化 LLM 与 SSE 断言辅助。"""

from __future__ import annotations

import json
from types import SimpleNamespace


class _Delta:
    def __init__(self, content=None, tool_calls=None, reasoning=None):
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = reasoning
        self.reasoning = None


class _Choice:
    def __init__(self, delta, finish_reason):
        self.delta = delta
        self.finish_reason = finish_reason


class _Chunk:
    def __init__(self, delta, finish_reason=None, usage=None):
        self.choices = [_Choice(delta, finish_reason)]
        self.usage = usage


class _Function:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, index, tc_id, name, arguments):
        self.index = index
        self.id = tc_id
        self.function = _Function(name, arguments)


class FakeLLM:
    def __init__(self, script=None):
        self.script = list(script or [])
        self.calls = []
        self.usage_callback = None
        self.last_usage = None
        self.config = SimpleNamespace(
            resolve_route=lambda: SimpleNamespace(context_tokens=128_000, model="fake-model"),
            effective_model=lambda: "fake-model",
        )

    def chat_stream(self, messages, tools=None, model=None):
        self.calls.append({"messages": messages, "tools": tools, "model": model})
        step = self.script.pop(0) if self.script else "完成。"
        if callable(step):
            step = step(messages)
        if isinstance(step, str):
            step = {"text": step}
        text = step.get("text", "")
        tool_calls = step.get("tool_calls", [])
        tc_objs = []
        for i, tc in enumerate(tool_calls):
            args = tc.get("args", {})
            args_text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            tc_objs.append(_ToolCall(i, tc.get("id") or f"call_{i}_{len(self.calls)}", tc["name"], args_text))
        delta = _Delta(content=text or None, tool_calls=tc_objs or None)
        finish = "tool_calls" if tc_objs else "stop"
        return iter([_Chunk(delta, finish_reason=finish)])

    def chat(self, messages, tools=None, model=None):
        self.calls.append({"messages": messages, "tools": tools, "model": model, "chat": True})
        return "### 项目目标\n测试\n\n### 未验证推测（每条强制标注 [未验证]）\n[未验证] 无"
