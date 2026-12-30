"""Per-turn resource budgets: LLM requests, tokens, tool calls, wall time and optional cost."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import Any


def _env_int(name: str) -> int:
    try:
        value = int(str(os.environ.get(name, "") or "0").strip())
    except ValueError:
        return 0
    return value if value > 0 else 0


def _env_float(name: str) -> float:
    try:
        value = float(str(os.environ.get(name, "") or "0").strip())
    except ValueError:
        return 0.0
    return value if value > 0 else 0.0


@dataclass(frozen=True)
class BudgetLimits:
    """Hard per-chat budgets. Zero/negative values mean unlimited."""

    max_requests: int = 0
    max_tokens: int = 0
    max_tool_calls: int = 0
    max_seconds: float = 0.0
    max_cost: float = 0.0
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0

    @classmethod
    def from_env(cls) -> "BudgetLimits":
        return cls(
            max_requests=_env_int("LUNA_BUDGET_MAX_REQUESTS"),
            max_tokens=_env_int("LUNA_BUDGET_MAX_TOKENS"),
            max_tool_calls=_env_int("LUNA_BUDGET_MAX_TOOL_CALLS"),
            max_seconds=_env_float("LUNA_BUDGET_MAX_SECONDS"),
            max_cost=_env_float("LUNA_BUDGET_MAX_COST"),
            input_price_per_million=_env_float("LUNA_BUDGET_INPUT_PRICE"),
            output_price_per_million=_env_float("LUNA_BUDGET_OUTPUT_PRICE"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BudgetExceeded(RuntimeError):
    """Raised before an LLM request when the current turn budget is exhausted."""


class BudgetTracker:
    def __init__(self, limits: BudgetLimits):
        self.limits = limits
        self.reset()

    def reset(self) -> None:
        self.started_at = time.monotonic()
        self.requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.tool_calls = 0
        self.stop_reason: str | None = None

    def record_request(self) -> None:
        self.requests += 1

    def record_usage(self, usage: Any) -> None:
        if usage is None:
            return
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        total = int(getattr(usage, "total_tokens", 0) or 0)
        self.prompt_tokens += max(0, prompt)
        self.completion_tokens += max(0, completion)
        self.total_tokens += max(0, total if total > 0 else prompt + completion)

    def record_tool_calls(self, count: int) -> None:
        self.tool_calls += max(0, int(count))

    def estimated_cost(self) -> float:
        return (
            self.prompt_tokens / 1_000_000 * self.limits.input_price_per_million
            + self.completion_tokens / 1_000_000 * self.limits.output_price_per_million
        )

    def blocked_reason(self) -> str | None:
        if self.stop_reason:
            return self.stop_reason
        limits = self.limits
        if limits.max_requests and self.requests >= limits.max_requests:
            return f"模型请求次数上限（{self.requests}/{limits.max_requests}）"
        if limits.max_tokens and self.total_tokens >= limits.max_tokens:
            return f"Token 用量上限（{self.total_tokens}/{limits.max_tokens}）"
        if limits.max_tool_calls and self.tool_calls >= limits.max_tool_calls:
            return f"工具调用次数上限（{self.tool_calls}/{limits.max_tool_calls}）"
        if limits.max_seconds and time.monotonic() - self.started_at >= limits.max_seconds:
            return f"任务时长上限（{limits.max_seconds:g} 秒）"
        if limits.max_cost and self.estimated_cost() >= limits.max_cost:
            return f"估算费用上限（{self.estimated_cost():.6g}/{limits.max_cost:g}）"
        return None

    def stop(self, reason: str) -> None:
        self.stop_reason = reason

    def status(self) -> dict[str, Any]:
        elapsed = round(time.monotonic() - self.started_at, 3)
        cost = round(self.estimated_cost(), 6)
        return {
            "limits": self.limits.to_dict(),
            "used": {
                "requests": self.requests,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "tool_calls": self.tool_calls,
                "elapsed_seconds": elapsed,
                "estimated_cost": cost,
            },
            "stop_reason": self.stop_reason,
            "blocked_reason": self.blocked_reason(),
        }
