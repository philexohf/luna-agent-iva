"""Per-turn resource budgets: LLM requests, tokens, tool calls, wall time and optional cost."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, replace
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
    def from_env(cls, prefix: str = "LUNA_BUDGET_") -> "BudgetLimits":
        return cls(
            max_requests=_env_int(prefix + "MAX_REQUESTS"),
            max_tokens=_env_int(prefix + "MAX_TOKENS"),
            max_tool_calls=_env_int(prefix + "MAX_TOOL_CALLS"),
            max_seconds=_env_float(prefix + "MAX_SECONDS"),
            max_cost=_env_float(prefix + "MAX_COST"),
            input_price_per_million=_env_float(prefix + "INPUT_PRICE"),
            output_price_per_million=_env_float(prefix + "OUTPUT_PRICE"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_USAGE_FIELDS = ("requests", "prompt_tokens", "completion_tokens", "total_tokens", "tool_calls")


def empty_usage() -> dict[str, Any]:
    return {
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "tool_calls": 0,
        "elapsed_seconds": 0.0,
    }


def _estimate_cost(limits: BudgetLimits, prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens / 1_000_000 * limits.input_price_per_million
        + completion_tokens / 1_000_000 * limits.output_price_per_million
    )


def budget_snapshot(limits: BudgetLimits, used: dict[str, Any]) -> dict[str, Any]:
    """Serializable budget status with limits, used, remaining and blocked reason."""
    usage = empty_usage()
    usage.update({key: used.get(key, 0) for key in _USAGE_FIELDS})
    usage["elapsed_seconds"] = round(float(used.get("elapsed_seconds", 0.0) or 0.0), 3)
    cost = _estimate_cost(limits, int(usage["prompt_tokens"]), int(usage["completion_tokens"]))
    usage["estimated_cost"] = round(cost, 6)

    def remaining(limit, value, cost_mode=False):
        if not limit:
            return None
        return round(max(0.0, limit - value), 6) if cost_mode else max(0, limit - value)

    rem = {
        "requests": remaining(limits.max_requests, int(usage["requests"])),
        "tokens": remaining(limits.max_tokens, int(usage["total_tokens"])),
        "tool_calls": remaining(limits.max_tool_calls, int(usage["tool_calls"])),
        "seconds": remaining(limits.max_seconds, float(usage["elapsed_seconds"]), True),
        "cost": remaining(limits.max_cost, cost, True),
    }
    reason = None
    if limits.max_requests and int(usage["requests"]) >= limits.max_requests:
        reason = f"模型请求次数上限（{usage['requests']}/{limits.max_requests}）"
    elif limits.max_tokens and int(usage["total_tokens"]) >= limits.max_tokens:
        reason = f"Token 用量上限（{usage['total_tokens']}/{limits.max_tokens}）"
    elif limits.max_tool_calls and int(usage["tool_calls"]) >= limits.max_tool_calls:
        reason = f"工具调用次数上限（{usage['tool_calls']}/{limits.max_tool_calls}）"
    elif limits.max_seconds and float(usage["elapsed_seconds"]) >= limits.max_seconds:
        reason = f"任务时长上限（{limits.max_seconds:g} 秒）"
    elif limits.max_cost and cost >= limits.max_cost:
        reason = f"估算费用上限（{cost:.6g}/{limits.max_cost:g}）"
    return {
        "limits": limits.to_dict(),
        "used": usage,
        "remaining": rem,
        "blocked_reason": reason,
    }


def task_pricing(task: BudgetLimits, per_chat: BudgetLimits) -> BudgetLimits:
    """Inherit missing prices without changing the single-chat rate card."""
    return replace(task,
                   input_price_per_million=task.input_price_per_million or per_chat.input_price_per_million,
                   output_price_per_million=task.output_price_per_million or per_chat.output_price_per_million)


def task_cost_reason(limits: BudgetLimits, prior: dict[str, Any], prompt=0, completion=0) -> str | None:
    if limits.max_cost:
        cost = _estimate_cost(limits, int(prior.get("prompt_tokens", 0)) + prompt,
                              int(prior.get("completion_tokens", 0)) + completion)
        if cost >= limits.max_cost:
            return f"任务累计估算费用上限（{cost:.6g}/{limits.max_cost:g}）"
    return None


def effective_segment_limits(
    per_chat: BudgetLimits, task: BudgetLimits, used: dict[str, Any],
) -> tuple[BudgetLimits, str | None]:
    """Combine per-chat limits with remaining cumulative task budget for one segment."""
    fields = (
        ("max_requests", "requests", "模型请求次数"),
        ("max_tokens", "total_tokens", "Token 用量"),
        ("max_tool_calls", "tool_calls", "工具调用次数"),
        ("max_seconds", "elapsed_seconds", "任务时长"),
    )
    effective = asdict(per_chat)
    usage = {key: used.get(key, 0) for key in (*_USAGE_FIELDS, "elapsed_seconds")}
    for field, used_key, label in fields:
        task_limit = getattr(task, field)
        if not task_limit:
            continue
        current = float(usage.get(used_key, 0) or 0)
        remaining = task_limit - current
        if remaining <= 0:
            shown = int(current) if isinstance(task_limit, int) else round(current, 3)
            return per_chat, f"任务累计{label}上限（{shown}/{task_limit}）"
        per_limit = getattr(per_chat, field)
        effective[field] = min(per_limit, remaining) if per_limit else remaining
    # Token prices may differ, so a single minimum cost cap is not equivalent.
    return BudgetLimits(**effective), task_cost_reason(task_pricing(task, per_chat), usage)


class BudgetExceeded(RuntimeError):
    """Raised before an LLM request when the current turn budget is exhausted."""


class BudgetTracker:
    def __init__(self, limits: BudgetLimits):
        self.limits = limits
        self.task_cost: tuple[BudgetLimits, dict[str, Any]] | None = None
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
        return _estimate_cost(self.limits, self.prompt_tokens, self.completion_tokens)

    def blocked_reason(self, *, for_tool: bool = False) -> str | None:
        if self.stop_reason:
            return self.stop_reason
        limits = self.limits
        if not for_tool and limits.max_requests and self.requests >= limits.max_requests:
            return f"模型请求次数上限（{self.requests}/{limits.max_requests}）"
        if limits.max_tokens and self.total_tokens >= limits.max_tokens:
            return f"Token 用量上限（{self.total_tokens}/{limits.max_tokens}）"
        if limits.max_tool_calls and self.tool_calls >= limits.max_tool_calls:
            return f"工具调用次数上限（{self.tool_calls}/{limits.max_tool_calls}）"
        if limits.max_seconds and time.monotonic() - self.started_at >= limits.max_seconds:
            return f"任务时长上限（{limits.max_seconds:g} 秒）"
        if limits.max_cost and self.estimated_cost() >= limits.max_cost:
            return f"估算费用上限（{self.estimated_cost():.6g}/{limits.max_cost:g}）"
        if self.task_cost:
            limits, prior = self.task_cost
            return task_cost_reason(limits, prior, self.prompt_tokens, self.completion_tokens)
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
