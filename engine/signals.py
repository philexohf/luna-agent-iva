"""循环信号（引擎层——领域无关）。

## 为什么要这个模块

主循环目前只能看见「这一步的结果」，看不见「这几步一直失败」。于是：

- 模型会反复提交同一类写法而不自知（实测 12-12：Lean 证明里
  `rewrite failed` 连续出现，每次只换了变量名）；
- 循环只能等 `max_turns` 耗尽才停（预算白烧），无法识别「停滞」；
- 领域层想写「卡住就换策略」的 hook，却拿不到任何可判定的信号。

本模块提供三样东西，都不含领域语义：

1. `classify_failure`：把工具返回文本归到一个**失败类别**（语法/未找到/超时/断言/未知）；
2. `failure_fingerprint`：把失败文本归一成**指纹**——同类失败得到同一个指纹；
3. `LoopSignal`：从尝试历史里算出「连续同类失败」「停滞轮数」等读数。

## 指纹怎么归一

目标是「同样的错、换了个变量名 → 同一个指纹」。规则：

- 去掉位置前缀（`12:4: error:`）；
- 去掉引号内的标识符、数字、行号；
- 保留**错误的骨架**（哪一类错误、提到了哪个 tactic/常量名）。

这样 `Did not find an occurrence of the pattern ∑ k, k^3` 与
`... ∑ k, k` 得到同一指纹——因为要紧的是「rewrite 匹配失败」这件事，
而不是它匹配的是哪一项。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Sequence


class FailureKind(str, Enum):
    """失败类别。取值是引擎与领域层的契约：领域按此判断「同类失败」。"""

    SYNTAX = "syntax"          # 语法/解析错误
    NOT_FOUND = "not_found"    # 找不到名字/文件/符号
    TIMEOUT = "timeout"        # 超时
    ASSERTION = "assertion"    # 断言/测试失败、目标未解决
    PERMISSION = "permission"  # 审批拒绝、权限不足
    ENVIRONMENT = "environment"  # 环境缺依赖（不是解本身的错）
    UNKNOWN = "unknown"


# 判定顺序有讲究：先认「环境」和「未找到」，因为它们常被误判成语法错误。
# （实测：`unknown tactic 'ring_nf'` 曾被我判成语法错，实际是环境缺 Mathlib 的
#  症状；`unknown tactic` 在配好 Mathlib 后也可能真是写错了策略名——所以
#  这里只给类别，是否算「环境问题」由领域层结合 toolchain 判断。）
_KIND_RULES: tuple[tuple[FailureKind, re.Pattern[str]], ...] = (
    (FailureKind.TIMEOUT, re.compile(r"\b(timed? ?out|timeout|deadline exceeded)\b", re.I)),
    (FailureKind.PERMISSION, re.compile(
        r"(permission denied|not permitted|审批|拒绝|approval (denied|required))", re.I)),
    (FailureKind.NOT_FOUND, re.compile(
        r"(unknown (identifier|constant|module|tactic|symbol)|not found|no such file|"
        r"cannot find|未找到|不存在)", re.I)),
    (FailureKind.ASSERTION, re.compile(
        r"(unsolved goals|assertion|assert|test failed|expected.*got|"
        r"type mismatch|failed to prove|无法证明|"
        # `Tactic `rewrite` failed` / `linarith failed to find a contradiction`
        # —— 策略失败本质也是「证明目标没达成」，归到 assertion。
        # 不加这条会落到 UNKNOWN，领域层就无法认定「同一策略反复失败」。
        r"tactic\b.{0,40}\bfailed|\bfailed to (find|prove|discharge)|"
        r"could not prove|did not find an occurrence)", re.I)),
    (FailureKind.SYNTAX, re.compile(
        r"(syntax error|unexpected token|parse error|invalid syntax|"
        r"unterminated|语法)", re.I)),
    (FailureKind.ENVIRONMENT, re.compile(
        r"(no such (tactic|command)|mathlib.*not|toolchain|"
        r"环境缺|未安装)", re.I)),
)

_POSITION_PREFIX = re.compile(r"^\s*(?:line\s+)?\d+(?::\d+)?\s*[:)]\s*", re.I)
_QUOTED = re.compile(r"`([^`]*)`|'([^']*)'|\"([^\"]*)\"")
_NUMBER = re.compile(r"\b\d+\b")
_WS = re.compile(r"\s+")

# 错误消息里「具体是哪个模式/表达式」这一尾巴要抹掉——
# 否则归纳证明里 rewrite 每匹配一项都是"新失败"，永远聚不到一起。
# 实测 12-12：`Did not find an occurrence of the pattern ∑ k, k^3`
# 与 `... ∑ k, k` 本属同一种病（匹配失败），却因尾巴不同被判成两类。
_PATTERN_TAIL = re.compile(
    r"(occurrence of (?:the )?pattern|in the (?:target )?expression|"
    r"expected[:\s]|got[:\s]|⊢)\s*:?\s*.+$",
    re.I,
)

# 单个大写字母是数学记号的占位（A/B/P/Q/x），不是错误类型的一部分。
_LONE_CAPITAL = re.compile(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])")


def classify_failure(text: str | None) -> FailureKind:
    """把工具返回文本归到一个失败类别。文本为空视为非失败，返回 UNKNOWN。"""
    if not text or not text.strip():
        return FailureKind.UNKNOWN
    for kind, pat in _KIND_RULES:
        if pat.search(text):
            return kind
    return FailureKind.UNKNOWN


def _first_significant_line(text: str) -> str:
    """取第一条像『错误行』的行——跳过空行与纯上下文（如 `n : ℕ`）。"""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _POSITION_PREFIX.match(line) or re.search(r"\berror\b", line, re.I):
            return line
    return text.splitlines()[0].strip() if text.strip() else ""


def failure_fingerprint(
    text: str | None,
    *,
    tool: str = "",
    kind: FailureKind | None = None,
) -> str:
    """同「类」失败 → 同指纹。

    归一化步骤：
    1. 只取第一条错误行（避免目标表达式里的自由变量干扰）；
    2. 去位置前缀；
    3. 引号内内容**折叠成一个占位符**——`'ring_nf'` 与 `'ring'` 都是
       「未知 tactic」，属同类；要区分具体名字用别的手段；
    4. 抹掉「匹配的是哪个模式/表达式」这一尾巴（`_PATTERN_TAIL`）——
       归纳证明里 rewrite 每换一项都是同一个病，不该算两种失败；
    5. 抹掉单个大写占位符（A/B/P/Q）与数字（行号、系数）；
    5. 取 `tool + kind + 骨架` 的短哈希。
    """
    if not text or not text.strip():
        return ""

    k = kind or classify_failure(text)
    line = _first_significant_line(text)
    line = _POSITION_PREFIX.sub("", line)
    line = _QUOTED.sub("<q>", line)
    line = _PATTERN_TAIL.sub(r"\1 <expr>", line)
    line = _LONE_CAPITAL.sub("<v>", line)
    line = _NUMBER.sub("<n>", line)
    line = _WS.sub(" ", line).strip().lower()

    payload = f"{tool}\x00{k.value}\x00{line}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class FailureSignal:
    """一次失败的结构化表示。

    `fingerprint` 是「同类」的判定依据；`kind` 便于领域层做粗粒度分支
    （例如「环境问题不要重试」）。
    """

    tool: str
    kind: FailureKind
    fingerprint: str
    detail: str = ""

    @classmethod
    def from_tool_result(cls, tool: str, text: str | None) -> "FailureSignal | None":
        """从**已确认失败**的工具输出构造；文本为空时返回 None。

        ⚠️ 本方法**不判断成败**——工具成功也可能返回非空文本
        （`ok, exit 0`）。成败由调用方判定（`_record_attempts` 依据
        `tool_statuses` / `is_failed_result`），这里只负责归类与归一。
        把「非空即失败」写进来的话，每次成功都会被记成一笔失败。
        """
        if not text or not text.strip():
            return None
        kind = classify_failure(text)
        return cls(
            tool=tool,
            kind=kind,
            fingerprint=failure_fingerprint(text, tool=tool, kind=kind),
            detail=_first_significant_line(text)[:200],
        )


@dataclass
class AttemptRecord:
    """一次尝试。只留判定需要的最小信息，不留全文（防历史膨胀）。"""

    turn: int
    tool: str
    fingerprint: str
    kind: FailureKind


@dataclass
class LoopSignal:
    """循环健康度快照——**只读、领域无关**。

    领域层拿它做策略决策（换方法 / 早停 / 提示），引擎自己不做领域判断。
    """

    attempts: Sequence[AttemptRecord] = field(default_factory=tuple)
    max_streak_window: int = 3

    # ---- 派生读数 ----

    def repeat_streak(self, fingerprint: str) -> int:
        """该指纹**从最近一次往前**连续出现的次数。"""
        n = 0
        for rec in reversed(self.attempts):
            if rec.fingerprint != fingerprint:
                break
            n += 1
        return n

    def distinct_fingerprints(self) -> int:
        """去重后的失败种类数——衡量「有没有换思路」。"""
        return len({r.fingerprint for r in self.attempts})

    def turns_without_new_failure_kind(self) -> int:
        """从最近往前数，连续多少轮没有引入**新的**失败种类。"""
        seen: set[str] = set()
        n = 0
        for rec in reversed(self.attempts):
            if rec.fingerprint in seen:
                n += 1
            else:
                break
            seen.add(rec.fingerprint)
        return n

    def stuck(self, *, streak: int = 3) -> bool:
        """是否卡住：最近 `streak` 次失败**全部同指纹**。"""
        if len(self.attempts) < streak:
            return False
        tail = list(self.attempts)[-streak:]
        return len({r.fingerprint for r in tail}) == 1

    def exhausted_kinds(self, *, threshold: int = 2) -> dict[FailureKind, int]:
        """按类别统计失败次数，只返回达到 `threshold` 的。

        用途：告诉模型「哪一类路已经走不通」。
        实测（12-12）模型在 5 轮里确实换了 4 种写法——它没有「卡住」，
        但每次换的方向都撞在同一堵墙上。仅有「是否卡住」的读数
        不足以提示它，还需要「已排除什么」。
        """
        counts: dict[FailureKind, int] = {}
        for rec in self.attempts:
            counts[rec.kind] = counts.get(rec.kind, 0) + 1
        return {k: v for k, v in counts.items() if v >= threshold}

    def distinct_count_by_kind(self, kind: FailureKind) -> int:
        """某一类别下有多少**种**不同指纹。用于区分「重复撞」与「换着撞」。"""
        return len({r.fingerprint for r in self.attempts if r.kind is kind})

    def summary(self, *, top: int = 3) -> str:
        """给模型看的一行摘要。

        刻意写「你已经用同一种方式失败了 N 次」这类**模型自身得不到的事实**
        （它的上下文里可能已看不到早期失败），而不是「请再检查一下」这类
        它本来就知道的空话。
        """
        if not self.attempts:
            return ""
        tail = list(self.attempts)[-top:]
        parts = [f"{r.tool}/{r.kind.value}" for r in tail]
        streak = self.repeat_streak(self.attempts[-1].fingerprint)
        head = (
            f"最近 {len(tail)} 次失败的类型：{' → '.join(parts)}；"
            f"共 {self.distinct_fingerprints()} 种不同的失败原因"
        )
        if streak >= 2:
            head += f"；最后一类已连续 {streak} 次"
        return head


def build_signal(
    records: Iterable[AttemptRecord],
    *,
    max_streak_window: int = 3,
) -> LoopSignal:
    return LoopSignal(attempts=tuple(records), max_streak_window=max_streak_window)
