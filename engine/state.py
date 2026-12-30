"""显式任务状态机 — 多步骤任务状态管理。

状态流转：
    IDLE ──收到用户任务──▶ EXECUTING
    EXECUTING ──需要确认（写操作前）──▶ PENDING_CONFIRM
    PENDING_CONFIRM ──用户处理──▶ EXECUTING / IDLE
    EXECUTING ──本轮结束──▶ IDLE

非法迁移抛 ValueError（状态机防御式设计：非法状态迁移即异常，
帮助使用者在调试时第一时间发现状态逻辑错误）。
"""

from enum import Enum


class AgentState(str, Enum):
    IDLE = "idle"                # 空闲，等待任务
    PENDING_CONFIRM = "pending_confirm"  # 待确认：高影响操作前等用户批准
    EXECUTING = "executing"      # 执行：运行工具/处理任务


# 允许的迁移表: 当前状态 → 可到达的状态集合
_TRANSITIONS: dict[AgentState, frozenset[AgentState]] = {
    AgentState.IDLE: frozenset({AgentState.EXECUTING}),
    AgentState.PENDING_CONFIRM: frozenset({AgentState.EXECUTING, AgentState.IDLE}),
    AgentState.EXECUTING: frozenset({AgentState.PENDING_CONFIRM, AgentState.IDLE}),
}


class TaskStateMachine:
    """轻量状态机：只维护合法迁移。"""

    def __init__(self, initial: AgentState = AgentState.IDLE):
        self._state = initial

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def value(self) -> str:
        return self._state.value

    def can_transit(self, target: AgentState) -> bool:
        return target in _TRANSITIONS.get(self._state, frozenset())

    def transit(self, target: AgentState, reason: str = "") -> AgentState:
        """迁移到 target；非法迁移抛 ValueError。返回新状态。"""
        if target == self._state:
            return self._state
        if not self.can_transit(target):
            raise ValueError(
                f"非法状态迁移: {self._state.value} → {target.value}"
                f"（允许: {sorted(s.value for s in _TRANSITIONS[self._state])}）"
            )
        self._state = target
        return self._state

    def reset(self) -> None:
        self._state = AgentState.IDLE
