"""Read-only task presentation. Resume authorization remains in ProjectTask."""

from __future__ import annotations


def evidence_state(summary: dict | None) -> str:
    if not summary:
        return "pending"
    if summary.get("verified") is False:
        return "invalid"
    if summary.get("legacy") or summary.get("status_only"):
        return "status_only"
    return "verified" if summary.get("verified") is True else "pending"


def recent_jobs(agent, pid, checkpoint):
    evidence = (checkpoint or {}).get("job_evidence") or {}
    linked = (checkpoint or {}).get("job_states") or {}
    rows = []
    for job in agent.jobs.list(owner=agent.user_id, metadata={"project_id": pid}, limit=10):
        state = "unlinked"
        if job.id in linked:
            state = evidence_state(evidence.get(job.id)) if job.status == "succeeded" else "pending"
        rows.append({"id": job.id, "kind": job.kind, "status": job.status, "evidence_state": state,
                     "evidence_verified": {"verified": True, "invalid": False}.get(state)})
    return rows


def describe_task(data, jobs, budget, *, active=False, compatible=True):
    """Derive a live display without rewriting the checkpoint or advancing a workflow."""
    def status(code, label, action=""):
        return {"status_code": code, "status_label": label, "next_action": action}

    if data["state"] == "cancelled":
        return status("cancelled", "已取消", "已提交的后台作业独立运行。" if jobs else "")
    if data["state"] == "finished":
        return status("finished", "本轮已结束")
    if active:
        return status("running", "执行中")
    if not compatible:
        return status("incompatible", "工作流定义已变化", "核对记录后用 /cancel-task 取消并重新规划。")
    if data.get("pending") or data.get("intent") or data["state"] == "uncertain":
        return status("uncertain", "动作回执待核实", "禁止重放。核实现场和执行记录后再取消旧任务。")
    if any(v in ("unknown", "failed", "cancelled") for v in jobs.values()):
        return status("job_blocked", "后台作业未成功或不可查", "核对作业记录，无法恢复时用 /cancel-task 取消并重新规划。")
    evidence = data.get("job_evidence") or {}
    if any(evidence_state(evidence.get(jid)) == "invalid" for jid in jobs):
        return status("evidence_invalid", "证据核验失败", "核对样本、版本与报告，修复后用 /task-status 重新核验。")
    if any(v != "succeeded" for v in jobs.values()):
        return status("waiting_job", "等待后台作业", "完成后用 /task-status 核验证据。")
    if any(evidence_state(evidence.get(jid)) == "pending" for jid in jobs):
        return status("pending_verification", "后台作业待核验", "用 /task-status 核验，或在运行任务中重新核验。")
    if data.get("goal_job") and not data.get("failures"):
        return status("goal_report", "目标实验待收尾", "用 /resume 复核报告，不会自动采用参数。")
    if budget.get("blocked_reason"):
        return status("task_budget", "累计预算已耗尽", "核对累计用量和任务上限，单独增加本段轮数无法恢复。")
    if data.get("failures"):
        return status("tool_failure", "工具调用待处理", "用 /task-status 核对失败原因。")
    if data["state"] == "running":
        return status("interrupted", "上次执行中断", "核对记录后用 /resume 尝试恢复。")
    reason = data.get("pause_reason")
    if reason in ("round_limit", "budget", "stopped", "exception"):
        label = {"round_limit": "本段轮次已用完", "budget": "本段预算已耗尽",
                 "stopped": "已暂停", "exception": "执行异常暂停"}[reason]
        return status(reason, label, "核对检查点后用 /resume 继续。")
    return status("paused", "已暂停", "用 /resume 继续，恢复前会重新核对检查点。")
