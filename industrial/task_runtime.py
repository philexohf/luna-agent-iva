"""Single-project task checkpoints. Conversation contents stay in the session store."""

from __future__ import annotations

import json
import re
import uuid
from typing import TYPE_CHECKING

from ..engine.budget import budget_snapshot, effective_segment_limits, empty_usage, task_pricing
from ..engine.messages import content_text
from ..engine.workflow import WorkflowRun, WorkflowStore, exclusive_run as _exclusive
from .task_status import describe_task
from .util import now_iso, safe_segment, stable_hash

if TYPE_CHECKING:
    from .agent import IndustrialAgent


COMMANDS = {"/task", "/resume", "/task-status", "/cancel-task"}
_TERMINAL = {"cancelled", "finished"}
CAMERA_ACTIONS = frozenset({"camera_capture", "signal_write", "plc_cycle_run", "device_restore"})
PLC_ACTIONS = frozenset({"plc_cycle_run", "plc_signal_write", "device_restore"})
DEVICE_ACTIONS = CAMERA_ACTIONS | PLC_ACTIONS
_STATES = {"running", "paused", "cancelled", "finished"}
_PROJECTION_KEYS = ("effects", "jobs", "failures", "decisions", "pending", "intent")
_DOMAIN_KEYS = ("goal_job", "job_evidence", "task_budget", "segment_rounds")
_WORKFLOW_KEY = "agent_task"
_WORKFLOW_VERSION = "1"
_DEFINITION_HASH = stable_hash([_WORKFLOW_KEY, _WORKFLOW_VERSION])
_STEP_STATUS = {
    "running": "running",
    "waiting_approval": "waiting_approval",
    "waiting_job": "waiting_job",
    "paused": "paused",
    "uncertain": "failed",
    "cancelled": "cancelled",
    "finished": "succeeded",
}


_RECOVERY = {
    "denied": "操作被拒绝，请核对授权，勿自动重试",
    "arguments": "核对工具参数后再试",
    "execution": "核对执行记录和运行环境后再试",
    "evidence": "核实运行记录、样本和质量门禁后再试",
}


def _failure(status, result):
    if result.startswith(("安全拒绝", "用户拒绝", "已中断", "该命令包含被禁止")):
        return "denied"
    if result.startswith(("参数错误", "参数校验失败")):
        return "arguments"
    return "evidence" if status == "unverified" else "execution"


class ProjectTask:
    def __init__(self, agent: IndustrialAgent, project_id: str | None = None):
        self._budget_base = None
        self._definition_matches = True
        self.agent = agent
        self.pid = project_id or agent.current_project_id
        self.uid = agent.user_id
        self.path = agent.projects.base_dir / "projects" / safe_segment(self.pid, "project_id") / "task.json"
        self.store = WorkflowStore(agent.projects.base_dir / "workflow.db")
        self._exists = False
        self._prev_state: str | None = None
        self.data = {}
        self.resuming = False
        self.limit = agent.max_turns
        self.pending = None
        self.last_job_states = {}
        self.segment_started = False
        self.decision = None
        self.uncertain = False
        self.handoff = None

    def _revision(self):
        project = self.agent.projects.get(self.pid, owner=self.uid)
        versions = [(s.id, s.version, s.status) for s in self.agent.solutions.list(self.pid, user_id=self.uid)]
        return stable_hash([project.spec, project.status, versions])

    def _to_run(self) -> WorkflowRun:
        data = self.data
        return WorkflowRun(
            run_id=str(data["id"]),
            owner=str(data["owner"]),
            scope_id=self.pid,
            workflow_key=_WORKFLOW_KEY,
            workflow_version=_WORKFLOW_VERSION,
            definition_hash=_DEFINITION_HASH,
            status=str(data.get("state") or "running"),
            pause_reason=data.get("pause_reason"),
            current_step_id="agent",
            current_attempt=1,
            rounds=int(data.get("rounds") or 0),
            round_limit=data.get("limit"),
            last_success_tool=data.get("last_success"),
            last_success_round=data.get("last_success_round"),
            context_revision=data.get("revision"),
            history_start=data.get("start"),
            history_size=data.get("history_size"),
            history_hash=data.get("history_hash"),
            projection={key: data[key] for key in _PROJECTION_KEYS if key in data},
            metadata={key: data[key] for key in _DOMAIN_KEYS if key in data},
            created_at=str(data.get("created_at") or now_iso()),
            updated_at=str(data.get("updated_at") or now_iso()),
            finished_at=data.get("finished_at"),
        )

    def _from_run(self, run: WorkflowRun) -> dict:
        data = {
            "schema": 2,
            "id": run.run_id,
            "owner": run.owner,
            "project_id": run.scope_id,
            "state": run.status,
            "rounds": run.rounds,
            "effects": [],
            "jobs": [],
            "start": run.history_start if run.history_start is not None else 0,
            "created_at": run.created_at,
            "updated_at": run.updated_at,
        }
        if run.pause_reason is not None:
            data["pause_reason"] = run.pause_reason
        if run.round_limit is not None:
            data["limit"] = run.round_limit
        if run.last_success_tool is not None:
            data["last_success"] = run.last_success_tool
        if run.last_success_round is not None:
            data["last_success_round"] = run.last_success_round
        if run.context_revision is not None:
            data["revision"] = run.context_revision
        if run.history_size is not None:
            data["history_size"] = run.history_size
        if run.history_hash is not None:
            data["history_hash"] = run.history_hash
        if run.finished_at is not None:
            data["finished_at"] = run.finished_at
        data.update(run.projection)
        data.update(run.metadata)
        return data

    def _step_record(self, run: WorkflowRun) -> dict:
        projection = run.projection
        decisions = projection.get("decisions") if isinstance(projection.get("decisions"), list) else []
        decision_id = decisions[-1].get("decision_id") if decisions and isinstance(decisions[-1], dict) else None
        jobs = projection.get("jobs") if isinstance(projection.get("jobs"), list) else []
        status = _STEP_STATUS.get(run.status, "running")
        error_class = None
        if run.status == "uncertain" or (run.status == "paused" and projection.get("pending")):
            status, error_class = "failed", "uncertain"
        elif run.status == "paused" and projection.get("failures"):
            status, error_class = "failed", next(iter(projection["failures"].values()))
        elif run.status == "cancelled":
            error_class = "cancelled"
        return {
            "step_run_id": f"{run.run_id}:agent:1",
            "run_id": run.run_id,
            "step_id": "agent",
            "node_type": "agent",
            "attempt": 1,
            "status": status,
            "decision_id": decision_id,
            "job_id": jobs[-1] if jobs and isinstance(jobs[-1], str) else None,
            "idempotency_key": f"{run.run_id}:agent:1",
            "input_hash": run.context_revision,
            "output_hash": run.history_hash,
            "result_ref": None,
            "error_class": error_class,
            "metadata_json": {"rounds": run.rounds, "round_limit": run.round_limit,
                              "segment_rounds": run.metadata.get("segment_rounds"), "pause_reason": run.pause_reason},
            "started_at": run.created_at,
            "finished_at": run.finished_at if run.status in _TERMINAL else None,
        }

    def _event(self, event_type: str, key: str, payload: dict | None = None, *,
               actor: str | None = None, step_run_id: str | None = None) -> None:
        if not self._exists:
            return
        payload_ref = json.dumps(payload or {}, ensure_ascii=False, sort_keys=True) if payload is not None else None
        self.store.append_event(
            str(self.data["id"]), event_type, actor or self.uid,
            idempotency_key=key, payload_ref=payload_ref,
            step_run_id=step_run_id or f"{self.data['id']}:agent:1",
        )

    def _sync_budget(self):
        # The tracker is cumulative within this segment. Rebuild from the fixed
        # starting balance so repeated checkpoints never charge a request twice.
        if self._budget_base is None:
            return
        used = self.agent.budget.status()["used"]
        usage = self._task_budget_usage()
        for key, value in self._budget_base.items():
            total = value + used[key]
            usage[key] = round(total, 3) if key == "elapsed_seconds" else int(total)

    def reserve_tool_budget(self):
        # Persist the reservation without committing incomplete tool history.
        if self._budget_base is not None:
            self._save()

    def _save(self):
        self._sync_budget()
        before = self._exists, self._prev_state
        try:
            with self.store.transaction():
                self._save_checkpoint()
        except BaseException:
            self._exists, self._prev_state = before
            raise

    def _save_checkpoint(self):
        self.data["updated_at"] = now_iso()
        self.data.setdefault("created_at", self.data["updated_at"])
        if self.data["state"] in _TERMINAL:
            self.data.pop("pause_reason", None)
            self.data.setdefault("finished_at", self.data["updated_at"])
        run = self._to_run()
        if not self._exists:
            self.store.create_run(run)
            self._exists = True
            self.store.append_event(
                run.run_id, "run.created", "system",
                idempotency_key=f"created:{run.run_id}",
                payload_ref=json.dumps({
                    "workflow_key": run.workflow_key,
                    "workflow_version": run.workflow_version,
                    "round_limit": run.round_limit,
                }, ensure_ascii=False, sort_keys=True),
            )
            self.store.append_event(
                run.run_id, "step.started", "system",
                idempotency_key=f"step-start:{run.run_id}:agent:1",
                payload_ref=json.dumps({"step_id": "agent", "node_type": "agent"}, ensure_ascii=False),
                step_run_id=f"{run.run_id}:agent:1",
            )
            self._prev_state = run.status
        else:
            self.store.save_run(run)
            if run.status != self._prev_state:
                self.store.append_event(
                    run.run_id, "run.state_changed", "system",
                    idempotency_key=f"state:{run.run_id}:{run.status}:{uuid.uuid4().hex[:12]}",
                    payload_ref=json.dumps({
                        "from": self._prev_state, "to": run.status, "reason": run.pause_reason,
                    }, ensure_ascii=False, sort_keys=True),
                )
                if run.status in _TERMINAL:
                    self.store.append_event(
                        run.run_id, "run.finished", "system",
                        idempotency_key=f"finished:{run.run_id}",
                        payload_ref=json.dumps({"status": run.status}, ensure_ascii=False),
                    )
                    self.store.append_event(
                        run.run_id, "step.ended", "system",
                        idempotency_key=f"step-end:{run.run_id}:agent:1",
                        payload_ref=json.dumps({"status": run.status}, ensure_ascii=False),
                        step_run_id=f"{run.run_id}:agent:1",
                    )
                self._prev_state = run.status
        self.store.upsert_step(self._step_record(run))

    def _validate_legacy(self, data: object) -> dict:
        if (not isinstance(data, dict) or data.get("owner") != self.uid or data.get("project_id") != self.pid
                or data.get("state") not in _STATES or data.get("schema") != 1):
            raise ValueError("Invalid task checkpoint")
        if (not isinstance(data.get("rounds"), int) or data["rounds"] < 1
                or not isinstance(data.get("history_size"), int) or not isinstance(data.get("start"), int)
                or not 0 <= data["start"] < data["history_size"]
                or not all(isinstance(data.get(key), str) for key in ("id", "revision", "history_hash"))
                or not all(isinstance(data.get(key), list) and all(isinstance(v, str) for v in data[key])
                           for key in ("jobs", "effects"))):
            raise ValueError("Invalid task checkpoint")
        decisions = data.get("decisions", [])
        if (not isinstance(decisions, list) or len(decisions) > 16
                or any(not isinstance(d, dict) or not isinstance(d.get("decision_id"), str)
                       or not re.fullmatch(r"dec_[a-f0-9]{32}", d["decision_id"]) for d in decisions)):
            raise ValueError("Invalid task decisions")
        failures = data.get("failures", {})
        if not isinstance(failures, dict) or any(v not in _RECOVERY for v in failures.values()):
            raise ValueError("Invalid task failures")
        migrated = dict(data)
        migrated["schema"] = 2
        migrated.pop("phase", None)
        migrated.setdefault("created_at", data.get("updated_at") or now_iso())
        return migrated

    def _load(self):
        self.agent.projects.get(self.pid, owner=self.uid)
        run = self.store.latest_run(self.pid)
        if run is not None:
            if run.scope_id != self.pid or run.owner != self.uid:
                raise ValueError("Invalid task checkpoint")
            self._definition_matches = (
                run.workflow_key == _WORKFLOW_KEY and run.workflow_version == _WORKFLOW_VERSION
                and run.definition_hash == _DEFINITION_HASH
            )
            self.data = self._from_run(run)
            self._exists = True
            self._prev_state = self.data["state"]
            return
        if not self.path.exists():
            self.data = {}
            self._exists = False
            return
        legacy = json.loads(self.path.read_text(encoding="utf-8"))
        migrated = self._validate_legacy(legacy)
        self.data = migrated
        self._prev_state = migrated["state"]
        self._exists = False
        self._save()

    def _task_budget_usage(self) -> dict:
        usage = self.data.setdefault("task_budget", empty_usage())
        if not isinstance(usage, dict):
            usage = empty_usage()
            self.data["task_budget"] = usage
        for key, value in empty_usage().items():
            usage.setdefault(key, value)
        return usage

    def task_budget_status(self) -> dict:
        limits = getattr(self.agent, "task_budget_limits", None)
        if limits is None:
            from ..engine.budget import BudgetLimits

            limits = BudgetLimits()
        return budget_snapshot(task_pricing(limits, self.agent.budget_limits), self._task_budget_usage())

    def snapshot(self):
        """Public fields only. Other agents may have persisted a running checkpoint."""
        self._load()
        if not self.data:
            return None
        active = False
        if self.data["state"] == "running":
            # A crashed writer leaves a running checkpoint but releases its OS lock.
            with _exclusive(self.path.with_suffix(".lock")) as acquired:
                active = not acquired
                if acquired:
                    self._load()
                    if not self.data:
                        return None
        return self._public_snapshot(active=active)

    def _public_snapshot(self, *, active: bool):
        keys = ("id", "state", "updated_at", "finished_at", "rounds", "limit", "segment_rounds",
                "last_success", "last_success_round",
                "pending", "failures", "pause_reason")
        public = {k: self.data[k] for k in keys if k in self.data}
        if self.data.get("decisions"):
            public["decision_id"] = self.data["decisions"][-1]["decision_id"]
        if self.data.get("job_evidence"):
            public["job_evidence"] = dict(self.data["job_evidence"])
        public["job_states"] = self._jobs()
        public["task_budget"] = self.task_budget_status()
        if self.data["state"] in _TERMINAL:
            public.pop("pause_reason", None)
        public.update(describe_task(self.data, public["job_states"], public["task_budget"],
                                    active=active, compatible=self._definition_matches))
        return public

    def refresh_evidence(self, task_id: str):
        """Only update the displayed checkpoint, never a concurrent or replacement task."""
        with _exclusive(self.path.with_suffix(".lock")) as locked:
            if not locked:
                return None
            self._load()
            if self.data.get("id") != task_id or not self._definition_matches:
                return None
            self._verify_background_jobs()
            # This reader owns the lock, not an executing worker.
            return self._public_snapshot(active=False)

    def _jobs(self):
        statuses = {}
        for jid in self.data.get("jobs", []):
            try:
                job = self.agent.jobs.get(jid, owner=self.uid)
                statuses[jid] = job.status if job.metadata.get("project_id") == self.pid else "unknown"
            except KeyError:
                statuses[jid] = "unknown"
        return statuses

    def _recovery(self):
        return "；".join(f"{name}：{_RECOVERY[category]}"
                        for name, category in self.data.get("failures", {}).items())

    def _goal_report(self):
        """Resolve a submitted goal workflow without another model call."""
        from .experiment_workflow import attach_goal_job, goal_report

        spec = self.data.get("goal_job")
        if not spec:
            return None
        if not isinstance(spec, dict) or spec.get("id") not in self.data["jobs"]:
            raise ValueError("目标任务记录无效")
        if not spec.get("workflow_run_id"):
            base = {key: spec[key] for key in ("id", "solution_id", "evidence_id", "goal", "budget") if key in spec}
            spec = attach_goal_job(self.agent, self.pid, self.uid, base)
            self.data["goal_job"] = spec
            self._save()
        return goal_report(self.agent, self.pid, self.uid, spec)

    def _verify_background_jobs(self) -> str | None:
        """Verify completed background jobs and record evidence idempotently."""
        job_ids = self.data.get("jobs") or []
        if not job_ids:
            return None
        from .job_evidence import verify_job_evidence

        evidence = self.data.setdefault("job_evidence", {})
        failures = self.data.setdefault("failures", {})
        changed = False
        error = None
        for jid in job_ids:
            try:
                job = self.agent.jobs.get(jid, owner=self.uid)
            except KeyError:
                key = f"job/{jid}"
                if failures.get(key) != "evidence":
                    failures[key] = "evidence"
                    changed = True
                if evidence.get(jid) != {"verified": False, "error": "missing"}:
                    evidence[jid] = {"verified": False, "error": "missing"}
                    changed = True
                error = error or f"后台任务 {jid} 不存在，无法核验证据"
                continue
            if job.status != "succeeded":
                continue
            try:
                summary = verify_job_evidence(
                    self.agent, job, project_id=self.pid, user_id=self.uid,
                )
            except Exception:  # noqa: BLE001 - any invalid evidence fails closed
                key = f"job/{jid}"
                if failures.get(key) != "evidence":
                    failures[key] = "evidence"
                    changed = True
                summary = {"verified": False, "error": "evidence"}
                if evidence.get(jid) != summary:
                    evidence[jid] = summary
                    changed = True
                error = error or f"后台任务 {jid} 证据核验失败，无法验证"
                continue
            if evidence.get(jid) != summary:
                evidence[jid] = summary
                changed = True
            if failures.pop(f"job/{jid}", None) is not None:
                changed = True
        if changed:
            self._save()
        return error

    def _summary(self):
        d = self.data
        if not d:
            return "当前项目没有任务检查点。"
        if d["state"] != "cancelled":
            try:
                self._verify_background_jobs()
            except Exception:  # noqa: BLE001 - status display remains available
                pass
        last = f"第 {d['last_success_round']} 轮 {d['last_success']}" if d.get("last_success") else "无"
        pending = d.get("pending")
        decision = d["decisions"][-1]["decision_id"] if d.get("decisions") else None
        states = self._jobs()
        view = describe_task(d, states, self.task_budget_status(), compatible=self._definition_matches)
        jobs = "、".join(f"{k} {v}" for k, v in states.items())
        try:
            goal_id = d["goal_job"]["id"] if d.get("goal_job") else None
            if d["state"] == "cancelled":
                goal = None
            elif goal_id and d.get("failures", {}).get(f"job/{goal_id}") == "evidence":
                goal = "目标结果无法核实，请核对回归样本与运行记录"
            else:
                goal = self._goal_report()
        except (KeyError, TypeError, ValueError, OSError):
            goal = "目标结果无法核实，请检查实验记录"
        return (f"任务 {d['id']}｜{view['status_label']}｜累计 {d['rounds']} 轮｜最近成功工具 {last}"
                + (f"｜最近决策 {decision}" if decision else "")
                + (f"｜待核实动作 {pending}" if pending else "")
                + (f"｜后台任务 {jobs}" if jobs else "")
                + (f"｜{goal}" if goal else "")
                + (f"｜{self._recovery()}" if d.get("failures") else "")
                + (f"｜{view['next_action']}" if view["next_action"] else ""))

    def _resume_error(self):
        d = self.data
        if not d or d["state"] in _TERMINAL:
            return "当前项目没有可恢复的任务。"
        if d.get("pending") or d.get("intent"):
            return "上次动作没有完整回执，禁止重放。请先核实现场和执行记录，再取消旧任务并重新规划。"
        if not self.agent._tools_enabled:
            return "当前工具不可用，未恢复。"
        if self._revision() != d["revision"]:
            return "项目需求或方案版本已变化，未恢复。请核对后重新规划。"
        size = d["history_size"]
        if (size > len(self.agent.messages) or stable_hash(self.agent.messages[:size]) != d["history_hash"]
                or self.agent.messages[d["start"]].get("role") != "user"):
            return "当前会话与检查点不匹配，未恢复。请先加载对应会话。"
        jobs = self._jobs()
        self.last_job_states = jobs
        if any(state != "succeeded" for state in jobs.values()):
            return "后台任务尚未成功或无法核实，未恢复。请检查 " + "、".join(f"{k} {v}" for k, v in jobs.items())
        evidence_error = self._verify_background_jobs()
        if evidence_error:
            return f"{evidence_error}，未恢复。请核对运行记录和样本后重试。"
        return None

    def prepare(self, command):
        self._load()
        if not self._definition_matches:
            if command == "/cancel-task" and self.data["state"] not in _TERMINAL:
                with self.store.transaction():
                    run = self.store.get_run(self.data["id"])
                    run.status = "cancelled"
                    run.pause_reason = None
                    run.updated_at = run.finished_at = now_iso()
                    self.store.save_run(run)
                    for step in self.store.list_steps(run.run_id):
                        if step["step_id"] == run.current_step_id:
                            step.update(status="cancelled", finished_at=run.finished_at, error_class="cancelled")
                            self.store.upsert_step(step)
                    self._event("run.finished", f"finished:{run.run_id}", {"status": run.status})
                return "旧版本任务已取消。后台作业独立运行，未被取消。"
            if command != "/task" or self.data["state"] not in _TERMINAL:
                return "工作流定义已变化，禁止恢复旧任务。请核实执行记录后用 /cancel-task 取消并重新规划。"
        if command == "/task-status":
            return self._summary()
        if command == "/cancel-task":
            if not self.data or self.data["state"] in _TERMINAL:
                return "没有待取消的任务。"
            self.data["state"] = "cancelled"
            self._save()
            return self._summary()
        self.resuming = command == "/resume"
        if self.resuming:
            error = self._resume_error()
            if error:
                return error
            if self.data.get("goal_job"):
                report = self._goal_report()
                if not report or self.data.get("failures"):
                    return "目标任务仍有未核实的执行记录，未恢复。请检查 /task-status。"
                self.data["state"] = "finished"
                self._save()
                return report
        elif self.data and self.data["state"] not in _TERMINAL:
            return "当前项目有未完成的任务，请先 /resume 或 /cancel-task。"
        if not self.resuming:
            self.data = {"schema": 2, "id": "task_" + uuid.uuid4().hex[:12], "owner": self.uid,
                         "project_id": self.pid, "rounds": 0,
                         "effects": [], "jobs": [], "start": len(self.agent.messages),
                         "task_budget": empty_usage()}
            self._exists = False
            self._prev_state = None
        self.data.update(state="running", limit=self.limit, segment_rounds=0)
        self.data.pop("pause_reason", None)
        return None

    def begin_round(self):
        self.data["rounds"] += 1
        self.data["segment_rounds"] += 1

    def before_request(self, request):
        if self.agent.current_project_id != self.pid or self.agent.user_id != self.uid:
            raise PermissionError("任务身份或项目已变化")
        request.update(task_id=self.data["id"], round=self.data["rounds"])
        self.decision = dict(request, receipts=[])
        self.data["decisions"] = [*self.data.get("decisions", [])[-15:], self.decision]
        self.checkpoint()
        self._event(
            "decision.request",
            f"decision:{self.data['id']}:{request.get('decision_id')}:request",
            {key: request.get(key) for key in (
                "decision_id", "task_id", "round", "model", "settings_hash", "prompt_hash",
                "context_hash", "tools_hash", "policy_hash", "strategy",
            ) if key in request},
        )
        self.segment_started = True

    def _needs_receipt(self, name):
        return (not self.agent.tool_map[name].readonly or name in DEVICE_ACTIONS
                or name.startswith("mcp__"))

    def check_tool(self, name, arguments):
        if self.handoff:
            return "已暂停等待目标实验核验，本批不再追加操作。"
        if self.uncertain:
            return "前一个操作的回执不确定，已停止执行。"
        if name == "project_open" or arguments.get("project_id") not in (None, "", self.pid):
            return "工程任务只能操作启动时的项目。"
        sid = arguments.get("solution_id")
        if sid:
            try:
                if self.agent.solutions.get(sid, user_id=self.uid).project_id != self.pid:
                    return "工程任务不能操作其他项目的方案。"
            except (ValueError, KeyError):
                return "无法验证方案归属。"
        if self.resuming and name in DEVICE_ACTIONS:
            return "恢复时禁止下发设备动作。请核实现场后单独发起新操作。"
        if not self._needs_receipt(name):
            return None
        signature = stable_hash([name, arguments])
        if signature in self.data["effects"]:
            return "该操作已有成功回执，不允许重复执行。"
        return None

    def before_tool(self, name, arguments):
        veto = self.check_tool(name, arguments)
        if veto:
            return veto
        if not self._needs_receipt(name):
            return None
        self.pending = stable_hash([name, arguments])
        # Write ahead. A crash before the next complete batch must block replay.
        self.data["pending"] = name
        self.data["intent"] = {"action_hash": self.pending, "decision_id": self.decision["decision_id"]}
        self._save()
        self._event(
            "tool.intent",
            f"intent:{self.data['id']}:{self.pending}",
            {"tool": name, "action_hash": self.pending, "decision_id": self.decision["decision_id"]},
        )
        return None

    def after_tool(self, name, arguments, status, result):
        if self.uncertain or self.handoff:
            return
        failures = self.data.setdefault("failures", {})
        try:
            payload = json.loads(result)
        except (ValueError, TypeError):
            payload = None
        job = payload.get("job_id") if isinstance(payload, dict) else None
        submitted = (self.pending and isinstance(job, str) and job
                     and status in ("success", "unverified"))
        if submitted and job not in self.data["jobs"]:
            self.data["jobs"].append(job)
        # A completed inference remains an effect even if its quality gate fails.
        receipt = payload
        if status == "unverified" and isinstance(payload, dict) and "receipt" in payload:
            receipt = payload["receipt"]
        ran = (name == "vision_run" and isinstance(receipt, dict) and receipt.get("status") == "succeeded"
               and receipt.get("run_id"))
        if self.pending and (status == "success" or submitted or ran):
            self.data["effects"].append(self.pending)
        key = name
        if name == "vision_run" and arguments.get("solution_id"):
            key += "/" + stable_hash(arguments["solution_id"])[:12]
        if status == "success":
            failures.pop(key, None)
            self.data.update(last_success=name, last_success_round=self.data["rounds"])
        elif not submitted:
            failures[key] = _failure(status, result)
        entry = dict(tool=name, action_hash=stable_hash([name, arguments]),
                     result_hash=stable_hash(result), status=status)
        if submitted:
            entry["job_id"] = job
            if name == "experiment_start" and arguments.get("goal") is not None:
                from .experiment_workflow import attach_goal_job

                spec = {"id": job, "solution_id": arguments["solution_id"],
                        "evidence_id": arguments["evidence_id"], "goal": arguments["goal"],
                        "budget": arguments["adaptive_budget"]}
                self.data["goal_job"] = attach_goal_job(self.agent, self.pid, self.uid, spec)
                self.data.update(state="paused", pause_reason="job")
                self.handoff = (f"目标实验已提交（{job}），按批准的预算自动推进。"
                                "用 /task-status 查看进度，完成后用 /resume 核对报告。")
        elif name == "experiment_start" and arguments.get("goal") is not None:
            self.data.update(state="paused", pause_reason="tool")
            self.handoff = "目标实验没有有效提交回执，任务已暂停。请核对审批、预检依据和任务记录。"
        self.decision["receipts"].append(entry)
        decision_id = self.decision.get("decision_id")
        receipt_payload = {
            key: entry[key] for key in ("tool", "action_hash", "result_hash", "status", "job_id")
            if key in entry
        }
        self._event(
            "tool.receipt",
            f"receipt:{self.data['id']}:{decision_id}:{entry['action_hash']}:{entry['result_hash']}",
            receipt_payload,
        )
        if submitted:
            self._event(
                "job.submitted",
                f"job:{self.data['id']}:{job}",
                {"job_id": job, "tool": name, "action_hash": entry["action_hash"]},
            )
        elif status != "success":
            self._event(
                "failure.recorded",
                f"failure:{self.data['id']}:{entry['action_hash']}:{entry['result_hash']}",
                {"tool": name, "category": _failure(status, result)},
            )
        if self.pending:
            # A raised handler may already have submitted a physical operation.
            if (result.startswith("工具执行异常")
                    or (name in DEVICE_ACTIONS and not submitted and status == "unverified")
                    or (self.handoff and not submitted and status in ("success", "unverified"))):
                self.handoff = None
                self.uncertain = True
                self.data.update(state="paused", pause_reason="uncertain")
                entry["uncertain"] = True
                self._save()
                return
            # Keep the replay barrier until the entire tool batch and history agree.
            self._save()
        self.pending = None

    def checkpoint(self):
        self.agent.sessions.autosave(self.pid, self.agent.messages, user_id=self.uid)
        self.data.update(history_size=len(self.agent.messages), history_hash=stable_hash(self.agent.messages),
                         revision=self._revision())
        if self.decision and "revision" not in self.decision:
            self.decision["revision"] = self.data["revision"]
        if not self.pending:
            self.data.pop("pending", None)
            self.data.pop("intent", None)
        self._save()

    def pause(self):
        self.data.update(state="paused", pause_reason="round_limit")
        return f"已用完本段 {self.limit} 轮预算，任务暂停。用 /task-status 查看进度，/resume 继续。"

    def run(self, message, invoke, options):
        def reply(text):
            if options.get("on_stream"):
                options["on_stream"](text)
            return text

        command, *tail = message.split(maxsplit=1)
        args = tail[0] if tail else ""
        count = re.fullmatch(r"([+-]?\d+)(?:\s+(.+))?", args, re.S)
        if count and command in {"/task", "/resume"}:
            if len(count[1]) > 3 or not 1 <= int(count[1]) <= self.agent.max_turns:
                return reply(f"每段预算须在 1 到 {self.agent.max_turns} 轮之间。")
            self.limit = int(count[1])
            args = count[2] or ""
        if (command == "/task") != bool(args) or options.get("images"):
            return reply("请用 /task [轮数] 任务描述、/resume [轮数]、/task-status 或 /cancel-task，勿附加图片。")
        self.agent.projects.get(self.pid, owner=self.uid)
        with _exclusive(self.path.with_suffix(".lock")) as locked:
            if not locked:
                return reply("当前项目任务正在其他会话运行。")
            try:
                notice = self.prepare(command)
            except (KeyError, ValueError, OSError, TypeError):
                return reply("无法验证项目或任务检查点，未执行任务。")
            if notice:
                return reply(notice)
            a = self.agent
            a.clear_session_approvals()
            effective, budget_error = effective_segment_limits(
                a.budget_limits, a.task_budget_limits, self._task_budget_usage(),
            )
            if budget_error:
                self.data["state"] = "paused"
                self.data["pause_reason"] = "budget"
                self._save()
                return reply(f"已达到任务预算上限：{budget_error}。任务已暂停，请查看 /task-status。")
            if self.resuming:
                goal = content_text(a.messages[self.data["start"]]["content"])
                args = (f"恢复工程任务 {self.data['id']}。原目标：{goal}\n"
                        f"已核对后台任务：{self.last_job_states}。依据已有回执继续，禁止重放已完成动作。")
            a.task_window = self
            self._budget_base = {k: self._task_budget_usage()[k] for k in empty_usage()}
            original_limits = a.budget.limits
            original_cost = a.budget.task_cost
            a.budget.task_cost = (task_pricing(a.task_budget_limits, a.budget_limits), self._budget_base)
            a.budget.limits = effective
            try:
                answer = invoke(args, **options)
                cancel = options.get("cancel_event")
                if cancel is not None and cancel.is_set():
                    self.data.update(state="paused", pause_reason="stopped")
                elif getattr(a, "budget_stop_reason", None):
                    self.data["state"] = "paused"
                    self.data["pause_reason"] = "budget"
                elif self.data["state"] == "running":
                    if self.data.get("failures"):
                        self.data.update(state="paused", pause_reason="tool")
                        answer += reply("\n任务暂停，仍有未解决的工具调用。" + self._recovery())
                    elif any(s != "succeeded" for s in self._jobs().values()):
                        self.data.update(state="paused", pause_reason="job")
                        answer += reply("\n后台任务尚未确认成功，已保留检查点。请用 /task-status 查看。")
                    else:
                        evidence_error = self._verify_background_jobs()
                        if evidence_error:
                            self.data.update(state="paused", pause_reason="evidence")
                            answer += reply(f"\n{evidence_error}，任务暂停。请核对运行记录后重试。")
                        else:
                            self.data["state"] = "finished"
                            self.data.pop("pause_reason", None)
                return answer
            except Exception:
                self.data.update(state="paused", pause_reason="exception")
                raise
            finally:
                self._sync_budget()
                self._budget_base = None
                a.budget.task_cost = original_cost
                a.budget.limits = original_limits
                a.task_window = None
                a.clear_session_approvals()
                if self.segment_started:
                    self.checkpoint()
