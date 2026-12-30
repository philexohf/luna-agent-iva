"""Parameter experiment goal workflow using the generic durable runtime."""

from __future__ import annotations

from ..engine.workflow import (
    WorkflowDefinition,
    WorkflowNode,
    WorkflowRun,
    WorkflowRuntime,
    WorkflowStore,
)
from .experiments import Experiments

_GOAL_KEY = "experiment_goal"
_GOAL_VERSION = "1"
_DEFINITION: WorkflowDefinition | None = None


def goal_scope(project_id: str) -> str:
    return f"{project_id}:experiment_goal"


def definition() -> WorkflowDefinition:
    global _DEFINITION
    if _DEFINITION is None:
        _DEFINITION = WorkflowDefinition(
            key=_GOAL_KEY,
            version=_GOAL_VERSION,
            entry="wait_job",
            nodes={
                "wait_job": WorkflowNode(
                    id="wait_job", type="task", handler="wait_job", next="verify_goal",
                    config={"job_mode": True},
                ),
                "verify_goal": WorkflowNode(
                    id="verify_goal", type="decision", handler="verify_goal",
                    branches={"met": "end", "missed": "end"},
                ),
                "end": WorkflowNode(id="end", type="end"),
            },
        )
    return _DEFINITION


class ExperimentGoalWorkflow:
    def __init__(self, agent, project_id: str, user_id: str):
        self.agent = agent
        self.pid = project_id
        self.uid = user_id

    def runtime(self) -> WorkflowRuntime:
        store = WorkflowStore(self.agent.projects.base_dir / "workflow.db")
        return WorkflowRuntime(store, definition(), {
            "wait_job": self._wait_job,
            "verify_goal": self._verify_goal,
        })

    def _spec(self, ctx: dict) -> dict:
        metadata = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
        spec = metadata.get("goal_job")
        if not isinstance(spec, dict) or metadata.get("project_id") != self.pid:
            raise ValueError("目标任务记录无效")
        return spec

    def _wait_job(self, ctx: dict) -> dict:
        spec = self._spec(ctx)
        job_id = str(spec.get("id") or "")
        if ctx.get("job_id") and str(ctx["job_id"]) != job_id:
            return {"status": "failed", "error_class": "evidence", "error": "目标任务记录无效"}
        try:
            job = self.agent.jobs.get(job_id, owner=self.uid)
        except KeyError:
            return {"status": "failed", "error_class": "evidence", "error": "任务不存在"}
        if job.kind != "experiment" or job.metadata.get("project_id") != self.pid:
            return {"status": "failed", "error_class": "evidence", "error": "目标任务归属不匹配"}
        if job.status in ("queued", "running"):
            return {"status": "waiting_job", "job_id": job_id}
        if job.status != "succeeded" or not isinstance(job.result, dict):
            return {"status": "failed", "error_class": "execution", "error": "目标实验未成功"}
        return {
            "status": "succeeded",
            "job_id": job_id,
            "output": {"job_id": job_id, "experiment_id": job.result.get("experiment_id")},
        }

    def _verify_goal(self, ctx: dict) -> dict:
        spec = self._spec(ctx)
        try:
            job = self.agent.jobs.get(str(spec["id"]), owner=self.uid)
            if job.kind != "experiment" or job.metadata.get("project_id") != self.pid:
                raise ValueError("目标任务归属不匹配")
            if job.status != "succeeded":
                raise ValueError("目标实验未成功")
            if not isinstance(job.result, dict):
                raise ValueError("缺少实验回执")
            service = Experiments(self.agent.solutions, self.agent.vision, self.uid)
            report = service.get(spec["solution_id"], job.result["experiment_id"])
            search = report["adaptive"]
            goal = search["goal"]
            if (
                report["job_id"] != job.id
                or report["context"]["project_id"] != self.pid
                or search["evidence_id"] != spec["evidence_id"]
                or search["budget"] != spec["budget"]
                or goal != job.result.get("goal")
                or {k: goal[k] for k in ("max_fn", "max_fp")} != spec["goal"]
            ):
                raise ValueError("目标与实验记录不匹配")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return {"status": "failed", "error_class": "evidence", "error": str(exc) or "目标核验失败"}
        outcome = "达成" if goal["met"] else "未达成"
        text = (
            f"回归目标{outcome}，保留结果漏检 {goal['fn']} 张（上限 {goal['max_fn']}），"
            f"误检 {goal['fp']} 张（上限 {goal['max_fp']}）。候选用量 {search['used']}/{search['budget']}。"
            f"{search['stop']}。未自动采用参数。实验 {report['id']}"
        )
        return {
            "status": "succeeded",
            "branch": "met" if goal["met"] else "missed",
            "output": {
                "report": text,
                "met": bool(goal["met"]),
                "experiment_id": report["id"],
                "goal": goal,
            },
        }

    def attach(self, spec: dict) -> dict:
        runtime = self.runtime()
        metadata = {"project_id": self.pid, "goal_job": dict(spec)}
        run = runtime.create(self.uid, goal_scope(self.pid), metadata=metadata)
        runtime.advance(run.run_id)
        return {**spec, "workflow_run_id": run.run_id}

    def report(self, spec: dict) -> str | None:
        runtime = self.runtime()
        run_id = str(spec.get("workflow_run_id") or "")
        if not run_id:
            raise ValueError("缺少目标工作流记录")
        run: WorkflowRun = runtime.advance(run_id)
        if run.status == "finished":
            # Evidence may be modified after the workflow finished; re-verify on read.
            verified = self._verify_goal({"metadata": run.metadata})
            if verified.get("status") != "succeeded":
                raise ValueError(str(verified.get("error") or "目标核验失败"))
            output = verified.get("output") or {}
            text = output.get("report") if isinstance(output, dict) else None
            if not isinstance(text, str) or not text:
                raise ValueError("缺少目标核验报告")
            return text
        if run.status in ("waiting_job", "running"):
            return None
        raise ValueError(f"目标工作流未核实: {run.status}")


def attach_goal_job(agent, project_id: str, user_id: str, spec: dict) -> dict:
    return ExperimentGoalWorkflow(agent, project_id, user_id).attach(spec)


def goal_report(agent, project_id: str, user_id: str, spec: dict) -> str | None:
    return ExperimentGoalWorkflow(agent, project_id, user_id).report(spec)
