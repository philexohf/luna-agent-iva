"""Per-kind evidence verification for completed background jobs."""

from __future__ import annotations

import re

from .evaluation import verify_snapshot
from .experiments import Experiments
from .runs import inspection_scope
from .training import TrainingService
from .util import file_sha256


def _result(job) -> dict:
    if not isinstance(job.result, dict):
        raise ValueError("后台任务缺少结构化结果")
    return job.result


def _metadata(job) -> dict:
    return job.metadata if isinstance(job.metadata, dict) else {}


def _verify_vision(agent, job, project_id: str, user_id: str) -> dict:
    result = job.result if isinstance(job.result, dict) else {}
    metadata = _metadata(job)
    run_id = str(result.get("run_id") or "")
    binding = metadata.get("binding") if isinstance(metadata.get("binding"), dict) else None
    if binding is None and not run_id:
        return {"verified": True, "kind": "vision_run", "legacy": True}
    if not run_id:
        raise ValueError("后台视觉检测缺少 run_id")
    expected = binding if binding is not None else metadata
    record = agent.vision.verify_background_run(
        run_id, project_id=project_id, user_id=user_id, expected=expected,
    )
    return {
        "verified": True,
        "kind": "vision_run",
        "run_id": record.id,
        "input_hash": record.input_hash,
        "model_hash": record.model_hash,
        "spec_hash": record.spec_hash,
    }


def _verify_experiment(agent, job, project_id: str, user_id: str) -> dict:
    result = _result(job)
    metadata = _metadata(job)
    experiment_id = str(result.get("experiment_id") or "")
    solution_id = str(metadata.get("solution_id") or "")
    if not experiment_id or not solution_id:
        raise ValueError("实验任务缺少实验或方案标识")
    solution = agent.solutions.get(solution_id, user_id=user_id)
    if solution.project_id != project_id:
        raise ValueError("实验任务方案归属不匹配")
    service = Experiments(agent.solutions, agent.vision, user_id)
    report = service.get(solution_id, experiment_id)
    if report.get("job_id") != job.id:
        raise ValueError("实验报告与任务不匹配")
    context = report.get("context")
    if not isinstance(context, dict) or context.get("project_id") != project_id or context.get("solution_id") != solution_id:
        raise ValueError("实验报告上下文不匹配")
    for key in ("version", "spec_hash", "model_id", "model_hash", "truth_hash", "size"):
        if key in metadata and context.get(key) != metadata.get(key):
            raise ValueError(f"实验报告与提交绑定不一致: {key}")
    current, labels, bindings, _, _ = service._inputs(solution_id)
    if current != context:
        raise ValueError("方案、模型或回归集已变化，请重新实验")
    if report.get("adaptive") and report["adaptive"]["scope"] != inspection_scope(
            agent.projects.get(project_id, owner=user_id).spec):
        raise ValueError("实验工况已变化")
    if "recommended" in result and report.get("recommended") != result.get("recommended"):
        raise ValueError("实验推荐结果与报告不匹配")
    if "goal" in metadata:
        adaptive = report.get("adaptive")
        if not isinstance(adaptive, dict) or not isinstance(adaptive.get("goal"), dict):
            raise ValueError("目标实验缺少目标核验")
        if "goal" in result and result.get("goal") != adaptive.get("goal"):
            raise ValueError("实验目标结果与报告不匹配")
        limits = metadata.get("goal")
        if isinstance(limits, dict) and any(
            adaptive["goal"].get(key) != limits.get(key) for key in ("max_fn", "max_fp")
        ):
            raise ValueError("实验目标上限与提交绑定不匹配")
    rows = report.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("实验报告缺少试跑记录")
    run_ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("实验试跑记录格式非法")
        run_id = row.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("实验试跑记录缺少 run_id")
        try:
            run, snapshot = service._score(current, run_id, labels, bindings, row["params"])
        except (KeyError, ValueError) as exc:
            raise ValueError("实验运行记录缺失或与试跑依据不匹配") from exc
        if run.project_id != project_id or run.status != "succeeded":
            raise ValueError("实验运行记录不可核验")
        if snapshot["id"] != row.get("evaluation_id"):
            raise ValueError("实验评估依据已变化")
        verify_snapshot(agent.vision.projects, run, user_id, snapshot)
        run_ids.add(run_id)
    decision = report.get("decision")
    if not isinstance(decision, dict) or decision.get("run_id") not in run_ids:
        raise ValueError("实验决策记录不匹配")
    return {
        "verified": True,
        "kind": "experiment",
        "experiment_id": experiment_id,
        "solution_id": solution_id,
        "recommended": report.get("recommended"),
    }


def _verify_training(agent, job, project_id: str, user_id: str) -> dict:
    result = _result(job)
    metadata = _metadata(job)
    training_id = str(result.get("id") or "")
    dataset_id = str(metadata.get("dataset_id") or "")
    if not training_id or not dataset_id:
        raise ValueError("训练任务缺少训练或数据集标识")
    service = TrainingService(agent.projects, project_id, user_id)
    record = service._get("training", training_id)
    if record.get("project_id") != project_id or record.get("job_id") != job.id:
        raise ValueError("训练记录归属或任务不匹配")
    if record.get("dataset_id") != dataset_id:
        raise ValueError("训练记录数据集不匹配")
    if metadata.get("backend") is not None and record.get("backend") != metadata.get("backend"):
        raise ValueError("训练后端与提交绑定不一致")
    if metadata.get("epochs") is not None and record.get("epochs") != metadata.get("epochs"):
        raise ValueError("训练轮次与提交绑定不一致")
    dataset = service._get("dataset", dataset_id)
    if dataset.get("project_id") != project_id:
        raise ValueError("训练数据集归属不匹配")
    digest = record.get("checkpoint_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("训练权重摘要非法")
    weights = service.root / "weights" / f"{digest}.pt"
    if not weights.is_file() or file_sha256(weights) != digest:
        raise ValueError("训练权重文件缺失或校验失败")
    return {
        "verified": True,
        "kind": "training",
        "training_id": training_id,
        "dataset_id": dataset_id,
        "checkpoint_sha256": digest,
    }


def _verify_joint_review(agent, job, project_id: str, user_id: str) -> dict:
    result = _result(job)
    metadata = _metadata(job)
    solution_id = str(metadata.get("solution_id") or "")
    evidence_id = str(metadata.get("evidence_id") or "")
    if not solution_id or not evidence_id:
        raise ValueError("联审任务缺少方案或证据标识")
    solution = agent.solutions.get(solution_id, user_id=user_id)
    if solution.project_id != project_id:
        raise ValueError("联审方案归属不匹配")
    if result.get("evidence_id") != evidence_id:
        raise ValueError("联审结果与提交证据不一致")
    run_id = str(result.get("run_id") or "")
    version = result.get("version")
    if not run_id or not isinstance(version, int):
        raise ValueError("联审结果缺少运行或版本信息")
    try:
        run = agent.vision.get_run(run_id, user_id=user_id)
    except (KeyError, ValueError) as exc:
        raise ValueError("联审运行记录不存在") from exc
    if (run.project_id != project_id or run.status != "succeeded"
            or run.solution_id != solution_id or run.solution_version != version):
        raise ValueError("联审运行记录不可核验")
    roles = result.get("roles")
    if (not isinstance(roles, list) or len(roles) != 4
            or any(not isinstance(role, dict) or not isinstance(role.get("name"), str) for role in roles)):
        raise ValueError("联审角色结果不完整")
    plan = result.get("plan")
    if (not isinstance(plan, dict) or not isinstance(plan.get("checks"), list)
            or not isinstance(plan.get("steps"), list) or not isinstance(result.get("decision"), str)):
        raise ValueError("联审计划结果不完整")
    service = Experiments(agent.solutions, agent.vision, user_id)
    current = service.review(solution_id)
    if current.get("evidence_id") != evidence_id:
        raise ValueError("联审证据已变化")
    return {
        "verified": True,
        "kind": "joint_review",
        "evidence_id": evidence_id,
        "solution_id": solution_id,
        "run_id": run_id,
        "version": version,
    }


def verify_job_evidence(agent, job, *, project_id: str, user_id: str) -> dict:
    """Verify one completed job; unknown job kinds keep status-only semantics."""
    kind = str(getattr(job, "kind", "") or "")
    if kind == "vision_run":
        return _verify_vision(agent, job, project_id, user_id)
    if kind == "experiment":
        return _verify_experiment(agent, job, project_id, user_id)
    if kind == "training":
        return _verify_training(agent, job, project_id, user_id)
    if kind == "joint_review":
        return _verify_joint_review(agent, job, project_id, user_id)
    return {"verified": True, "kind": kind, "status_only": True}
