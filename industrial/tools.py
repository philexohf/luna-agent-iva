"""工业领域工具定义与组合工厂。"""

from __future__ import annotations

import hashlib
import json
import platform
import uuid
from pathlib import Path
from typing import Any, Callable

from ..engine.jobs import JobManager
from ..engine.tools import ApprovalTier, CostHint, CostTier, Tool, is_tool_approved, make_engine_tools
from ..engine.uploads import DOCX_EXT, PDF_EXT, TEXT_EXTS, extract_text, is_binary_head, read_upload_handler
from .acquisition import AcquisitionService
from .calc import math_calc as _math_calc, run_python_code as _run_python_code
from .deployment import DeploymentService
from .diagnostics import DiagnosticsService
from .export_scripts import ULTRALYTICS_STANDALONE_SCRIPT
from .feedback import FeedbackStore
from . import joint_review, review_routing
from .experiments import Experiments
from .decision import ThresholdSession
from .training import TrainingService
from .knowledge import KnowledgeService
from .mcp.client import MCPManager
from .requirements import assess_requirements
from .trigger import TriggerService
from .project import ProjectStore
from .render import render_handler
from .runs import RunStore
from .skills import SkillStore
from .solution import SolutionStore
from .util import (
    FAILED_DENY,
    FAILED_EXEC,
    FAILED_PREFIX,
    atomic_write_json,
    atomic_write_text,
    deep_merge,
    file_sha256,
    now_iso,
    resolve_within,
    stable_hash,
)
from .vision.runner import PARAM_DEFAULTS, ULTRALYTICS_FRAMEWORKS, VisionError, VisionRunner, normalize_params, verified_run
from .vision.batch import batch_report

_FREE = CostHint(CostTier.FREE, note="本地只读或纯计算")
_CHEAP = CostHint(CostTier.CHEAP, note="短时本地操作")
_GPU = CostHint(CostTier.GPU, note="批量推理占用加速设备")


def _fail(message: str) -> str:
    text = str(message)
    if text.startswith(FAILED_PREFIX) or text.startswith(FAILED_EXEC) or text.startswith(FAILED_DENY):
        return text
    return f"{FAILED_PREFIX}{text}"


class ToolContext:
    def __init__(
        self,
        *,
        projects: ProjectStore,
        solutions: SolutionStore,
        runs: RunStore,
        vision_runner: VisionRunner,
        mcp_manager: MCPManager | None,
        job_manager: JobManager | None,
        acquisition_service: AcquisitionService | None,
        trigger_service: TriggerService | None,
        knowledge_service: KnowledgeService | None,
        skill_store: SkillStore | None,
        feedback_store: FeedbackStore | None,
        diagnostics_service: DiagnosticsService | None,
        deployment_service: DeploymentService | None,
        ask_user: Callable[[str, list[str]], str] | None,
        user_id: str,
        confirm: Callable[[str, dict[str, Any]], bool] | None,
        get_current_project: Callable[[], str | None],
        set_current_project: Callable[[str], None] | None,
        project_root: str,
        emit_trace: Callable[[str, str, dict[str, Any] | None], None] | None = None,
    ):
        self.projects = projects
        self.solutions = solutions
        self.runs = runs
        self.vision = vision_runner
        self.mcp = mcp_manager
        self.jobs = job_manager
        self.acquisition = acquisition_service
        self.trigger = trigger_service
        self.knowledge = knowledge_service
        self.skills = skill_store
        self.feedback = feedback_store
        self.diagnostics = diagnostics_service
        self.deployment = deployment_service
        self.ask_user = ask_user
        self.user_id = user_id
        self.confirm = confirm
        self.get_current_project = get_current_project
        self.set_current_project = set_current_project
        self.project_root = project_root
        self.emit_trace = emit_trace

    def pid(self, args: dict[str, Any], *, required: bool = True) -> str | None:
        pid = str(args.get("project_id") or self.get_current_project() or "").strip()
        if not pid and required:
            raise ValueError("当前未打开项目，请先调用 project_open 或传入 project_id")
        return pid or None

    def approve(self, name: str, args: dict[str, Any]) -> str | None:
        if is_tool_approved(name, args):
            return None
        if self.confirm is None:
            return f"{FAILED_DENY} 未配置审批回调，默认拒绝"
        try:
            ok = self.confirm(name, args)
        except Exception as exc:  # noqa: BLE001
            return f"{FAILED_DENY} 审批回调异常，默认拒绝: {exc}"
        if not ok:
            return f"{FAILED_DENY} 用户拒绝了操作: {name}"
        return None

    def trace(self, event_type: str, summary: str, detail: dict[str, Any] | None = None) -> None:
        if self.emit_trace is not None:
            try:
                self.emit_trace(event_type, summary, detail)
            except Exception:  # noqa: BLE001
                pass


def _safe(fn: Callable[[dict[str, Any]], str]) -> Callable[[dict[str, Any]], str]:
    def wrapper(args: dict[str, Any]) -> str:
        try:
            return fn(args)
        except ValueError as exc:
            return _fail(str(exc))
        except KeyError as exc:
            return _fail(f"不存在: {exc.args[0] if exc.args else exc}")
        except FileNotFoundError as exc:
            return _fail(f"文件不存在: {exc}")
        except Exception as exc:  # noqa: BLE001
            return f"{FAILED_EXEC} {type(exc).__name__}: {exc}"

    return wrapper


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def make_tools(
    *,
    projects: ProjectStore,
    solutions: SolutionStore,
    runs: RunStore,
    vision_runner: VisionRunner,
    mcp_manager: MCPManager | None = None,
    job_manager: JobManager | None = None,
    acquisition_service: AcquisitionService | None = None,
    trigger_service: TriggerService | None = None,
    knowledge_service: KnowledgeService | None = None,
    skill_store: SkillStore | None = None,
    feedback_store: FeedbackStore | None = None,
    diagnostics_service: DiagnosticsService | None = None,
    deployment_service: DeploymentService | None = None,
    ask_user: Callable[[str, list[str]], str] | None = None,
    todo_list: Any = None,
    user_id: str = "default",
    confirm: Callable[[str, dict[str, Any]], bool] | None = None,
    get_current_project: Callable[[], str | None] | None = None,
    set_current_project: Callable[[str], None] | None = None,
    project_root: str | None = None,
    include_engine: bool = True,
    delegate: Callable | None = None,
    review_llm=None,
    inspection_guard: Callable | None = None,
    thresholds: ThresholdSession | None = None,
) -> list[Tool]:
    ctx = ToolContext(
        projects=projects,
        solutions=solutions,
        runs=runs,
        vision_runner=vision_runner,
        mcp_manager=mcp_manager,
        job_manager=job_manager,
        acquisition_service=acquisition_service,
        trigger_service=trigger_service,
        knowledge_service=knowledge_service,
        skill_store=skill_store,
        feedback_store=feedback_store,
        diagnostics_service=diagnostics_service,
        deployment_service=deployment_service,
        ask_user=ask_user,
        user_id=user_id,
        confirm=confirm,
        get_current_project=get_current_project or (lambda: None),
        set_current_project=set_current_project,
        project_root=project_root or str(projects.base_dir),
    )

    def project_list(args: dict[str, Any]) -> str:
        items = [p.to_dict() for p in projects.list(owner=user_id)]
        return _json({"projects": items, "current_project_id": ctx.get_current_project()})

    def project_create(args: dict[str, Any]) -> str:
        denied = ctx.approve("project_create", args)
        if denied:
            return denied
        project = projects.create(
            args["name"],
            args.get("spec") if isinstance(args.get("spec"), dict) else {},
            owner=user_id,
        )
        return _json({"ok": True, "project": project.to_dict()})

    def project_open(args: dict[str, Any]) -> str:
        pid = str(args.get("project_id") or "").strip()
        if not pid:
            return _fail("缺少 project_id")
        project = projects.get(pid, owner=user_id)
        denied = ctx.approve("project_open", args)
        if denied:
            return denied
        if set_current_project is None:
            return f"{FAILED_EXEC} 装配层未提供项目切换接缝"
        set_current_project(pid)
        memory = projects.read_memory(pid, owner=user_id)
        ctx.trace("project.open", pid, {"project_id": pid})
        return _json({
            "ok": True,
            "project": project.to_dict(),
            "card": project.card(),
            "memory": memory,
        })

    def project_update(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        patch = args.get("patch")
        if not isinstance(patch, dict):
            return _fail("patch 应为对象")
        if inspection_guard:
            inspection_guard("project_update", args)
        denied = ctx.approve("project_update", args)
        if denied:
            return denied
        project = projects.update_spec(pid, patch, owner=user_id)
        return _json({"ok": True, "project": project.to_dict()})

    def project_memory_read(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        text = projects.read_memory(pid, owner=user_id)
        return _json({"project_id": pid, "memory": text})

    def project_memory_append(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        section = str(args.get("section") or "").strip()
        text = str(args.get("text") or "").strip()
        if not text:
            return _fail("text 不能为空")
        denied = ctx.approve("project_memory_append", args)
        if denied:
            return denied
        content = projects.update_memory(pid, section, text, owner=user_id, mode="append")
        return _json({"ok": True, "project_id": pid, "section": section, "memory": content})

    def mcp_servers(args: dict[str, Any]) -> str:
        if mcp_manager is None:
            return _json({"servers": []})
        servers = []
        for server in mcp_manager.servers():
            servers.append({
                "id": server.id,
                "name": server.name,
                "url": server.url,
                "transport": server.transport,
                "enabled": server.enabled,
                "allow": server.allow,
                "available": mcp_manager.is_available(server.id) if server.enabled else False,
            })
        return _json({"servers": servers})

    def mcp_test(args: dict[str, Any]) -> str:
        sid = str(args.get("server_id") or "").strip()
        if not sid:
            return _fail("缺少 server_id")
        if mcp_manager is None:
            return f"{FAILED_EXEC} MCP 管理器未装配"
        denied = ctx.approve("mcp_test", args)
        if denied:
            return denied
        return _json(mcp_manager.test_connection(sid))

    def vision_models(args: dict[str, Any]) -> str:
        return _json({"models": vision_runner.models()})

    def vision_run(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        model_id = str(args.get("model_id") or "").strip()
        images = args.get("images")
        if not model_id:
            return _fail("缺少 model_id")
        if not isinstance(images, list) or not images:
            return _fail("images 必须是非空数组")
        params = args.get("params") if isinstance(args.get("params"), dict) else None
        device = str(args.get("device") or "auto")
        if inspection_guard:
            inspection_guard("vision_run", args)
        denied = ctx.approve("vision_run", args)
        if denied:
            return denied
        if args.get("background"):
            if job_manager is None:
                return f"{FAILED_EXEC} 后台任务未装配，无法后台执行"
            image_list = [str(x) for x in images]
            _sid = args.get("solution_id") or None
            _sver = args.get("solution_version")
            _seed = args.get("seed")
            try:
                binding = vision_runner.resolve_binding(
                    model_id=model_id, images=image_list, params=params, project_id=pid,
                    user_id=user_id, solution_id=_sid, solution_version=_sver, seed=_seed, device=device,
                )
            except VisionError as exc:
                return _fail(f"无法绑定后台检测输入: {exc}")

            def _task(job_ctx: Any) -> dict[str, Any]:
                run_id = vision_runner.run(
                    model_id=model_id,
                    images=image_list,
                    params=params,
                    project_id=pid,
                    user_id=user_id,
                    solution_id=_sid,
                    solution_version=_sver,
                    seed=_seed,
                    device=device,
                    cancel_event=job_ctx.cancel_event,
                )
                record = vision_runner.get_run(run_id, user_id=user_id)
                if record.status != "succeeded":
                    raise VisionError(f"后台检测未成功: {record.status}")
                job_ctx.update(progress=1.0, message=f"run_id={run_id}")
                return {
                    "run_id": run_id,
                    "status": record.status,
                    "input_hash": record.input_hash,
                    "model_hash": record.model_hash,
                    "spec_hash": record.spec_hash,
                }

            job = job_manager.submit(
                _task,
                owner=user_id,
                kind="vision_run",
                metadata={
                    "project_id": pid,
                    "model_id": binding["model_id"],
                    "images": len(image_list),
                    "binding": binding,
                },
            )
            return _json({"ok": True, "job_id": job.id, "status": job.status, "run_id": None})
        run_id = vision_runner.run(
            model_id=model_id,
            images=[str(x) for x in images],
            params=params,
            project_id=pid,
            user_id=user_id,
            solution_id=args.get("solution_id") or None,
            solution_version=args.get("solution_version"),
            device=device,
            seed=args.get("seed"),
        )
        record = vision_runner.get_run(run_id, user_id=user_id)
        return _json({
            "ok": True,
            "run_id": record.id,
            "status": record.status,
            "model_id": record.model_id,
            "model_hash": record.model_hash,
            "input_hash": record.input_hash,
            "spec_hash": record.spec_hash,
            "metrics": record.metrics,
            "results": [
                {
                    "file": item.get("file"),
                    "score": item.get("score"),
                    "verdict": item.get("verdict"),
                    "defect_count": len(item.get("defects") or []),
                }
                for item in record.results
            ],
        })

    def vision_overlay(args: dict[str, Any]) -> str:
        run_id = str(args.get("run_id") or "").strip()
        if not run_id:
            return _fail("缺少 run_id")
        paths = vision_runner.overlay(run_id, user_id=user_id)
        return _json({"ok": True, "run_id": run_id, "overlays": paths})

    def vision_metrics(args: dict[str, Any]) -> str:
        run_id = str(args.get("run_id") or "").strip()
        if not run_id:
            return _fail("缺少 run_id")
        return _json(vision_runner.metrics(run_id, truth_path=args.get("truth_path"), user_id=user_id))

    def solution_create(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        name = str(args.get("name") or "").strip()
        if not name:
            return _fail("方案名称不能为空")
        spec = args.get("spec") if isinstance(args.get("spec"), dict) else {}
        if inspection_guard:
            inspection_guard("solution_create", args)
        denied = ctx.approve("solution_create", args)
        if denied:
            return denied
        solution = solutions.create(pid, name, spec, user_id=user_id)
        return _json({"ok": True, "solution": solution.to_dict()})

    def solution_list(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        items = [item.to_dict() for item in solutions.list(pid, user_id=user_id)]
        return _json({"project_id": pid, "solutions": items})

    def solution_get(args: dict[str, Any]) -> str:
        sid = str(args.get("solution_id") or "").strip()
        if not sid:
            return _fail("缺少 solution_id")
        solution = solutions.get(sid, user_id=user_id)
        version = solution.version
        spec, spec_hash = {}, ""
        if version > 0:
            ver = solutions.get_version(sid, version, user_id=user_id)
            spec, spec_hash = ver.spec, ver.spec_hash
        return _json({
            "solution": solution.to_dict(),
            "spec": spec,
            "spec_hash": spec_hash,
            "versions": [v.version for v in solutions.list_versions(sid, user_id=user_id)],
            "artifacts": [a.to_dict() for a in solutions.list_artifacts(sid, user_id=user_id)],
        })

    def solution_compare(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        items = solutions.list(pid, user_id=user_id)
        rows: list[dict[str, Any]] = []
        for s in items:
            spec: dict[str, Any] = {}
            if s.version > 0:
                try:
                    spec = solutions.get_version(s.id, s.version, user_id=user_id).spec
                except KeyError:
                    spec = {}
            comp = spec.get("comparison") if isinstance(spec.get("comparison"), dict) else {}
            rows.append({
                "solution_id": s.id,
                "name": s.name,
                "version": s.version,
                "status": s.status,
                "title": str(comp.get("title") or s.name),
                "cost": str(comp.get("cost") or spec.get("cost") or "未说明"),
                "risk": str(comp.get("risk") or spec.get("risk") or "未说明"),
                "validation": str(comp.get("validation") or spec.get("validation") or "未说明"),
                "recommended": bool(comp.get("recommended", False)),
                "summary": str(comp.get("summary") or ""),
            })
        lines = ["| 方案 | 代价 | 风险 | 验证方式 | 推荐 |", "|---|---|---|---|---|"]
        for r in rows:
            lines.append(
                f"| {r['title']} ({r['solution_id']} v{r['version']}) | {r['cost']} | {r['risk']} | "
                f"{r['validation']} | {'★ 推荐' if r['recommended'] else ''} |"
            )
        return _json({"project_id": pid, "proposals": rows, "table": "\n".join(lines)})

    def solution_apply(args: dict[str, Any]) -> str:
        sid = str(args.get("solution_id") or "").strip()
        patch = args.get("patch")
        if not sid:
            return _fail("缺少 solution_id")
        if not isinstance(patch, dict):
            return _fail("patch 应为对象")
        before_approval = solutions.get(sid, user_id=user_id).version
        denied = ctx.approve("solution_apply", args)
        if denied:
            return denied
        expected = inspection_guard("solution_apply", args) if inspection_guard else None
        record = solutions.apply(sid, patch, reason=str(args.get("reason") or ""), user_id=user_id,
                                 expected_version=before_approval if expected is None else expected)
        return _json({"ok": True, "version": record.to_dict()})

    def solution_diff(args: dict[str, Any]) -> str:
        sid = str(args.get("solution_id") or "").strip()
        if not sid:
            return _fail("缺少 solution_id")
        try:
            v1 = int(args["v1"])
            v2 = int(args["v2"])
        except (KeyError, TypeError, ValueError):
            return _fail("v1/v2 应为整数")
        return _json({"solution_id": sid, "v1": v1, "v2": v2, "changes": solutions.diff(sid, v1, v2, user_id=user_id)})

    def solution_rollback(args: dict[str, Any]) -> str:
        sid = str(args.get("solution_id") or "").strip()
        if not sid:
            return _fail("缺少 solution_id")
        try:
            version = int(args["version"])
        except (KeyError, TypeError, ValueError):
            return _fail("version 应为整数")
        before_approval = solutions.get(sid, user_id=user_id).version
        denied = ctx.approve("solution_rollback", args)
        if denied:
            return denied
        record = solutions.rollback(sid, version, user_id=user_id, reason=str(args.get("reason") or ""),
                                    expected_version=before_approval)
        return _json({"ok": True, "version": record.to_dict()})

    def solution_preview(args: dict[str, Any]) -> str:
        sid = str(args.get("solution_id") or "").strip()
        if not sid:
            return _fail("缺少 solution_id")
        solution = solutions.get(sid, user_id=user_id)
        version_num = int(args.get("version") or solution.version)
        ver = solutions.get_version(sid, version_num, user_id=user_id)
        related_runs = runs.by_solution(solution.project_id, sid, user_id=user_id)
        latest = verified_run(runs, vision_runner.registry, solution.project_id, ver, user_id)
        overlays: list[str] = []
        if latest is not None and latest.results:
            try:
                overlays = vision_runner.overlay(latest.id, user_id=user_id)
            except Exception:  # noqa: BLE001
                overlays = []
        return _json({
            "ok": True,
            "solution": solution.to_dict(),
            "version": version_num,
            "spec": ver.spec,
            "spec_hash": ver.spec_hash,
            "recent_runs": [
                {
                    "run_id": r.id,
                    "status": r.status,
                    "model_id": r.model_id,
                    "input_hash": r.input_hash,
                    "metrics": r.metrics,
                    "finished_at": r.finished_at,
                }
                for r in related_runs[:10]
            ],
            "latest_run": latest.to_dict() if latest else None,
            "overlays": overlays,
            "artifacts": [a.to_dict() for a in solutions.list_artifacts(sid, user_id=user_id)],
            "verified": bool(latest and latest.status == "succeeded"),
            "checklist": [
                "确认模型与参数来自已执行的 RunRecord",
                "确认判定口径与业务一致",
                "确认导出产物包含模型哈希与输入哈希",
            ],
        })

    def _standalone_script_text() -> str:
        return _STANDALONE_SCRIPT

    def solution_export(args: dict[str, Any]) -> str:
        sid = str(args.get("solution_id") or "").strip()
        if not sid:
            return _fail("缺少 solution_id")
        solution = solutions.get(sid, user_id=user_id)
        version_num = int(args.get("version") or solution.version)
        ver = solutions.get_version(sid, version_num, user_id=user_id)
        options = args.get("options") if isinstance(args.get("options"), dict) else {}
        denied = ctx.approve("solution_export", args)
        if denied:
            return denied
        spec = ver.spec
        model_cfg = spec.get("model") if isinstance(spec.get("model"), dict) else {}
        model_id = str(model_cfg.get("id") or options.get("model_id") or "builtin-anomaly-v1")
        model = vision_runner.registry.get(model_id)
        if not model.available():
            return _fail(f"模型不可用，无法导出: {model_id}")
        is_ultra = model.framework in ULTRALYTICS_FRAMEWORKS
        if model.framework != "builtin" and not is_ultra:
            return f"{FAILED_EXEC} 当前仅支持导出 builtin / ultralytics 模型的独立脚本包（{model.framework} 暂未支持）"
        raw_params = spec.get("params") if isinstance(spec.get("params"), dict) else {}
        params = normalize_params(raw_params, model.framework)
        selected = [str(x) for x in options["images"]] if isinstance(options.get("images"), list) else None
        latest = verified_run(runs, vision_runner.registry, solution.project_id, ver, user_id, model_id, selected)
        images = []
        if latest is not None:
            images = [item["file"] for item in latest.input_manifest]
        if selected is not None:
            images = selected
        export_id = f"exp_{uuid.uuid4().hex[:10]}"
        sdir = solutions.solution_dir(sid, user_id=user_id)
        package_dir = sdir / "artifacts" / f"v{version_num}" / export_id
        package_dir.mkdir(parents=True, exist_ok=True)
        weights_meta: list[dict[str, Any]] = []
        model_meta: dict[str, Any] = {"id": model.id, "model_hash": model.model_hash(), "framework": model.framework}
        if is_ultra:
            src = Path(model.path)
            if not src.is_file():
                return _fail(f"模型权重文件不存在: {model.path}")
            (package_dir / "model").mkdir(parents=True, exist_ok=True)
            dst = package_dir / "model" / src.name
            import shutil

            shutil.copy2(src, dst)
            digest = file_sha256(dst)
            if digest != model_meta["model_hash"] or (latest and latest.model_hash != digest):
                return _fail("导出期间模型权重发生变化，请重新验证")
            model_meta["weights_path"] = f"model/{src.name}"
            weights_meta.append({"file": f"model/{src.name}", "sha256": digest, "source": str(src)})
        config = {
            "solution_id": sid,
            "version": version_num,
            "spec_hash": ver.spec_hash,
            "model": model_meta,
            "params": params,
            "images": images,
            "device": (latest.device if latest is not None else "cpu"),
            "created_at": now_iso(),
        }
        atomic_write_json(package_dir / "config.json", config)
        script_path = package_dir / "run_inspect.py"
        atomic_write_text(script_path, ULTRALYTICS_STANDALONE_SCRIPT if is_ultra else _standalone_script_text())
        req_lines = ["Pillow>=9.0", "numpy>=1.21"]
        if is_ultra:
            req_lines = ["torch>=2.2", "torchvision>=0.17", "ultralytics>=8.2", "Pillow>=9.0", "numpy>=1.21"]
        atomic_write_text(package_dir / "requirements.txt", "\n".join(req_lines) + "\n")
        manifest = {
            "solution": solution.to_dict(),
            "version": version_num,
            "spec_hash": ver.spec_hash,
            "model": model_meta,
            "model_hash": model.model_hash(),
            "weights": weights_meta,
            "source_run_id": latest.id if latest else None,
            "source_input_hash": latest.input_hash if latest else None,
            "verified_by_run": bool(latest and latest.status == "succeeded"),
            "artifacts": [],
        }
        truth_metrics: dict[str, Any] | None = None
        truth_path = spec.get("truth_path")
        if latest is not None and isinstance(truth_path, str) and truth_path.strip():
            try:
                truth_metrics = vision_runner.metrics(latest.id, truth_path=truth_path.strip(), user_id=user_id)
            except Exception:  # noqa: BLE001
                truth_metrics = None
        report_lines = [
            f"# 方案导出报告：{solution.name}",
            "",
            f"- 方案：{sid}",
            f"- 版本：v{version_num}",
            f"- spec_hash：{ver.spec_hash}",
            f"- 模型：{model.id}（{model.model_hash()}）",
            f"- 参数：{json.dumps(params, ensure_ascii=False, sort_keys=True)}",
            f"- 来源执行记录：{latest.id if latest else '无（未经验证）'}",
            f"- 输入哈希：{latest.input_hash if latest else '无'}",
            "",
            "## 执行记录摘要",
        ]
        if latest is None:
            report_lines.append("- 尚无执行记录：方案未经验证。")
        else:
            report_lines.append(f"- 状态：{latest.status}")
            report_lines.append(f"- 指标：{json.dumps(latest.metrics, ensure_ascii=False, sort_keys=True)}")
            if truth_metrics is not None:
                report_lines.append(
                    f"- 真值评估：matched={truth_metrics.get('matched')} "
                    f"precision={truth_metrics.get('precision')} recall={truth_metrics.get('recall')} "
                    f"accuracy={truth_metrics.get('accuracy')}"
                )
            report_lines.extend(["", "## 逐图结果", "| 文件 | 判定 | 分数 | 缺陷数 |", "|---|---|---|---|"])
            for item in latest.results:
                report_lines.append(
                    f"| {item.get('file')} | {item.get('verdict')} | {item.get('score')} | "
                    f"{len(item.get('defects') or [])} |"
                )
        report_lines.extend([
            "",
            "## 导出前检查",
            "- 判定与参数必须来自 RunRecord；未验证方案不得直接用于生产。",
            "- 图片清单与工作区路径需随包提供。",
        ])
        report_path = package_dir / "report.md"
        atomic_write_text(report_path, "\n".join(report_lines) + "\n")
        artifact_script = solutions.record_artifact(sid, version_num, "script", str(script_path), user_id=user_id)
        artifact_report = solutions.record_artifact(sid, version_num, "report", str(report_path), user_id=user_id)
        manifest["artifacts"] = [artifact_script.to_dict(), artifact_report.to_dict()]
        manifest["metrics"] = latest.metrics if latest else {}
        manifest["truth_metrics"] = truth_metrics
        atomic_write_json(package_dir / "manifest.json", manifest)
        if version_num == solution.version:
            solutions.set_status(sid, "exported", user_id=user_id, expected_version=version_num)
        ctx.trace("solution.export", f"{sid} v{version_num}", {"package": str(package_dir)})
        return _json({
            "ok": True,
            "solution_id": sid,
            "version": version_num,
            "package_dir": str(package_dir),
            "artifacts": [artifact_script.to_dict(), artifact_report.to_dict()],
            "verified_by_run": latest.id if latest else None,
        })

    def run_list(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        limit = args.get("limit") if isinstance(args.get("limit"), int) else 20
        items = runs.list(pid, user_id=user_id, limit=limit)
        return _json({
            "project_id": pid,
            "runs": [
                {
                    "run_id": r.id,
                    "status": r.status,
                    "solution_id": r.solution_id,
                    "solution_version": r.solution_version,
                    "model_id": r.model_id,
                    "metrics": r.metrics,
                    "started_at": r.started_at,
                    "finished_at": r.finished_at,
                }
                for r in items
            ],
        })

    def run_get(args: dict[str, Any]) -> str:
        run_id = str(args.get("run_id") or "").strip()
        if not run_id:
            return _fail("缺少 run_id")
        record = runs.get(run_id, user_id=user_id)
        return _json({"run": record.to_dict()})

    def job_status(args: dict[str, Any]) -> str:
        if job_manager is None:
            return f"{FAILED_EXEC} 任务管理器未装配"
        job_id = str(args.get("job_id") or "").strip()
        if not job_id:
            return _fail("缺少 job_id")
        try:
            job = job_manager.get(job_id, owner=user_id)
        except KeyError:
            return _fail(f"任务不存在: {job_id}")
        return _json({"job": job.to_dict()})

    def job_list(args: dict[str, Any]) -> str:
        if job_manager is None:
            return _json({"jobs": []})
        limit = args.get("limit") if isinstance(args.get("limit"), int) else 20
        items = job_manager.list(owner=user_id, limit=limit)
        return _json({"jobs": [job.to_dict() for job in items]})

    def job_cancel(args: dict[str, Any]) -> str:
        if job_manager is None:
            return f"{FAILED_EXEC} 任务管理器未装配"
        job_id = str(args.get("job_id") or "").strip()
        if not job_id:
            return _fail("缺少 job_id")
        denied = ctx.approve("job_cancel", args)
        if denied:
            return denied
        try:
            cancelled = job_manager.cancel(job_id, owner=user_id)
            job = job_manager.get(job_id, owner=user_id).to_dict()
        except KeyError:
            return _fail(f"任务不存在: {job_id}")
        return _json({"ok": True, "cancelled": cancelled, "job": job})

    def camera_list(args: dict[str, Any]) -> str:
        if acquisition_service is None:
            return _json({"cameras": []})
        return _json({"cameras": acquisition_service.list_cameras()})

    def camera_status(args: dict[str, Any]) -> str:
        if acquisition_service is None:
            return f"{FAILED_EXEC} 采集服务未装配"
        camera_id = str(args.get("camera_id") or "").strip()
        if not camera_id:
            return _fail("缺少 camera_id")
        return _json(acquisition_service.status(camera_id))

    def camera_capture(args: dict[str, Any]) -> str:
        if acquisition_service is None:
            return f"{FAILED_EXEC} 采集服务未装配"
        pid = ctx.pid(args)
        camera_id = str(args.get("camera_id") or "").strip()
        if not camera_id:
            return _fail("缺少 camera_id")
        count = args.get("count", 1)
        if isinstance(count, bool) or not isinstance(count, int):
            return _fail("count 应为整数")
        params = args.get("params") if isinstance(args.get("params"), dict) else None
        save_subdir = args.get("save_subdir") or None
        model_id = str(args.get("model_id") or "").strip() or None
        denied = ctx.approve("camera_capture", args)
        if denied:
            return denied

        def _do(job_ctx: Any = None) -> dict[str, Any]:
            acq = acquisition_service.capture(
                project_id=pid,
                camera_id=camera_id,
                user_id=user_id,
                count=count,
                params=params,
                save_subdir=str(save_subdir) if save_subdir else None,
                cancel_event=job_ctx.cancel_event if job_ctx is not None else None,
                progress=(lambda p, m: job_ctx.update(progress=p, message=m)) if job_ctx is not None else None,
            )
            files = [item["file"] for item in acq["frames"]]
            run_id = None
            if model_id:
                vparams = args.get("vision_params") if isinstance(args.get("vision_params"), dict) else None
                run_id = vision_runner.run(
                    model_id=model_id,
                    images=files,
                    params=vparams,
                    project_id=pid,
                    user_id=user_id,
                    solution_id=args.get("solution_id") or None,
                    solution_version=args.get("solution_version"),
                    seed=args.get("seed"),
                    cancel_event=job_ctx.cancel_event if job_ctx is not None else None,
                )
                if job_ctx is not None:
                    job_ctx.update(progress=1.0, message=f"run_id={run_id}")
            return {
                "ok": True,
                "acquisition_id": acq["acquisition_id"],
                "camera_id": camera_id,
                "count": len(files),
                "files": files,
                "run_id": run_id,
                "status": acq["status"],
            }

        if args.get("background"):
            if job_manager is None:
                return f"{FAILED_EXEC} 任务管理器未装配，无法后台采集"
            job = job_manager.submit(
                _do,
                owner=user_id,
                kind="camera_capture",
                metadata={"project_id": pid, "camera_id": camera_id, "count": count},
            )
            return _json({"ok": True, "job_id": job.id, "status": job.status})
        return _json(_do(None))

    def signal_read(args: dict[str, Any]) -> str:
        if acquisition_service is None:
            return f"{FAILED_EXEC} 采集服务未装配"
        camera_id = str(args.get("camera_id") or "").strip()
        if not camera_id:
            return _fail("缺少 camera_id")
        return _json({"camera_id": camera_id, "io": acquisition_service.read_signals(camera_id)})

    def signal_write(args: dict[str, Any]) -> str:
        if acquisition_service is None:
            return f"{FAILED_EXEC} 采集服务未装配"
        pid = ctx.pid(args)
        camera_id = str(args.get("camera_id") or "").strip()
        signal = str(args.get("signal") or "").strip()
        if not camera_id or not signal:
            return _fail("缺少 camera_id 或 signal")
        if "value" not in args:
            return _fail("缺少 value")
        denied = ctx.approve("signal_write", args)
        if denied:
            return denied
        return _json(acquisition_service.write_signal(
            project_id=pid,
            camera_id=camera_id,
            signal=signal,
            value=args.get("value"),
            user_id=user_id,
        ))

    def device_snapshot(args: dict[str, Any]) -> str:
        if acquisition_service is None:
            return f"{FAILED_EXEC} 采集服务未装配"
        pid = ctx.pid(args, required=False)
        return _json(acquisition_service.snapshot(project_id=pid, user_id=user_id))

    def device_restore(args: dict[str, Any]) -> str:
        if acquisition_service is None:
            return f"{FAILED_EXEC} 采集服务未装配"
        pid = ctx.pid(args, required=False)
        snapshot_id = str(args.get("snapshot_id") or "").strip()
        if not snapshot_id:
            return _fail("缺少 snapshot_id")
        denied = ctx.approve("device_restore", args)
        if denied:
            return denied
        return _json(acquisition_service.restore(snapshot_id, project_id=pid, user_id=user_id))

    def plc_list(args: dict[str, Any]) -> str:
        if trigger_service is None:
            return _json({"plcs": []})
        return _json({"plcs": trigger_service.list_plcs()})

    def plc_status(args: dict[str, Any]) -> str:
        if trigger_service is None:
            return f"{FAILED_EXEC} PLC 服务未装配"
        plc_id = str(args.get("plc_id") or "").strip()
        if not plc_id:
            return _fail("缺少 plc_id")
        return _json(trigger_service.status(plc_id))

    def plc_signal_write(args: dict[str, Any]) -> str:
        if trigger_service is None:
            return f"{FAILED_EXEC} PLC 服务未装配"
        pid = ctx.pid(args)
        plc_id = str(args.get("plc_id") or "").strip()
        signal = str(args.get("signal") or "").strip()
        if not plc_id or not signal:
            return _fail("缺少 plc_id 或 signal")
        if "value" not in args:
            return _fail("缺少 value")
        denied = ctx.approve("plc_signal_write", args)
        if denied:
            return denied
        return _json(trigger_service.write_signal(
            project_id=pid, plc_id=plc_id, signal=signal, value=args.get("value"), user_id=user_id
        ))

    def plc_cycle_run(args: dict[str, Any]) -> str:
        if trigger_service is None:
            return f"{FAILED_EXEC} PLC 服务未装配"
        pid = ctx.pid(args)
        plc_id = str(args.get("plc_id") or "").strip()
        camera_id = str(args.get("camera_id") or "").strip()
        model_id = str(args.get("model_id") or "").strip()
        if not plc_id or not camera_id or not model_id:
            return _fail("缺少 plc_id / camera_id / model_id")
        cycles = args.get("cycles", 1)
        frames = args.get("frames_per_trigger", 1)
        if isinstance(cycles, bool) or not isinstance(cycles, int):
            return _fail("cycles 应为整数")
        if isinstance(frames, bool) or not isinstance(frames, int):
            return _fail("frames_per_trigger 应为整数")
        denied = ctx.approve("plc_cycle_run", args)
        if denied:
            return denied
        kwargs = dict(
            project_id=pid,
            camera_id=camera_id,
            plc_id=plc_id,
            model_id=model_id,
            user_id=user_id,
            solution_id=args.get("solution_id") or None,
            cycles=cycles,
            frames_per_trigger=frames,
            timeout=float(args.get("timeout", 5.0)),
            auto_reject=bool(args.get("auto_reject", True)),
            params=args.get("params") if isinstance(args.get("params"), dict) else None,
            vision_params=args.get("vision_params") if isinstance(args.get("vision_params"), dict) else None,
            seed=args.get("seed"),
        )

        def _do(job_ctx: Any = None) -> dict[str, Any]:
            return trigger_service.run_cycle(
                **kwargs,
                cancel_event=job_ctx.cancel_event if job_ctx is not None else None,
                progress=(lambda p, m: job_ctx.update(progress=p, message=m)) if job_ctx is not None else None,
            )

        if args.get("background"):
            if job_manager is None:
                return f"{FAILED_EXEC} 任务管理器未装配，无法后台运行触发周期"
            job = job_manager.submit(
                _do,
                owner=user_id,
                kind="plc_cycle",
                metadata={"project_id": pid, "plc_id": plc_id, "camera_id": camera_id, "cycles": cycles},
            )
            return _json({"ok": True, "job_id": job.id, "status": job.status})
        return _json(_do(None))

    def plc_cycles(args: dict[str, Any]) -> str:
        if trigger_service is None:
            return _json({"cycles": []})
        pid = ctx.pid(args)
        limit = args.get("limit") if isinstance(args.get("limit"), int) else 20
        return _json({"project_id": pid, "cycles": trigger_service.list_cycles(pid, user_id=user_id, limit=limit)})

    def knowledge_search(args: dict[str, Any]) -> str:
        if knowledge_service is None:
            return _json({"hits": []})
        query = str(args.get("query") or "").strip()
        if not query:
            return _fail("缺少 query")
        pid = ctx.pid(args, required=False)
        top_k = args.get("top_k") if isinstance(args.get("top_k"), int) else None
        hits = knowledge_service.search(query, project_id=pid, user_id=user_id, top_k=top_k)
        return _json({"query": query, "hits": hits})

    def knowledge_list(args: dict[str, Any]) -> str:
        if knowledge_service is None:
            return _json({"documents": []})
        pid = ctx.pid(args, required=False)
        return _json(knowledge_service.summary(project_id=pid, user_id=user_id))

    def knowledge_add(args: dict[str, Any]) -> str:
        if knowledge_service is None:
            return f"{FAILED_EXEC} 知识库服务未装配"
        name = str(args.get("name") or "").strip()
        content = str(args.get("content") or "")
        if not name or not content.strip():
            return _fail("缺少 name 或 content")
        scope = str(args.get("scope") or "project")
        if scope not in ("project", "global"):
            return _fail("scope 只支持 project / global")
        pid = ctx.pid(args) if scope == "project" else None
        denied = ctx.approve("knowledge_add", args)
        if denied:
            return denied
        return _json(knowledge_service.add_document(
            name,
            content,
            scope=scope,
            project_id=pid,
            user_id=user_id,
            overwrite=bool(args.get("overwrite", False)),
        ))

    def knowledge_delete(args: dict[str, Any]) -> str:
        if knowledge_service is None:
            return f"{FAILED_EXEC} 知识库服务未装配"
        name = str(args.get("name") or "").strip()
        if not name:
            return _fail("缺少 name")
        scope = str(args.get("scope") or "project")
        if scope not in ("project", "global"):
            return _fail("scope 只支持 project / global")
        pid = ctx.pid(args) if scope == "project" else None
        denied = ctx.approve("knowledge_delete", args)
        if denied:
            return denied
        return _json(knowledge_service.delete_document(
            name, scope=scope, project_id=pid, user_id=user_id
        ))

    def skill_list(args: dict[str, Any]) -> str:
        if ctx.skills is None:
            return _json({"skills": [], "note": "技能库未装配"})
        pid = ctx.pid(args, required=False)
        data = ctx.skills.summary(project_id=pid, user_id=user_id)
        return _json(data)

    def skill_read(args: dict[str, Any]) -> str:
        if ctx.skills is None:
            return f"{FAILED_EXEC} 技能库未装配"
        name = str(args.get("name") or "").strip()
        if not name:
            return _fail("缺少 name")
        scope = str(args.get("scope") or "").strip() or None
        if scope is not None and scope not in ("builtin", "global", "project"):
            return _fail("scope 只支持 builtin / global / project")
        pid = ctx.pid(args, required=False)
        return _json(ctx.skills.read_skill(name, scope=scope, project_id=pid, user_id=user_id))

    def skill_save(args: dict[str, Any]) -> str:
        if ctx.skills is None:
            return f"{FAILED_EXEC} 技能库未装配"
        name = str(args.get("name") or "").strip()
        content = str(args.get("content") or "")
        if not name or not content.strip():
            return _fail("缺少 name 或 content")
        scope = str(args.get("scope") or "project")
        if scope not in ("global", "project"):
            return _fail("scope 只支持 global / project")
        pid = ctx.pid(args, required=False) if scope == "project" else None
        denied = ctx.approve("skill_save", args)
        if denied:
            return denied
        return _json(ctx.skills.save_skill(
            name,
            content,
            description=str(args.get("description") or ""),
            scope=scope,
            project_id=pid,
            user_id=user_id,
            overwrite=bool(args.get("overwrite", False)),
        ))

    def skill_delete(args: dict[str, Any]) -> str:
        if ctx.skills is None:
            return f"{FAILED_EXEC} 技能库未装配"
        name = str(args.get("name") or "").strip()
        if not name:
            return _fail("缺少 name")
        scope = str(args.get("scope") or "project")
        if scope not in ("global", "project"):
            return _fail("scope 只支持 global / project")
        pid = ctx.pid(args, required=False) if scope == "project" else None
        denied = ctx.approve("skill_delete", args)
        if denied:
            return denied
        return _json(ctx.skills.delete_skill(
            name,
            scope=scope,
            project_id=pid,
            user_id=user_id,
        ))

    def math_calc_tool(args: dict[str, Any]) -> str:
        expression = str(args.get("expression") or "").strip()
        if not expression:
            return _fail("缺少 expression")
        try:
            result = _math_calc(
                expression=expression,
                operation=str(args.get("operation") or "simplify"),
                variable=str(args.get("variable") or ""),
                at=str(args.get("at") if args.get("at") is not None else ""),
            )
        except RuntimeError as exc:
            return _fail(str(exc))
        return _json(result)

    def run_python_code_tool(args: dict[str, Any]) -> str:
        code = str(args.get("code") or "")
        if not code.strip():
            return _fail("缺少 code")
        timeout = args.get("timeout") if isinstance(args.get("timeout"), int) else 30
        ok, output = _run_python_code(
            code,
            input_text=str(args.get("input") or ""),
            timeout=max(1, min(int(timeout), 60)),
        )
        return _json({"ok": ok, "output": output})

    def read_project_file_tool(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        rel = str(args.get("path") or "").strip()
        if not rel:
            return _fail("缺少 path")
        try:
            target = projects.workspace_file(pid, rel, owner=user_id)
        except (KeyError, ValueError) as exc:
            return _fail(f"文件不存在或路径非法: {rel}")
        low = target.name.lower()
        if any(low.startswith(bad) for bad in ("api_key", ".env")) or low.endswith((".key", ".pem", ".db")):
            return _fail("禁止读取凭据或数据库文件")
        if not target.is_file():
            return _fail(f"文件不存在: {rel}")
        suffix = target.suffix.lower()
        if suffix in (PDF_EXT, DOCX_EXT):
            ok, text = extract_text(target, suffix)
            if not ok:
                return _fail(text)
            kind = "pdf" if suffix == PDF_EXT else "docx"
        elif suffix in TEXT_EXTS:
            raw = target.read_bytes()
            if is_binary_head(raw):
                return _fail("二进制文件无法作为文本读取")
            text = raw.decode("utf-8", errors="replace")
            kind = "text"
        else:
            return _fail(f"不支持读取该文件类型: {suffix or '(无扩展名)'}")
        limit = 50000
        return _json({
            "ok": True,
            "path": rel,
            "kind": kind,
            "chars": len(text),
            "truncated": len(text) > limit,
            "content": text[:limit],
        })

    def read_upload(args: dict[str, Any]) -> str:
        file_id = str(args.get("file_id") or "").strip()
        if not file_id:
            return _fail("缺少 file_id")
        pid = ctx.pid(args, required=False)
        if not pid:
            return _fail("当前未打开项目，无法读取附件")
        uploads_dir = projects.workspace(pid, owner=user_id).parent / "uploads"
        return read_upload_handler(str(uploads_dir), args)

    def render_plot(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        workspace = projects.workspace(pid, owner=user_id)
        drawings = workspace / "drawings"
        drawings.mkdir(parents=True, exist_ok=True)
        return render_handler(
            args,
            generated_dir=str(drawings),
            project_root=str(workspace),
            max_code_chars=4000,
            url_prefix=f"/api/projects/{pid}/files/drawings",
        )

    def requirements_assess(args: dict[str, Any]) -> str:
        pid = ctx.pid(args)
        project = projects.get(pid, owner=user_id)
        result = assess_requirements(project.spec)
        result["project_id"] = pid
        return _json(result)

    def ask_user_tool(args: dict[str, Any]) -> str:
        question = str(args.get("question") or "").strip()
        if not question:
            return _fail("缺少 question")
        options = [str(x) for x in args.get("options", [])] if isinstance(args.get("options"), list) else []
        if ctx.ask_user is None:
            return _json({"question": question, "answer": "", "skipped": True, "note": "未配置问答通道（CLI/服务端未接入 ask 回调）"})
        answer = str(ctx.ask_user(question, options) or "").strip()
        return _json({"question": question, "answer": answer, "skipped": not bool(answer)})

    def step_confirm(args: dict[str, Any]) -> str:
        summary = str(args.get("summary") or "当前步骤已完成，请确认是否继续下一步").strip()
        if ctx.ask_user is None:
            return _json({"approved": False, "answer": "", "summary": summary, "note": "未配置问答通道，默认不继续"})
        answer = str(ctx.ask_user(summary, ["确认继续", "暂不继续"]) or "").strip()
        approved = answer.lower() in {"确认继续", "确认", "继续", "同意", "ok", "yes", "y", "approve", "approved"}
        return _json({"approved": approved, "answer": answer, "summary": summary})

    def feedback_create(args: dict[str, Any]) -> str:
        if feedback_store is None:
            return f"{FAILED_EXEC} 反馈工单服务未装配"
        pid = ctx.pid(args)
        kind = str(args.get("kind") or "").strip()
        if not kind:
            return _fail("缺少 kind（false_positive / false_negative / other）")
        denied = ctx.approve("feedback_create", args)
        if denied:
            return denied
        record = feedback_store.create(
            pid,
            kind=kind,
            sample=str(args.get("sample") or ""),
            expected_verdict=str(args.get("expected_verdict") or ""),
            actual_verdict=str(args.get("actual_verdict") or ""),
            priority=str(args.get("priority") or "medium"),
            expected=str(args.get("expected") or ""),
            note=str(args.get("note") or ""),
            solution_id=args.get("solution_id") or None,
            solution_version=args.get("solution_version"),
            baseline_run_id=args.get("baseline_run_id") or None,
            current_run_id=args.get("current_run_id") or None,
            user_id=user_id,
        )
        return _json({"ok": True, "feedback": record})

    def feedback_list(args: dict[str, Any]) -> str:
        if feedback_store is None:
            return _json({"feedback": []})
        pid = ctx.pid(args)
        status = str(args.get("status") or "") or None
        return _json({"project_id": pid, "feedback": feedback_store.list(pid, user_id=user_id, status=status)})

    def feedback_compare(args: dict[str, Any]) -> str:
        if feedback_store is None:
            return f"{FAILED_EXEC} 反馈工单服务未装配"
        fid = str(args.get("feedback_id") or "").strip()
        if not fid:
            return _fail("缺少 feedback_id")
        return _json(feedback_store.compare(
            fid,
            baseline_run_id=args.get("baseline_run_id") or None,
            current_run_id=args.get("current_run_id") or None,
            user_id=user_id,
        ))

    def regression_add(args: dict[str, Any]) -> str:
        if feedback_store is None:
            return f"{FAILED_EXEC} 反馈工单服务未装配"
        pid = ctx.pid(args)
        sample = str(args.get("sample") or "").strip()
        expected = str(args.get("expected_verdict") or "").strip()
        if not sample or not expected:
            return _fail("缺少 sample 或 expected_verdict")
        denied = ctx.approve("regression_add", args)
        if denied:
            return denied
        entry = feedback_store.add_regression(
            pid,
            sample=sample,
            expected_verdict=expected,
            user_id=user_id,
            feedback_id=args.get("feedback_id") or None,
            note=str(args.get("note") or ""),
        )
        return _json({"ok": True, "entry": entry})

    def regression_list(args: dict[str, Any]) -> str:
        if feedback_store is None:
            return _json({"entries": []})
        pid = ctx.pid(args)
        return _json({"project_id": pid, "entries": feedback_store.list_regression(pid, user_id=user_id)})

    experiments = Experiments(solutions, vision_runner, user_id)
    thresholds = thresholds or ThresholdSession()

    def experiment_threshold(args):
        return _json(thresholds.probe(experiments, ctx.get_current_project(), args["solution_id"],
                                      args["evidence_id"], args["threshold"]))

    def training_handler(name):
        def handle(args):
            pid = ctx.pid(args)
            service = TrainingService(projects, pid, user_id)
            if name == "training_list":
                return _json(service.history(job_manager))
            denied = ctx.approve(name, args)
            if denied:
                return denied
            if name == "dataset_import":
                return _json(service.from_file(args["manifest"]))
            if name == "training_start":
                if not job_manager:
                    raise ValueError("未配置后台任务")
                job = service.submit(job_manager, args["dataset_id"], user_id, args.get("backend", "probe"), args.get("epochs"))
                return _json({"job_id": job.id, "status": job.status})
            if name == "training_register":
                model = service.register(args["training_id"])
                return _json({"model_id": model.id, "sha256": model.sha256})
            raise ValueError("未知训练操作")
        return _safe(handle)

    def inspection_review(args):
        if job_manager is None:
            return _fail("任务管理器未装配")
        denied = ctx.approve("inspection_review", args)
        if denied:
            return denied
        job = joint_review.submit(experiments, job_manager, args["solution_id"], args["evidence_id"],
                                  args.get("use_model", False), delegate, cross_review=args.get("cross_review", False),
                                  llm=review_llm, route_id=args.get("route_id"),
                                  approve_primary=args.get("approve_primary", False))
        return _json({"job_id": job.id, "status": job.status})

    def experiment_start(args):
        if job_manager is None:
            return _fail("任务管理器未装配")
        denied = ctx.approve("experiment_start", args)
        if denied:
            return denied
        job = experiments.submit(job_manager, args["solution_id"], args.get("candidates"),
                                 expected_context=args.get("context_id"), baseline_only=args.get("baseline_only", False),
                                 experience_id=args.get("experience_id"), adaptive_budget=args.get("adaptive_budget"),
                                 evidence_id=args.get("evidence_id"), goal=args.get("goal"))
        return _json({"job_id": job.id, "status": job.status, "trials": job.metadata["trials"]})

    def experiment_list(args):
        sid = args["solution_id"]
        if args.get("experiment_id"):
            return _json(experiments.get(sid, args["experiment_id"]))
        review = experiments.review(sid, job_manager)
        return _json({"review_route": review_routing.prepare(review, review_llm)[0],
                      "experiments": [{k: v for k, v in row.items() if k != "rows"}
                                      for row in experiments.history(sid)],
                      "active": experiments.active_job(job_manager, sid),
                      "local_review": callable(delegate), "review": review})

    def experience_save(args):
        denied = ctx.approve("experience_save", args)
        if denied:
            return denied
        return _json(experiments.save_experience(args["solution_id"], args["experience_id"]))

    def experiment_adopt(args):
        denied = ctx.approve("experiment_adopt", args)
        if denied:
            return denied
        return _json(experiments.adopt(args["solution_id"], args["experiment_id"]).to_dict())

    def regression_eval(args: dict[str, Any]) -> str:
        if feedback_store is None:
            return f"{FAILED_EXEC} 反馈工单服务未装配"
        run_id = str(args.get("run_id") or "").strip()
        if not run_id:
            return _fail("缺少 run_id")
        return _json(feedback_store.evaluate_regression(run_id, user_id=user_id))

    def diagnostics_collect(args: dict[str, Any]) -> str:
        if diagnostics_service is None:
            return f"{FAILED_EXEC} 诊断服务未装配"
        pid = ctx.pid(args)
        return _json(diagnostics_service.collect(pid, user_id=user_id, note=str(args.get("note") or "")))

    def diagnostics_list(args: dict[str, Any]) -> str:
        if diagnostics_service is None:
            return _json({"diagnostics": []})
        pid = ctx.pid(args)
        return _json({"project_id": pid, "diagnostics": diagnostics_service.list(pid, user_id=user_id)})

    def deployment_check(args: dict[str, Any]) -> str:
        if deployment_service is None:
            return f"{FAILED_EXEC} 部署服务未装配"
        pid = ctx.pid(args)
        target = args.get("target_env") if isinstance(args.get("target_env"), dict) else None
        return _json(deployment_service.check(
            pid,
            solution_id=args.get("solution_id") or None,
            target_env=target,
            user_id=user_id,
        ))

    def deployment_package(args: dict[str, Any]) -> str:
        if deployment_service is None:
            return f"{FAILED_EXEC} 部署服务未装配"
        pid = ctx.pid(args)
        denied = ctx.approve("deployment_package", args)
        if denied:
            return denied
        target = args.get("target_env") if isinstance(args.get("target_env"), dict) else None
        images = [str(x) for x in args["images"]] if isinstance(args.get("images"), list) else None
        return _json(deployment_service.package(
            pid,
            solution_id=args.get("solution_id") or None,
            target_env=target,
            include_weights=bool(args.get("include_weights", True)),
            images=images,
            user_id=user_id,
        ))

    def deployment_verify(args: dict[str, Any]) -> str:
        if deployment_service is None:
            return f"{FAILED_EXEC} 部署服务未装配"
        deployment_id = str(args.get("deployment_id") or "").strip()
        if not deployment_id:
            return _fail("缺少 deployment_id")
        denied = ctx.approve("deployment_verify", args)
        if denied:
            return denied
        return _json(deployment_service.verify(deployment_id, user_id=user_id))

    def deployment_accept(args: dict[str, Any]) -> str:
        if deployment_service is None:
            return f"{FAILED_EXEC} 部署服务未装配"
        deployment_id = str(args.get("deployment_id") or "").strip()
        expected_display = str(args.get("expected_display") or "").strip()
        if not deployment_id or not expected_display:
            return _fail("缺少 deployment_id 或 expected_display")
        denied = ctx.approve("deployment_accept", args)
        if denied:
            return denied
        return _json(deployment_service.accept(
            deployment_id,
            expected_display=expected_display,
            verifier=str(args.get("verifier") or ""),
            user_id=user_id,
            auto_verify=bool(args.get("auto_verify", True)),
        ))

    def deployment_list(args: dict[str, Any]) -> str:
        if deployment_service is None:
            return _json({"deployments": []})
        pid = ctx.pid(args)
        return _json({"project_id": pid, "deployments": deployment_service.list(pid, user_id=user_id)})

    def device_probe(args: dict[str, Any]) -> str:
        info: dict[str, Any] = {
            "host": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": __import__("os").cpu_count(),
            "gpu": "unknown",
        }
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
                info["gpu_count"] = torch.cuda.device_count()
            else:
                info["gpu"] = "none"
        except Exception:  # noqa: BLE001
            info["gpu"] = "unavailable"
        return _json(info)

    industrial_tools: list[Tool] = [
        Tool(
            name="project_list",
            description="列出当前用户的项目及当前打开的项目。",
            parameters={},
            handler=_safe(project_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="project_create",
            description="创建一个新的工业视觉检测项目。spec 可包含工件、缺陷类型、节拍、判定口径等。",
            parameters={
                "name": {"type": "string", "description": "项目名称"},
                "spec": {"type": "object", "description": "项目需求 spec（可选）", "optional": True},
            },
            handler=_safe(project_create),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="project_open",
            description="打开并切换到指定项目；切换会重建会话上下文并加载项目记忆。",
            parameters={"project_id": {"type": "string", "description": "项目 ID"}},
            handler=_safe(project_open),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="project_update",
            description="更新当前或指定项目的需求 spec（深合并，生成 trace）。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选，默认当前项目）", "optional": True},
                "patch": {"type": "object", "description": "要合并的字段"},
            },
            handler=_safe(project_update),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="project_memory_read",
            description="读取项目记忆（需求、已验证结论、未验证推测、失败尝试等）。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(project_memory_read),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="project_memory_append",
            description="向项目记忆的指定分节追加内容（会修改项目状态，需确认）。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
                "section": {"type": "string", "description": "分节名称：项目目标 / 关键参数（已验证） / 已验证结论 / 未验证推测 / 失败尝试与原因 / 未决项"},
                "text": {"type": "string", "description": "要追加的记录"},
            },
            handler=_safe(project_memory_append),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="mcp_servers",
            description="列出已配置的 MCP 服务器及可用状态。",
            parameters={},
            handler=_safe(mcp_servers),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="mcp_test",
            description="测试 MCP 服务器连接并刷新其工具清单。",
            parameters={"server_id": {"type": "string", "description": "MCP 服务器 ID"}},
            handler=_safe(mcp_test),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="vision_models",
            description="列出可用视觉模型、框架、权重哈希与可用性。",
            parameters={},
            handler=_safe(vision_models),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="vision_run",
            description="对项目工作区内的样图执行确定性推理，写 RunRecord 并返回 run_id、逐图摘要与指标。",
            parameters={
                "model_id": {"type": "string", "description": "视觉模型 ID"},
                "images": {"type": "array", "description": "图片路径列表（相对项目工作区）"},
                "params": {"type": "object", "description": "推理参数（可选）", "optional": True},
                "solution_id": {"type": "string", "description": "绑定方案 ID（可选）", "optional": True},
                "solution_version": {"type": "integer", "description": "绑定方案版本（可选）", "optional": True},
                "seed": {"type": "integer", "description": "随机种子（可选）", "optional": True},
                "device": {"type": "string", "description": "推理设备 cpu / cuda:0 / auto（可选，默认 auto）", "optional": True},
                "background": {"type": "boolean", "description": "true 时后台执行并返回 job_id（可选，默认 false）", "optional": True},
            },
            handler=_safe(vision_run),
            cost_hint=_GPU,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="vision_batch_quality",
            description="分析一次成功运行的批次质量，或与同项目另一批比较成像分布、样本重复、标注覆盖和误检漏检。只返回统计。",
            parameters={"run_id": {"type": "string", "description": "当前运行 ID"},
                        "baseline_id": {"type": "string", "optional": True, "description": "对照运行 ID"}},
            handler=_safe(lambda args: _json(batch_report(
                vision_runner, args["run_id"], args.get("baseline_id"), user_id=user_id))),
            readonly=True, cost_hint=_CHEAP, approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="vision_inspect_sample",
            description="按运行记录和相对文件名复核一张原始样本。返回灰度、明暗占比、清晰度线索、局部高亮区、判定、参数及前20个预测框（左上角x、y、宽、高，像素），不返回图片。",
            parameters={"run_id": {"type": "string", "description": "执行记录 ID"},
                        "file": {"type": "string", "description": "该次运行中完整的相对文件名"}},
            handler=_safe(lambda args: _json(vision_runner.inspect_sample(
                args["run_id"], args["file"], user_id=user_id))),
            readonly=True, cost_hint=_CHEAP, approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="vision_overlay",
            description="为指定 run_id 生成叠加图（bbox/判定），返回文件路径。",
            parameters={"run_id": {"type": "string", "description": "执行记录 ID"}},
            handler=_safe(vision_overlay),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="vision_metrics",
            description="读取执行记录指标；提供工作区内的真值文件时计算召回/精确率混淆矩阵。",
            parameters={
                "run_id": {"type": "string", "description": "执行记录 ID"},
                "truth_path": {"type": "string", "description": "真值 JSON 路径（可选）", "optional": True},
            },
            handler=_safe(vision_metrics),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="solution_create",
            description="在当前项目创建 draft 方案。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
                "name": {"type": "string", "description": "方案名称"},
                "spec": {"type": "object", "description": "方案配置（模型/参数/判定规则/导出选项）", "optional": True},
            },
            handler=_safe(solution_create),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="solution_list",
            description="列出当前项目的方案。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(solution_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="solution_get",
            description="读取方案详情、当前 spec、版本列表与制品记录。",
            parameters={"solution_id": {"type": "string", "description": "方案 ID"}},
            handler=_safe(solution_get),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="solution_compare",
            description="对比当前项目的候选方案（spec.comparison 中的代价/风险/验证方式/推荐标记），输出对比表；方案确认阶段只读使用。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选，默认当前项目）", "optional": True},
            },
            handler=_safe(solution_compare),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="solution_apply",
            description="把参数补丁写入方案，生成新版本快照（可 diff/回滚）。",
            parameters={
                "solution_id": {"type": "string", "description": "方案 ID"},
                "patch": {"type": "object", "description": "要合并的 spec 补丁"},
                "reason": {"type": "string", "description": "变更原因（可选）", "optional": True},
            },
            handler=_safe(solution_apply),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="solution_diff",
            description="比较方案两个版本的结构化差异。",
            parameters={
                "solution_id": {"type": "string", "description": "方案 ID"},
                "v1": {"type": "integer", "description": "旧版本号"},
                "v2": {"type": "integer", "description": "新版本号"},
            },
            handler=_safe(solution_diff),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="solution_rollback",
            description="回滚方案到指定版本（生成新版本，不删除历史）。",
            parameters={
                "solution_id": {"type": "string", "description": "方案 ID"},
                "version": {"type": "integer", "description": "目标版本号"},
                "reason": {"type": "string", "description": "回滚原因（可选）", "optional": True},
            },
            handler=_safe(solution_rollback),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="solution_preview",
            description="渲染方案预览数据：当前 spec、最近执行记录、叠加图与导出前检查清单。",
            parameters={
                "solution_id": {"type": "string", "description": "方案 ID"},
                "version": {"type": "integer", "description": "版本号（可选，默认当前版本）", "optional": True},
            },
            handler=_safe(solution_preview),
            readonly=True,
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="solution_export",
            description="导出可运行脚本包与报告，记录制品 sha256，并将方案标记为 exported。",
            parameters={
                "solution_id": {"type": "string", "description": "方案 ID"},
                "version": {"type": "integer", "description": "版本号（可选）", "optional": True},
                "options": {"type": "object", "description": "导出选项（可选）", "optional": True},
            },
            handler=_safe(solution_export),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="run_list",
            description="列出项目的执行记录（RunRecord）。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
                "limit": {"type": "integer", "description": "最多返回条数（可选）", "optional": True},
            },
            handler=_safe(run_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="run_get",
            description="读取单条执行记录详情（证据来源）。",
            parameters={"run_id": {"type": "string", "description": "执行记录 ID"}},
            handler=_safe(run_get),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="job_status",
            description="查询后台任务状态、进度、结果或错误。",
            parameters={"job_id": {"type": "string", "description": "任务 ID"}},
            handler=_safe(job_status),
            readonly=True,
            polling=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: job_manager is not None,
        ),
        Tool(
            name="job_list",
            description="列出当前用户的后台任务。",
            parameters={
                "limit": {"type": "integer", "description": "最多返回条数（可选）", "optional": True},
            },
            handler=_safe(job_list),
            readonly=True,
            polling=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: job_manager is not None,
        ),
        Tool(
            name="job_cancel",
            description="取消正在排队或运行的后台任务。",
            parameters={"job_id": {"type": "string", "description": "任务 ID"}},
            handler=_safe(job_cancel),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: job_manager is not None,
        ),
        Tool(
            name="camera_list",
            description="列出已配置的工业相机/模拟相机及在线状态。",
            parameters={},
            handler=_safe(camera_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: acquisition_service is not None,
        ),
        Tool(
            name="camera_status",
            description="读取指定相机的连接状态、采集参数与 IO 信号。",
            parameters={"camera_id": {"type": "string", "description": "相机 ID"}},
            handler=_safe(camera_status),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: acquisition_service is not None,
        ),
        Tool(
            name="camera_capture",
            description="触发工业相机采集若干帧到项目工作区；可选直接执行确定性推理（model_id）。支持 background 后台任务。",
            parameters={
                "camera_id": {"type": "string", "description": "相机 ID"},
                "project_id": {"type": "string", "description": "项目 ID（可选，默认当前项目）", "optional": True},
                "count": {"type": "integer", "description": "采集帧数 1..50（可选，默认 1）", "optional": True},
                "params": {"type": "object", "description": "相机采集参数（曝光/增益等，可选）", "optional": True},
                "save_subdir": {"type": "string", "description": "工作区内保存子目录（可选，默认 captures）", "optional": True},
                "model_id": {"type": "string", "description": "采集后立即推理的模型 ID（可选）", "optional": True},
                "vision_params": {"type": "object", "description": "视觉推理参数（可选）", "optional": True},
                "solution_id": {"type": "string", "description": "绑定方案 ID（可选）", "optional": True},
                "solution_version": {"type": "integer", "description": "绑定方案版本（可选）", "optional": True},
                "seed": {"type": "integer", "description": "随机种子（可选）", "optional": True},
                "background": {"type": "boolean", "description": "true 时后台采集并返回 job_id（可选）", "optional": True},
            },
            handler=_safe(camera_capture),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: acquisition_service is not None,
        ),
        Tool(
            name="signal_read",
            description="读取相机/设备数字 IO 与握手信号（PLC 请求、触发、剔除等）。",
            parameters={"camera_id": {"type": "string", "description": "相机/设备 ID"}},
            handler=_safe(signal_read),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: acquisition_service is not None,
        ),
        Tool(
            name="signal_write",
            description="写入设备/PLC 信号（生产写操作，需确认并自动产生设备状态快照）。",
            parameters={
                "camera_id": {"type": "string", "description": "相机/设备 ID"},
                "signal": {"type": "string", "description": "信号名（如 trigger/reject/plc_ok）"},
                "value": {"description": "信号值（bool/int/float/string）"},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(signal_write),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: acquisition_service is not None,
        ),
        Tool(
            name="device_snapshot",
            description="采集所有已配置设备的状态快照（参数/IO），返回 snapshot_id。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(device_snapshot),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: acquisition_service is not None,
        ),
        Tool(
            name="device_restore",
            description="按 snapshot_id 恢复设备参数/IO 状态（生产写操作，需确认）。",
            parameters={
                "snapshot_id": {"type": "string", "description": "快照 ID"},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(device_restore),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: acquisition_service is not None,
        ),
        Tool(
            name="plc_list",
            description="列出已配置的 PLC/触发信号适配器及状态。",
            parameters={},
            handler=_safe(plc_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: trigger_service is not None,
        ),
        Tool(
            name="plc_status",
            description="读取指定 PLC 的连接状态与信号（trigger/camera_busy/result_ready/reject 等）。",
            parameters={"plc_id": {"type": "string", "description": "PLC ID"}},
            handler=_safe(plc_status),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: trigger_service is not None,
        ),
        Tool(
            name="plc_signal_write",
            description="写入 PLC 生产信号（触发/复位/剔除等），需确认并自动产生设备快照。",
            parameters={
                "plc_id": {"type": "string", "description": "PLC ID"},
                "signal": {"type": "string", "description": "信号名"},
                "value": {"description": "信号值（bool/int/float/string）"},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(plc_signal_write),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: trigger_service is not None,
        ),
        Tool(
            name="plc_cycle_run",
            description="运行 PLC 触发闭环：等待触发→相机采集→确定性推理→回写 result_ready/reject 信号→保存周期记录。支持 background 后台任务。",
            parameters={
                "plc_id": {"type": "string", "description": "PLC ID"},
                "camera_id": {"type": "string", "description": "相机 ID"},
                "model_id": {"type": "string", "description": "视觉模型 ID"},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
                "solution_id": {"type": "string", "description": "绑定方案 ID（可选）", "optional": True},
                "cycles": {"type": "integer", "description": "触发周期数 1..20（可选，默认 1）", "optional": True},
                "frames_per_trigger": {"type": "integer", "description": "每次触发采集帧数（可选，默认 1）", "optional": True},
                "timeout": {"type": "number", "description": "等待触发超时秒数（可选，默认 5）", "optional": True},
                "auto_reject": {"type": "boolean", "description": "NG 时是否置位 reject 信号（可选，默认 true）", "optional": True},
                "params": {"type": "object", "description": "相机采集参数（可选）", "optional": True},
                "vision_params": {"type": "object", "description": "视觉推理参数（可选）", "optional": True},
                "seed": {"type": "integer", "description": "随机种子（可选）", "optional": True},
                "background": {"type": "boolean", "description": "true 时后台执行（可选）", "optional": True},
            },
            handler=_safe(plc_cycle_run),
            cost_hint=_GPU,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: trigger_service is not None,
        ),
        Tool(
            name="plc_cycles",
            description="列出项目的 PLC 触发周期记录（含 verdict/run_id/信号）。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
                "limit": {"type": "integer", "description": "最多返回条数（可选）", "optional": True},
            },
            handler=_safe(plc_cycles),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: trigger_service is not None,
        ),
        Tool(
            name="knowledge_search",
            description="检索工业知识库（全局规范 + 当前项目文档）：返回命中的章节与原文片段，回答标准/手册问题时优先调用。",
            parameters={
                "query": {"type": "string", "description": "检索问题/关键词"},
                "project_id": {"type": "string", "description": "项目 ID（可选，默认当前项目）", "optional": True},
                "top_k": {"type": "integer", "description": "返回条数（可选，默认 4）", "optional": True},
            },
            handler=_safe(knowledge_search),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: knowledge_service is not None,
        ),
        Tool(
            name="knowledge_list",
            description="列出知识库文档清单（全局 + 项目）。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(knowledge_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: knowledge_service is not None,
        ),
        Tool(
            name="skill_list",
            description="列出可用技能（内置 + 全局 + 项目级 SOP 技能卡）",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(skill_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: skill_store is not None,
        ),
        Tool(
            name="skill_read",
            description="读取指定技能的完整操作规范正文；执行匹配任务前先读取并遵循步骤",
            parameters={
                "name": {"type": "string", "description": "技能名称"},
                "scope": {"type": "string", "description": "builtin / global / project（可选，默认自动查找）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(skill_read),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: skill_store is not None,
        ),
        Tool(
            name="skill_save",
            description="保存或覆盖全局/项目级技能卡（Markdown，需确认）",
            parameters={
                "name": {"type": "string", "description": "技能名称"},
                "content": {"type": "string", "description": "技能正文（Markdown）"},
                "description": {"type": "string", "description": "技能简介（可选）", "optional": True},
                "scope": {"type": "string", "description": "project / global（可选，默认 project）", "optional": True},
                "overwrite": {"type": "boolean", "description": "是否覆盖同名技能（可选）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(skill_save),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: skill_store is not None,
        ),
        Tool(
            name="skill_delete",
            description="删除全局/项目级技能卡（需确认；内置技能不可删除）",
            parameters={
                "name": {"type": "string", "description": "技能名称"},
                "scope": {"type": "string", "description": "project / global（可选，默认 project）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(skill_delete),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: skill_store is not None,
        ),
        Tool(
            name="knowledge_add",
            description="新增/覆盖知识库文档（Markdown/文本，写入后自动重建索引，需确认）。",
            parameters={
                "name": {"type": "string", "description": "文档名称（.md/.txt，可含子目录）"},
                "content": {"type": "string", "description": "文档内容"},
                "scope": {"type": "string", "description": "project=当前项目 / global=全局（可选，默认 project）", "optional": True},
                "overwrite": {"type": "boolean", "description": "是否覆盖同名文档（可选）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(knowledge_add),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: knowledge_service is not None,
        ),
        Tool(
            name="knowledge_delete",
            description="删除知识库文档（需确认）。",
            parameters={
                "name": {"type": "string", "description": "文档名称"},
                "scope": {"type": "string", "description": "project / global（可选，默认 project）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(knowledge_delete),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: knowledge_service is not None,
        ),
        Tool(
            name="math_calc",
            description="符号计算（sympy）：化简/数值/积分/求导/极限/解方程/因式分解/展开/级数。具体数值不要凭记忆手算，先用本工具。",
            parameters={
                "expression": {"type": "string", "description": "数学表达式，如 x**2 或 a=b 形式的方程"},
                "operation": {"type": "string", "description": "simplify / evalf / integrate / diff / limit / solve / factor / expand / series（可选，默认 simplify）", "optional": True},
                "variable": {"type": "string", "description": "变量名（可选，如 x）", "optional": True},
                "at": {"type": "string", "description": "代入值或积分区间（可选，如 -4,4 或 x=2）", "optional": True},
            },
            handler=_safe(math_calc_tool),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="run_python_code",
            description="在 AST 沙箱子进程中执行纯计算 Python（numpy/scipy/pandas/sympy 可用），返回文本输出；不能读文件、联网、起子进程或修改系统，适合数值计算/指标核算（不是通用 shell，也不是训练）。",
            parameters={
                "code": {"type": "string", "description": "Python 计算代码，用 print 输出结果"},
                "input": {"type": "string", "description": "标准输入文本（可选）", "optional": True},
                "timeout": {"type": "integer", "description": "超时秒数（可选，默认 30，最大 60）", "optional": True},
            },
            handler=_safe(run_python_code_tool),
            readonly=True,
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="read_project_file",
            description="读取当前项目工作区内的文件内容（支持文本、PDF 自动抽取文本、Word .docx 抽取文本）；仅限项目工作区，禁止读凭据/数据库文件。",
            parameters={
                "path": {"type": "string", "description": "工作区内的相对文件路径，如 reports/spec.pdf"},
                "project_id": {"type": "string", "description": "项目 ID（可选，默认当前项目）", "optional": True},
            },
            handler=_safe(read_project_file_tool),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="read_upload",
            description="读取用户上传到当前项目的附件全文（PDF/Word 已抽取为文本；对话中的 [附件 xxx] 标记给出 file_id）。只读，不访问项目外文件。",
            parameters={
                "file_id": {"type": "string", "description": "附件 id（对话中的 [附件 xxx] 标记）"},
            },
            handler=_safe(read_upload),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="render_plot",
            description=(
                "在安全沙箱中用 matplotlib/cv2 生成数据图表、插图或需保存到项目的示意图，自动保存 PNG 到当前项目工作区 drawings/ 并返回 Markdown 图片链接。"
                "聊天中的分层架构图默认回复 luna-diagram 代码块，流程图回复 mermaid 代码块，无需调用此工具。"
                "code 写纯绘图代码（可使用 plt/np/pd/cv2，以及内置 loop_back/layer_stack 绘图助手）；提供 image_path 可读取项目工作区图片并注入变量 img（cv2 BGR）。"
                "不允许文件读写、网络、子进程、savefig 和危险属性；图像由系统自动保存。复杂手绘插图可改用 write+run(Pillow) 脚本。"
            ),
            parameters={
                "code": {"type": "string", "description": "matplotlib/cv2 绘图代码（Python，≤4000 字符）；image_path 提供时可省略", "optional": True},
                "image_path": {"type": "string", "description": "项目工作区内的图片相对路径（可选，注入 cv2 变量 img）", "optional": True},
                "timeout": {"type": "integer", "description": "超时秒数（可选，默认 15，最大 20）", "optional": True},
            },
            handler=_safe(render_plot),
            readonly=True,
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="requirements_assess",
            description="按需求采集模板评估当前项目 spec：列出已提供/缺失关键项、最晚决定时间与 Markdown 需求采集表。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选，默认当前项目）", "optional": True},
            },
            handler=_safe(requirements_assess),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="ask_user",
            description="向用户发起澄清提问并等待回答（SSE ask 事件；CLI 终端输入）。用于需求采集缺失项、效果反馈细节等。",
            parameters={
                "question": {"type": "string", "description": "要询问用户的问题"},
                "options": {"type": "array", "description": "可选选项列表（可选）", "optional": True},
            },
            handler=_safe(ask_user_tool),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="step_confirm",
            description="分步执行闸门：向用户展示本步自测摘要并等待确认；仅当用户选择“确认继续”才返回 approved=true。",
            parameters={
                "summary": {"type": "string", "description": "本步完成情况与自测摘要"},
            },
            handler=_safe(step_confirm),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="feedback_create",
            description="创建效果反馈工单（误判/漏判），关联样本、期望/实际判定、优先级与基线/当前 run。",
            parameters={
                "kind": {"type": "string", "description": "false_positive（误判）/ false_negative（漏判）/ other"},
                "sample": {"type": "string", "description": "样本相对工作区路径"},
                "expected_verdict": {"type": "string", "description": "期望判定 OK/NG（可选）", "optional": True},
                "actual_verdict": {"type": "string", "description": "实际判定 OK/NG（可选，自动从最近 run 推断）", "optional": True},
                "priority": {"type": "string", "description": "high / medium / low（可选）", "optional": True},
                "expected": {"type": "string", "description": "期望结果说明（可选）", "optional": True},
                "note": {"type": "string", "description": "备注（可选）", "optional": True},
                "solution_id": {"type": "string", "description": "方案 ID（可选）", "optional": True},
                "solution_version": {"type": "integer", "description": "方案版本（可选）", "optional": True},
                "baseline_run_id": {"type": "string", "description": "基线 run_id（可选）", "optional": True},
                "current_run_id": {"type": "string", "description": "当前 run_id（可选）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(feedback_create),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: feedback_store is not None,
        ),
        Tool(
            name="feedback_list",
            description="列出项目效果反馈工单。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
                "status": {"type": "string", "description": "open/verified/closed（可选）", "optional": True},
            },
            handler=_safe(feedback_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: feedback_store is not None,
        ),
        Tool(
            name="feedback_compare",
            description="对比反馈样本在基线 run 与当前 run 的判定/分数/缺陷数变化。",
            parameters={
                "feedback_id": {"type": "string", "description": "反馈工单 ID"},
                "baseline_run_id": {"type": "string", "description": "基线 run_id（可选）", "optional": True},
                "current_run_id": {"type": "string", "description": "当前 run_id（可选）", "optional": True},
            },
            handler=_safe(feedback_compare),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: feedback_store is not None,
        ),
        Tool(
            name="regression_add",
            description="将样本加入回归集（真值集），用于后续 run 回归评测。",
            parameters={
                "sample": {"type": "string", "description": "样本相对工作区路径"},
                "expected_verdict": {"type": "string", "description": "期望判定 OK/NG"},
                "feedback_id": {"type": "string", "description": "关联反馈工单（可选）", "optional": True},
                "note": {"type": "string", "description": "备注（可选）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(regression_add),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: feedback_store is not None,
        ),
        Tool(
            name="regression_list",
            description="列出项目回归集条目。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(regression_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: feedback_store is not None,
        ),
        Tool(
            name="dataset_import", description="从项目工作区 JSON 创建分组隔离的二分类训练数据集快照。",
            parameters={"manifest": {"type": "string", "description": "工作区相对路径，含 name 和 samples，每行含 file、label（ok/ng）、split（train/val/test）、group；三个集合均需含 OK 与 NG 样本，可选训练正例 roi"}},
            handler=training_handler("dataset_import"), cost_hint=_CHEAP, approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="training_list", description="查看当前项目的活动训练任务、最近的数据集、训练结果和已注册模型 ID。",
            parameters={}, handler=training_handler("training_list"), readonly=True,
            cost_hint=_CHEAP, approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="training_start", description="离线训练二分类、微调、单类检测或实例分割。检测和分割需要全部 NG 的 polygons。",
            parameters={"dataset_id": {"type": "string", "description": "已归档的数据集 ID"},
                        "backend": {"type": "string", "description": "probe、finetune、detect 或 segment", "optional": True},
                        "epochs": {"type": "integer", "description": "训练轮次 1 到 100，probe 固定 1", "optional": True}},
            handler=training_handler("training_start"), cost_hint=_GPU, approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="training_register", description="确认后将训练权重注册到当前项目用于 vision_run，不部署。",
            parameters={"training_id": {"type": "string", "description": "训练记录 ID"}},
            handler=training_handler("training_register"), cost_hint=_CHEAP, approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="inspection_review",
            description="基于完整回归记录并行评审数据、视觉、实验和质量，只读分析，返回后台 job_id。",
            parameters={"solution_id": {"type": "string", "description": "方案 ID"},
                        "evidence_id": {"type": "string", "description": "experiment_list 中的 review.evidence_id"},
                        "route_id": {"type": "string", "optional": True,
                                     "description": "按预检的 review_route.id 执行，不同时指定手动模式"},
                        "approve_primary": {"type": "boolean", "optional": True,
                                            "description": "仅用户明确允许向预览中的主模型发送汇总数字时设为 true"},
                        "cross_review": {"type": "boolean", "optional": True,
                                         "description": "明确批准两轮本地模型互审时设为 true，须同时启用 use_model"},
                        "use_model": {"type": "boolean", "optional": True,
                                      "description": "明确获批且 local_review 可用时才启用本地模型摘要复核"}},
            handler=_safe(inspection_review), cost_hint=_CHEAP, approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="experiment_threshold",
            description="仅用已核验的二分类回归得分试算阈值，不重新推理或写入。以 best 为准，stop 非空即停止。",
            parameters={"solution_id": {"type": "string", "description": "当前项目方案 ID"},
                        "evidence_id": {"type": "string", "description": "experiment_list 返回的 review.evidence_id"},
                        "threshold": {"type": "number", "description": "候选阈值 (0,1]"}},
            handler=_safe(experiment_threshold), readonly=True, cost_hint=_FREE, approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="experiment_start",
            description="用方案当前参数和最多 8 组候选参数后台试跑回归集，返回 job_id。不会修改方案。",
            parameters={"solution_id": {"type": "string", "description": "方案 ID"},
                        "experience_id": {"type": "string", "description": "仅试跑匹配的项目经验，需 context_id，不传 candidates", "optional": True},
                        "goal": {"type": "object", "optional": True, "description": "仅多轮调参可传用户明确的回归目标，max_fn 漏检张数上限、max_fp 误检张数上限，两个非负整数必填。达标提前停止，未达标不推荐采用。"},
                        "adaptive_budget": {"type": "integer", "optional": True, "description": "明确获批的多轮候选上限 1–8，另跑一次基线，必须传 context_id 和 evidence_id，不能同时指定候选、经验或单独复测"},
                        "evidence_id": {"type": "string", "optional": True, "description": "仅多轮实验传 review.evidence_id"},
                        "baseline_only": {"type": "boolean", "description": "仅复测当前版本，不传 candidates", "optional": True},
                        "context_id": {"type": "string", "description": "experiment_list 预检返回的 review.context_id", "optional": True},
                        "candidates": {"type": "array", "description": "参数补丁对象数组，省略时自动生成", "optional": True}},
            handler=_safe(experiment_start), cost_hint=_GPU, approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="experiment_list",
            description="不传 experiment_id 时预检当前方案、回归样本，提供误判分布、代表样本、对照图统计、单参数实验建议、版本对比和项目经验预览与历史，列出实验历史。传入实验 ID 查看各候选修复与新增误判。",
            parameters={"solution_id": {"type": "string", "description": "方案 ID"},
                        "experiment_id": {"type": "string", "description": "实验 ID", "optional": True}},
            handler=_safe(experiment_list), readonly=True, cost_hint=_CHEAP, approval_tier=ApprovalTier.ALLOW,
        ),
        Tool(
            name="experience_save",
            description="仅在用户确认后保存当前方案的版本对比经验，需预检返回的 experience_preview.id。",
            parameters={"solution_id": {"type": "string", "description": "方案 ID"},
                        "experience_id": {"type": "string", "description": "本次经验预览 ID"}},
            handler=_safe(experience_save), cost_hint=_CHEAP, approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="experiment_adopt",
            description="用户明确确认后采用实验推荐参数生成新版本，仍需重新试跑和部署检查。",
            parameters={"solution_id": {"type": "string", "description": "方案 ID"},
                        "experiment_id": {"type": "string", "description": "实验 ID"}},
            handler=_safe(experiment_adopt), cost_hint=_CHEAP, approval_tier=ApprovalTier.ASK,
        ),
        Tool(
            name="regression_eval",
            description="用回归集评估指定 run：输出 precision/recall/accuracy 与误判/漏判样本列表。",
            parameters={
                "run_id": {"type": "string", "description": "执行记录 ID"},
            },
            handler=_safe(regression_eval),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: feedback_store is not None,
        ),
        Tool(
            name="diagnostics_collect",
            description="采集只读诊断证据包（项目/需求/执行记录/反馈/设备状态/日志 trace），生成 bundle.json + report.md + zip。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
                "note": {"type": "string", "description": "问题现象备注（可选）", "optional": True},
            },
            handler=_safe(diagnostics_collect),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: diagnostics_service is not None,
        ),
        Tool(
            name="diagnostics_list",
            description="列出项目已采集的诊断证据包。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(diagnostics_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: diagnostics_service is not None,
        ),
        Tool(
            name="deployment_check",
            description="部署前检查：目标机环境（CUDA/Python/依赖）、方案版本、模型/权重与已验证 run，比较当前版与基线版的回归质量，返回 quality_gate 和 pass/warn/fail 检查项。",
            parameters={
                "solution_id": {"type": "string", "description": "方案 ID（可选，默认最新方案）", "optional": True},
                "target_env": {"type": "object", "description": "目标机画像（可选，如 {cuda: true, python: '3.12'}）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(deployment_check),
            readonly=True,
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: deployment_service is not None,
        ),
        Tool(
            name="deployment_package",
            description="生成部署交付包：模型元数据/权重 + 配置 + run_inspect.py + verify_install.py + manifest（sha256）+ zip。",
            parameters={
                "solution_id": {"type": "string", "description": "方案 ID（可选）", "optional": True},
                "target_env": {"type": "object", "description": "目标机画像（可选）", "optional": True},
                "include_weights": {"type": "boolean", "description": "是否携带外部模型权重（默认 true）", "optional": True},
                "images": {"type": "array", "description": "验证用样图路径列表（可选，默认取最新 run）", "optional": True},
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(deployment_package),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: deployment_service is not None,
        ),
        Tool(
            name="deployment_verify",
            description="在目标/当前环境运行部署包 verify_install.py 自检并记录结果。",
            parameters={
                "deployment_id": {"type": "string", "description": "部署包 ID"},
            },
            handler=_safe(deployment_verify),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: deployment_service is not None,
        ),
        Tool(
            name="deployment_accept",
            description="交付验收：校验包完整性/模型权重/自检结果/预期显示结果，记录验收清单与通过状态。",
            parameters={
                "deployment_id": {"type": "string", "description": "部署包 ID"},
                "expected_display": {"type": "string", "description": "安装后预期显示/行为"},
                "verifier": {"type": "string", "description": "验收人（可选）", "optional": True},
                "auto_verify": {"type": "boolean", "description": "未验证时自动运行自检（可选，默认 true）", "optional": True},
            },
            handler=_safe(deployment_accept),
            cost_hint=_CHEAP,
            approval_tier=ApprovalTier.ASK,
            check_fn=lambda: deployment_service is not None,
        ),
        Tool(
            name="deployment_list",
            description="列出项目部署包与验收状态。",
            parameters={
                "project_id": {"type": "string", "description": "项目 ID（可选）", "optional": True},
            },
            handler=_safe(deployment_list),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
            check_fn=lambda: deployment_service is not None,
        ),
        Tool(
            name="device_probe",
            description="探测本机环境（平台、CPU、GPU 可用性）。",
            parameters={},
            handler=_safe(device_probe),
            readonly=True,
            cost_hint=_FREE,
            approval_tier=ApprovalTier.ALLOW,
        ),
    ]

    tools: list[Tool] = []
    if include_engine:
        tools.extend(make_engine_tools(
            project_root=ctx.project_root,
            interactive_confirm=True,
            confirm=confirm or (lambda *_: False),
            approve_commands=True,
            todo_list=todo_list,
        ))
    tools.extend(industrial_tools)
    if delegate is not None:
        from ..engine.tools import tool_cancelled

        def parallel_review(args):
            return _json({"results": delegate(args["tasks"], cancelled=tool_cancelled)})

        tools.append(Tool(
            name="parallel_review",
            description="并行分配独立的文本分析任务给本地模型。无工具和会话历史。结果会返回当前主模型，禁止传入未授权数据。",
            parameters={"tasks": {"type": "array", "items": {"type": "string"},
                                  "description": "1 至 8 条自包含子任务，每条最多 4096 字符"}},
            handler=_safe(parallel_review), readonly=True, approval_tier=ApprovalTier.ASK,
        ))
    if mcp_manager is not None:
        try:
            tools.extend(mcp_manager.to_tools())
        except Exception:  # noqa: BLE001
            pass
    return tools


_STANDALONE_SCRIPT = '''#!/usr/bin/env python
"""导出的确定性视觉检测脚本（仅依赖 Pillow 与 numpy）。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
import numpy as np

DEFAULTS = {
    "score_threshold": 0.5,
    "min_area": 16,
    "dark_threshold": 40.0,
    "bright_threshold": 215.0,
    "area_ratio_threshold": 0.02,
    "pixel_ratio_threshold": 0.02,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def detect(image_path: Path, params: dict) -> dict:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        scale = 1.0
        if max(orig_w, orig_h) > 512:
            scale = 512.0 / max(orig_w, orig_h)
            rgb = rgb.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), Image.BILINEAR)
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    h, w = gray.shape
    mask = (gray < params["dark_threshold"]) | (gray > params["bright_threshold"])
    visited = np.zeros_like(mask, dtype=bool)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        visited[y0, x0] = True
        stack = [(y0, x0)]
        pixels = []
        minx = maxx = x0
        miny = maxy = y0
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            minx = min(minx, x); maxx = max(maxx, x)
            miny = min(miny, y); maxy = max(maxy, y)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        comps.append((len(pixels), miny, minx, maxx - minx + 1, maxy - miny + 1, pixels))
    kept = [c for c in comps if c[0] >= params["min_area"]]
    kept.sort(key=lambda c: (c[1], c[2], -c[0]))
    total = float(w * h) or 1.0
    anomaly_ratio = float(np.count_nonzero(mask)) / total
    inv = (1.0 / scale) if scale else 1.0
    defects = []
    max_area_ratio = 0.0
    image_mean = float(gray.mean())
    for area, y, x, bw, bh, pixels in kept:
        vals = [float(gray[py, px]) for py, px in pixels]
        mean_val = sum(vals) / len(vals) if vals else image_mean
        defect_type = "dark" if mean_val < image_mean else "bright"
        area_ratio = float(area) / total
        max_area_ratio = max(max_area_ratio, area_ratio)
        defects.append({
            "type": defect_type,
            "bbox": [int(round(x * inv)), int(round(y * inv)), max(1, int(round(bw * inv))), max(1, int(round(bh * inv)))],
            "score": round(min(1.0, area_ratio / params["area_ratio_threshold"]), 4),
            "area_ratio": round(area_ratio, 6),
        })
    score = 0.5 * min(1.0, max_area_ratio / params["area_ratio_threshold"]) + 0.5 * min(1.0, anomaly_ratio / params["pixel_ratio_threshold"])
    score = round(min(1.0, score), 4)
    verdict = "NG" if (score >= params["score_threshold"] or bool(defects)) else "OK"
    return {"score": score, "verdict": verdict, "defects": defects, "width": orig_w, "height": orig_h, "anomaly_ratio": round(anomaly_ratio, 6)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--images", nargs="*", default=None)
    parser.add_argument("--output", default=str(Path(__file__).with_name("results.json")))
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    params = {**DEFAULTS, **(cfg.get("params") or {})}
    images = args.images if args.images is not None else list(cfg.get("images") or [])
    workspace = Path(args.workspace)
    results = []
    for rel in sorted(images):
        path = Path(rel)
        if not path.is_absolute():
            path = workspace / rel
        outcome = detect(path, params)
        results.append({"file": rel, "sha256": sha256(path), **outcome})
    ng = sum(1 for item in results if item.get("verdict") == "NG")
    payload = {
        "results": results,
        "metrics": {"labeled": False, "total": len(results), "ng": ng, "ok": len(results) - ng, "ng_ratio": round(ng / len(results), 6) if results else 0.0},
    }
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload["metrics"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
