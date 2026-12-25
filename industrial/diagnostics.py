"""诊断证据包：只读汇总项目/执行/设备/日志证据并打包，供问题排查使用。"""

from __future__ import annotations

import json
import platform
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Any

from .project import ProjectStore
from .requirements import assess_requirements
from .util import atomic_write_json, atomic_write_text, now_iso, read_json, safe_segment


class DiagnosticsService:
    def __init__(
        self,
        projects: ProjectStore,
        *,
        data_dir: str | Path,
        runs=None,
        solutions=None,
        sessions=None,
        acquisition=None,
        trigger=None,
        knowledge=None,
        feedback=None,
        jobs=None,
    ):
        self.projects = projects
        self.data_dir = Path(data_dir).resolve()
        self.runs = runs
        self.solutions = solutions
        self.sessions = sessions
        self.acquisition = acquisition
        self.trigger = trigger
        self.knowledge = knowledge
        self.feedback = feedback
        self.jobs = jobs

    def _diag_root(self, project_id: str) -> Path:
        path = self.data_dir / "projects" / safe_segment(project_id, "project_id") / "diagnostics"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _safe_call(self, label: str, fn) -> Any:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{label}: {type(exc).__name__}: {exc}"}

    def collect(self, project_id: str, *, user_id: str = "default", note: str = "") -> dict[str, Any]:
        project = self.projects.get(project_id, owner=user_id)
        workspace = self.projects.workspace(project_id, owner=user_id)
        diag_id = f"diag_{uuid.uuid4().hex[:12]}"
        out_dir = self._diag_root(project_id) / diag_id
        out_dir.mkdir(parents=True, exist_ok=True)

        runs_data: list[dict[str, Any]] = []
        if self.runs is not None:
            raw_runs = self._safe_call("runs", lambda: [r.to_dict() for r in self.runs.list(project_id, user_id=user_id, limit=10)])
            runs_data = raw_runs if isinstance(raw_runs, list) else [raw_runs]
        bundle: dict[str, Any] = {
            "diagnostics_id": diag_id,
            "generated_at": now_iso(),
            "note": str(note or ""),
            "user_id": user_id,
            "project": project.to_dict(),
            "memory": self._safe_call("memory", lambda: self.projects.read_memory(project_id, owner=user_id)),
            "requirements": self._safe_call("requirements", lambda: assess_requirements(project.spec)),
            "files": self._safe_call("files", lambda: self.projects.list_workspace(project_id, owner=user_id)),
            "solutions": self._safe_call(
                "solutions",
                lambda: [s.to_dict() for s in self.solutions.list(project_id, user_id=user_id)] if self.solutions else [],
            ),
            "runs": runs_data,
            "traces": self._safe_call("traces", lambda: self.projects.list_traces(project_id, limit=150)),
            "sessions": self._safe_call(
                "sessions",
                lambda: self.sessions.list(project_id, user_id=user_id) if self.sessions else [],
            ),
            "feedback": self._safe_call(
                "feedback",
                lambda: self.feedback.list(project_id, user_id=user_id) if self.feedback else [],
            ),
            "regression": self._safe_call(
                "regression",
                lambda: self.feedback.list_regression(project_id, user_id=user_id) if self.feedback else [],
            ),
            "cycles": self._safe_call(
                "cycles",
                lambda: self.trigger.list_cycles(project_id, user_id=user_id, limit=20) if self.trigger else [],
            ),
            "cameras": self._safe_call("cameras", lambda: self.acquisition.list_cameras() if self.acquisition else []),
            "plcs": self._safe_call("plcs", lambda: self.trigger.list_plcs() if self.trigger else []),
            "snapshots": self._safe_call(
                "snapshots",
                lambda: self.acquisition.list_snapshots(limit=20) if self.acquisition else [],
            ),
            "knowledge": self._safe_call(
                "knowledge",
                lambda: self.knowledge.summary(project_id=project_id, user_id=user_id) if self.knowledge else {},
            ),
            "jobs": self._safe_call(
                "jobs",
                lambda: [j.to_dict() for j in self.jobs.list(owner=user_id, limit=20)] if self.jobs else [],
            ),
            "environment": {
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "workspace": str(workspace),
            },
        }
        atomic_write_json(out_dir / "bundle.json", bundle)
        report = self._render_report(bundle)
        atomic_write_text(out_dir / "report.md", report)
        manifest = {
            "diagnostics_id": diag_id,
            "project_id": project_id,
            "owner": user_id,
            "created_at": bundle["generated_at"],
            "note": str(note or ""),
            "dir": str(out_dir),
            "zip_path": str(out_dir / f"{diag_id}.zip"),
        }
        atomic_write_json(out_dir / "manifest.json", manifest)
        zip_path = out_dir / f"{diag_id}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("bundle.json", json.dumps(bundle, ensure_ascii=False, indent=2, default=str))
            zf.writestr("report.md", report)
        self.projects.trace(project_id, "diagnostics.collect", diag_id, {"note": str(note or "")}, owner=user_id)
        return {
            "ok": True,
            "diagnostics_id": diag_id,
            "dir": str(out_dir),
            "zip_path": str(zip_path),
            "summary": {
                "runs": len(runs_data) if isinstance(runs_data, list) else 0,
                "traces": len(bundle["traces"]) if isinstance(bundle["traces"], list) else 0,
                "feedback": len(bundle["feedback"]) if isinstance(bundle["feedback"], list) else 0,
                "cameras": len(bundle["cameras"]) if isinstance(bundle["cameras"], list) else 0,
                "plcs": len(bundle["plcs"]) if isinstance(bundle["plcs"], list) else 0,
            },
        }

    @staticmethod
    def _render_report(bundle: dict[str, Any]) -> str:
        project = bundle.get("project") or {}
        req = bundle.get("requirements") or {}
        runs = bundle.get("runs") or []
        feedback = bundle.get("feedback") or []
        lines = [
            f"# 诊断证据包 {bundle.get('diagnostics_id')}",
            "",
            f"- 生成时间：{bundle.get('generated_at')}",
            f"- 项目：{project.get('name')} ({project.get('id')})",
            f"- 备注：{bundle.get('note') or '无'}",
            "",
            "## 需求采集概况",
            f"- 完整：{req.get('complete')}",
            f"- 缺失关键项：{', '.join(req.get('missing_required') or []) or '无'}",
            f"- 最晚决定时间：{req.get('latest_decision_time')}",
            "",
            "## 最近执行记录",
        ]
        if isinstance(runs, list) and runs:
            for run in runs[:10]:
                if isinstance(run, dict):
                    lines.append(
                        f"- {run.get('id')} · {run.get('status')} · 模型 {run.get('model_id')} · "
                        f"指标 {json.dumps(run.get('metrics') or {}, ensure_ascii=False)}"
                    )
        else:
            lines.append("- 无")
        lines.extend(["", "## 效果反馈工单"])
        if isinstance(feedback, list) and feedback:
            for fb in feedback[:20]:
                lines.append(
                    f"- {fb.get('id')} · {fb.get('kind')} · 样本 {fb.get('sample')} · "
                    f"期望 {fb.get('expected_verdict')} / 实际 {fb.get('actual_verdict')} · 优先级 {fb.get('priority')} · {fb.get('status')}"
                )
        else:
            lines.append("- 无")
        cameras = bundle.get("cameras") or []
        plcs = bundle.get("plcs") or []
        lines.extend(["", "## 设备状态"])
        if isinstance(cameras, list) and cameras:
            for cam in cameras:
                if isinstance(cam, dict):
                    lines.append(f"- 相机 {cam.get('id')} · {cam.get('type')} · 可用 {cam.get('available')}")
        else:
            lines.append("- 相机：无")
        if isinstance(plcs, list) and plcs:
            for plc in plcs:
                if isinstance(plc, dict):
                    lines.append(f"- PLC {plc.get('id')} · {plc.get('type')} · 可用 {plc.get('available')}")
        else:
            lines.append("- PLC：无")
        lines.extend([
            "",
            "## 排查说明",
            "- 本证据包只做只读收集，不包含生产控制动作；请在 plan 只读阶段基于证据给出排查步骤与可能原因。",
            "- 需要补充：现场日志、错误截图、相机/PLC 指示灯状态、触发时刻与 run_id 对应关系。",
        ])
        return "\n".join(lines) + "\n"

    def list(self, project_id: str, *, user_id: str = "default", limit: int = 20) -> list[dict[str, Any]]:
        self.projects.get(project_id, owner=user_id)
        root = self._diag_root(project_id)
        items: list[dict[str, Any]] = []
        for folder in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not folder.is_dir():
                continue
            manifest = read_json(folder / "manifest.json")
            if isinstance(manifest, dict) and manifest.get("owner") == str(user_id):
                items.append(manifest)
            if len(items) >= max(1, int(limit)):
                break
        return items

    def get(self, diagnostics_id: str, *, user_id: str = "default") -> dict[str, Any]:
        needle = safe_segment(diagnostics_id, "diagnostics_id")
        for project in self.projects.list(owner=user_id):
            data = read_json(self._diag_root(project.id) / needle / "bundle.json")
            if isinstance(data, dict) and data.get("user_id") == str(user_id):
                return data
        raise KeyError(f"诊断证据包不存在: {diagnostics_id}")
