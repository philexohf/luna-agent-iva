"""效果反馈工单、基线/当前版本对比与回归集评测。"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from .project import ProjectStore
from .runs import RunRecord, RunStore
from .util import atomic_write_json, now_iso, read_json, resolve_within, safe_segment

FEEDBACK_KINDS = ("false_positive", "false_negative", "other")
PRIORITIES = ("high", "medium", "low")


def norm_verdict(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text in ("NG", "BAD", "DEFECT", "不良", "缺陷"):
        return "NG"
    return "OK"


def _sample_result(record: RunRecord | None, sample: str) -> dict[str, Any] | None:
    if record is None or not sample:
        return None
    wanted = str(sample).replace("\\", "/")
    base = Path(wanted).name
    for item in record.results:
        rel = str(item.get("file", "")).replace("\\", "/")
        if rel == wanted or Path(rel).name == base:
            return {
                "run_id": record.id,
                "status": record.status,
                "solution_id": record.solution_id,
                "solution_version": record.solution_version,
                "verdict": str(item.get("verdict", "OK")),
                "score": item.get("score"),
                "defect_count": len(item.get("defects") or []),
                "file": rel,
                "started_at": record.started_at,
            }
    return None


class FeedbackStore:
    def __init__(self, projects: ProjectStore, runs: RunStore):
        self.projects = projects
        self.runs = runs

    def _dir(self, project_id: str, user_id: str | None) -> Path:
        self.projects.get(project_id, owner=user_id)
        path = self.projects.base_dir / "projects" / safe_segment(project_id, "project_id") / "feedback"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _regression_path(self, project_id: str) -> Path:
        return self.projects.base_dir / "projects" / safe_segment(project_id, "project_id") / "regression.json"

    def latest_run_for_sample(self, project_id: str, sample: str, user_id: str) -> RunRecord | None:
        if not sample:
            return None
        for record in self.runs.list(project_id, user_id=user_id, limit=100):
            if _sample_result(record, sample) is not None:
                return record
        return None

    def previous_run_for_sample(
        self,
        project_id: str,
        sample: str,
        user_id: str,
        *,
        exclude_run_id: str | None = None,
        before: str | None = None,
    ) -> RunRecord | None:
        for record in self.runs.list(project_id, user_id=user_id, limit=100):
            if exclude_run_id and record.id == exclude_run_id:
                continue
            if before and record.started_at and record.started_at > before:
                continue
            if _sample_result(record, sample) is not None:
                return record
        return None

    # ---------- 工单 ----------

    def create(
        self,
        project_id: str,
        *,
        kind: str,
        sample: str = "",
        expected_verdict: str = "",
        actual_verdict: str = "",
        priority: str = "medium",
        expected: str = "",
        note: str = "",
        solution_id: str | None = None,
        solution_version: int | None = None,
        baseline_run_id: str | None = None,
        current_run_id: str | None = None,
        user_id: str = "default",
        feedback_id: str | None = None,
    ) -> dict[str, Any]:
        self.projects.get(project_id, owner=user_id)
        if kind not in FEEDBACK_KINDS:
            raise ValueError(f"参数错误: kind 必须是 {FEEDBACK_KINDS} 之一")
        if priority not in PRIORITIES:
            raise ValueError(f"参数错误: priority 必须是 {PRIORITIES} 之一")
        sample_rel = ""
        if sample:
            workspace = self.projects.workspace(project_id, owner=user_id)
            try:
                path = resolve_within(workspace, sample)
            except ValueError as exc:
                raise ValueError(f"安全拒绝: 样本路径越出工作区: {sample}") from exc
            if not path.is_file():
                raise ValueError(f"参数错误: 样本文件不存在: {sample}")
            sample_rel = path.relative_to(workspace).as_posix()
        if not expected_verdict:
            expected_verdict = "OK" if kind == "false_positive" else "NG"
        expected_v = norm_verdict(expected_verdict)
        actual_provided = bool(str(actual_verdict or "").strip())
        if not actual_verdict:
            actual_verdict = "NG" if kind == "false_positive" else "OK"
        actual_v = norm_verdict(actual_verdict)

        # 自动关联当前/基线 run
        cur = self.runs.get(current_run_id, user_id=user_id) if current_run_id else None
        if cur is None and sample_rel:
            cur = self.latest_run_for_sample(project_id, sample_rel, user_id)
        cur_res = _sample_result(cur, sample_rel)
        if cur_res:
            current_run_id = cur.id
            if not actual_provided:
                actual_v = norm_verdict(cur_res.get("verdict"))
        base = self.runs.get(baseline_run_id, user_id=user_id) if baseline_run_id else None
        if base is None and sample_rel:
            base = self.previous_run_for_sample(
                project_id,
                sample_rel,
                user_id,
                exclude_run_id=current_run_id,
                before=cur.started_at if cur else None,
            )
        if base is not None:
            baseline_run_id = base.id

        fb_id = safe_segment(feedback_id, "feedback_id") if feedback_id else f"fb_{uuid.uuid4().hex[:12]}"
        folder = self._dir(project_id, user_id)
        target = folder / f"{fb_id}.json"
        if target.exists():
            raise ValueError(f"参数错误: 反馈工单已存在: {fb_id}")
        record = {
            "id": fb_id,
            "project_id": project_id,
            "owner": user_id,
            "kind": kind,
            "sample": sample_rel,
            "expected_verdict": expected_v,
            "actual_verdict": actual_v,
            "priority": priority,
            "expected": str(expected or ""),
            "note": str(note or ""),
            "solution_id": solution_id,
            "solution_version": solution_version,
            "baseline_run_id": baseline_run_id,
            "current_run_id": current_run_id,
            "status": "open",
            "created_at": now_iso(),
            "updated_at": now_iso(),
        }
        atomic_write_json(target, record)
        self.projects.trace(project_id, "feedback.create", fb_id, {"kind": kind, "sample": sample_rel}, owner=user_id)
        return record

    def get(self, feedback_id: str, *, user_id: str = "default") -> dict[str, Any]:
        needle = safe_segment(feedback_id, "feedback_id")
        for project in self.projects.list(owner=user_id):
            data = read_json(self._dir(project.id, user_id) / f"{needle}.json")
            if isinstance(data, dict) and data.get("owner") == str(user_id):
                return data
        raise KeyError(f"反馈工单不存在: {feedback_id}")

    def list(self, project_id: str, *, user_id: str = "default", status: str | None = None) -> list[dict[str, Any]]:
        folder = self._dir(project_id, user_id)
        items: list[dict[str, Any]] = []
        for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = read_json(path)
            if isinstance(data, dict) and data.get("owner") == str(user_id):
                if status and data.get("status") != status:
                    continue
                items.append(data)
        return items

    def update_status(self, feedback_id: str, status: str, *, user_id: str = "default") -> dict[str, Any]:
        if status not in ("open", "verified", "closed"):
            raise ValueError("参数错误: status 只支持 open / verified / closed")
        fb = self.get(feedback_id, user_id=user_id)
        fb["status"] = status
        fb["updated_at"] = now_iso()
        target = self._dir(fb["project_id"], user_id) / f"{fb['id']}.json"
        atomic_write_json(target, fb)
        self.projects.trace(fb["project_id"], "feedback.status", f"{fb['id']} → {status}", owner=user_id)
        return fb

    def compare(
        self,
        feedback_id: str,
        *,
        baseline_run_id: str | None = None,
        current_run_id: str | None = None,
        user_id: str = "default",
    ) -> dict[str, Any]:
        fb = self.get(feedback_id, user_id=user_id)
        sample = str(fb.get("sample") or "")
        current = self.runs.get(current_run_id, user_id=user_id) if current_run_id else None
        if current is None and fb.get("current_run_id"):
            try:
                current = self.runs.get(str(fb["current_run_id"]), user_id=user_id)
            except KeyError:
                current = None
        if current is None and sample:
            current = self.latest_run_for_sample(fb["project_id"], sample, user_id)
        base = self.runs.get(baseline_run_id, user_id=user_id) if baseline_run_id else None
        if base is None and fb.get("baseline_run_id"):
            try:
                base = self.runs.get(str(fb["baseline_run_id"]), user_id=user_id)
            except KeyError:
                base = None
        if base is None and sample:
            base = self.previous_run_for_sample(
                fb["project_id"],
                sample,
                user_id,
                exclude_run_id=current.id if current else None,
                before=current.started_at if current else None,
            )
        base_res = _sample_result(base, sample)
        cur_res = _sample_result(current, sample)
        changed = None
        if base_res and cur_res:
            changed = (
                base_res.get("verdict") != cur_res.get("verdict")
                or base_res.get("score") != cur_res.get("score")
                or base_res.get("defect_count") != cur_res.get("defect_count")
            )
        return {
            "feedback_id": feedback_id,
            "sample": sample,
            "kind": fb.get("kind"),
            "expected_verdict": fb.get("expected_verdict"),
            "expected": fb.get("expected"),
            "priority": fb.get("priority"),
            "baseline": base_res,
            "current": cur_res,
            "changed": changed,
            "verdict_fixed": bool(
                cur_res and base_res and cur_res.get("verdict") == fb.get("expected_verdict") and base_res.get("verdict") != fb.get("expected_verdict")
            ),
        }

    # ---------- 回归集 ----------

    def add_regression(
        self,
        project_id: str,
        *,
        sample: str,
        expected_verdict: str,
        user_id: str = "default",
        feedback_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        workspace = self.projects.workspace(project_id, owner=user_id)
        try:
            path = resolve_within(workspace, sample)
        except ValueError as exc:
            raise ValueError(f"安全拒绝: 样本路径越出工作区: {sample}") from exc
        if not path.is_file():
            raise ValueError(f"参数错误: 样本文件不存在: {sample}")
        rel = path.relative_to(workspace).as_posix()
        entry = {
            "sample": rel,
            "expected_verdict": norm_verdict(expected_verdict),
            "feedback_id": feedback_id,
            "note": str(note or ""),
            "added_at": now_iso(),
        }
        regs = self.list_regression(project_id, user_id=user_id)
        regs = [r for r in regs if r.get("sample") != rel]
        regs.append(entry)
        atomic_write_json(self._regression_path(project_id), {"project_id": project_id, "entries": regs})
        self.projects.trace(project_id, "regression.add", rel, {"expected_verdict": entry["expected_verdict"]}, owner=user_id)
        return entry

    def list_regression(self, project_id: str, *, user_id: str = "default") -> list[dict[str, Any]]:
        self.projects.get(project_id, owner=user_id)
        data = read_json(self._regression_path(project_id), {})
        entries = data.get("entries") if isinstance(data, dict) else None
        return [dict(x) for x in entries] if isinstance(entries, list) else []

    def evaluate_regression(self, run_id: str, *, user_id: str = "default") -> dict[str, Any]:
        record = self.runs.get(run_id, user_id=user_id)
        regs = self.list_regression(record.project_id, user_id=user_id)
        if not regs:
            return {"run_id": run_id, "labeled": False, "note": "回归集为空，请先添加回归样本", "total": 0}
        wanted: dict[str, str] = {}
        for r in regs:
            sample = str(r.get("sample") or "")
            wanted[sample] = norm_verdict(r.get("expected_verdict"))
            wanted[Path(sample).name] = norm_verdict(r.get("expected_verdict"))
        tp = fp = tn = fn = matched = 0
        mismatches: list[dict[str, Any]] = []
        for item in record.results:
            rel = str(item.get("file", "")).replace("\\", "/")
            truth = wanted.get(rel) or wanted.get(Path(rel).name)
            if truth is None:
                continue
            matched += 1
            pred = norm_verdict(item.get("verdict"))
            if truth == "NG" and pred == "NG":
                tp += 1
            elif truth == "NG" and pred == "OK":
                fn += 1
                mismatches.append({"file": rel, "expected": truth, "actual": pred, "kind": "false_negative"})
            elif truth == "OK" and pred == "NG":
                fp += 1
                mismatches.append({"file": rel, "expected": truth, "actual": pred, "kind": "false_positive"})
            else:
                tn += 1
        return {
            "run_id": run_id,
            "labeled": True,
            "total": matched,
            "regression_size": len(regs),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(tp / (tp + fp), 6) if (tp + fp) else None,
            "recall": round(tp / (tp + fn), 6) if (tp + fn) else None,
            "accuracy": round((tp + tn) / matched, 6) if matched else None,
            "mismatches": mismatches,
        }
