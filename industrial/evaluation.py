"""Shared label validation and unambiguous sample matching."""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

from .project import ProjectStore
from .runs import RunRecord
from .samples import publish_once
from .util import canonical_json, read_json, safe_segment, stable_hash


def norm_verdict(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text in ("NG", "BAD", "DEFECT", "不良", "缺陷"):
        return "NG"
    if text in ("OK", "GOOD", "PASS", "\u826f\u54c1", "\u5408\u683c"):
        return "OK"
    raise ValueError(f"判定取值无效: {value!r}（应为 OK/NG）")


def sample_path(value: str) -> str:
    return PurePosixPath(value.replace("\\", "/")).as_posix()


def match_labels(results: list[dict], labels: dict[str, str]) -> dict[str, str]:
    """Only fall back to a bare filename if unique on both sides."""
    paths = [sample_path(row["file"]) for row in results]
    counts = Counter(PurePosixPath(path).name for path in paths)
    by_name = {}
    for path in labels:
        name = PurePosixPath(path).name
        by_name[name] = None if name in by_name else path

    matched = {}
    for path in paths:
        if path in labels:
            matched[path] = labels[path]
            continue
        name = PurePosixPath(path).name
        key = by_name.get(name)
        if key and counts[name] == 1 and name in (path, key):
            matched[path] = labels[key]
    return matched


@dataclass(frozen=True)
class EvaluationRecord:
    project_id: str
    run_id: str
    model_id: str
    model_hash: str
    input_hash: str
    results_hash: str
    source: str
    truth_path: str | None
    truth_hash: str
    labels: dict
    bindings: dict
    samples: list
    metrics: dict
    schema_version: int = 1

    def snapshot(self):
        body = asdict(self)
        return {**body, "id": "eval_" + stable_hash(body), "created_at": datetime.now().astimezone().isoformat(timespec="microseconds")}


def _directory(projects, run, user_id):
    workspace = projects.workspace(run.project_id, owner=user_id)
    return workspace.parent / "evaluations" / safe_segment(run.id, "run_id")


def _load(path, run):
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError("评估记录损坏")
    body = {k: v for k, v in data.items() if k not in ("id", "created_at")}
    if (data.get("project_id") != run.project_id or data.get("run_id") != run.id
            or data.get("id") != path.stem or path.stem != "eval_" + stable_hash(body)):
        raise ValueError("评估记录校验失败")
    return data


def history(projects: ProjectStore, run: RunRecord, user_id: str) -> list[dict]:
    records = [_load(path, run) for path in _directory(projects, run, user_id).glob("eval_*.json")]
    return sorted(records, key=lambda row: row["created_at"], reverse=True)


def _rate(n, d):
    return round(n / d, 6) if d else None


def build_snapshot(run: RunRecord, labels: dict, source: str, *, bindings=None, truth_path=None) -> dict:
    if run.status != "succeeded" or not run.results or not labels:
        raise ValueError("评估需要成功的运行记录和非空真值集")
    if len(run.results) != len(run.input_manifest) or stable_hash(run.input_manifest) != run.input_hash:
        raise ValueError("运行输入清单校验失败")
    keys = match_labels(run.results, {key: key for key in labels})
    counts = Counter()
    mismatches, stale = [], []
    for item, original in zip(run.results, run.input_manifest):
        if any(item.get(k) != original.get(k) for k in ("file", "sha256", "sample_id")):
            raise ValueError("检测结果与输入不一致")
        rel = sample_path(item["file"])
        key = keys.get(rel)
        if key is None:
            continue
        if bindings is not None and bindings.get(key) != item["sha256"]:
            stale.append(rel)
            continue
        truth, pred = labels[key], norm_verdict(item["verdict"])
        kind = {("NG", "NG"): "tp", ("NG", "OK"): "fn", ("OK", "NG"): "fp", ("OK", "OK"): "tn"}[truth, pred]
        counts[kind] += 1
        if truth != pred:
            mismatches.append({"file": rel, "expected": truth, "actual": pred,
                               "kind": "false_negative" if kind == "fn" else "false_positive"})
    tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
    matched = sum(counts.values())
    metrics = {
        "labeled": True, "matched": matched, "unmatched_truth": len(labels) - matched,
        "coverage": _rate(matched, len(labels)), "stale": stale, "mismatches": mismatches,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": _rate(tp, tp + fp), "recall": _rate(tp, tp + fn),
        "accuracy": _rate(tp + tn, matched), "false_positive_rate": _rate(fp, fp + tn),
        "false_negative_rate": _rate(fn, fn + tp),
    }
    return EvaluationRecord(
        project_id=run.project_id, run_id=run.id, model_id=run.model_id, model_hash=run.model_hash,
        input_hash=run.input_hash, results_hash=stable_hash(run.results), source=source,
        truth_path=truth_path, truth_hash=stable_hash([labels, bindings or {}]), labels=labels,
        bindings=bindings or {}, samples=run.input_manifest, metrics=metrics,
    ).snapshot()


def verify_snapshot(projects, run, user_id, snapshot):
    """Check the stored evidence against an independently recomputed snapshot."""
    path = _directory(projects, run, user_id) / (snapshot["id"] + ".json")
    if not path.is_file():
        raise ValueError("缺少与当前运行和真值匹配的评估快照，请重新打包")
    return _load(path, run)


def save_snapshot(projects, run, user_id, snapshot):
    path = _directory(projects, run, user_id) / (snapshot["id"] + ".json")
    if not path.exists():
        publish_once(path, canonical_json(snapshot).encode())
    return _load(path, run)


def evaluate(projects: ProjectStore, run: RunRecord, labels: dict, source: str, user_id: str,
             *, bindings=None, truth_path=None) -> dict:
    snapshot = build_snapshot(run, labels, source, bindings=bindings, truth_path=truth_path)
    stored = save_snapshot(projects, run, user_id, snapshot)
    return {**stored["metrics"], "evaluation_id": stored["id"], "truth_hash": stored["truth_hash"]}
