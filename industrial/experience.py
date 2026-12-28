"""Project-scoped, evidence-backed parameter comparisons. No automatic promotion."""

from .evaluation import build_snapshot, save_snapshot, verify_snapshot
from .runs import inspection_scope
from .samples import publish_once
from .util import canonical_json, read_json, safe_segment, stable_hash


def _root(service, pid):
    return service.projects.workspace(pid, owner=service.uid).parent / "experiences"


def preview(service, context, spec, report):
    gate = report["gate"]
    if not gate or not gate.get("baseline") or "introduced" not in gate:
        return None
    before, after = gate["baseline"], gate["candidate"]
    old = service.vision.get_run(before["run_id"], user_id=service.uid)
    new = service.vision.get_run(after["run_id"], user_id=service.uid)
    if any(r.project_id != context["project_id"] or r.model_id != context["model_id"]
           or r.model_hash != context["model_hash"] for r in (old, new)):
        return None
    if old.scope_hash != inspection_scope(spec) or new.scope_hash != old.scope_hash:
        report["warnings"].append("工况已变化或历史运行缺少工况记录，不能保存为可比经验")
        return None
    changes = {k: v for k, v in new.params.items() if v != old.params.get(k)}
    if not changes or old.params.keys() != new.params.keys():
        return None
    delta = [after[k] - before[k] for k in ("fn", "fp")]
    if min(delta) < 0 < max(delta):
        outcome = "tradeoff"
    elif max(delta) > 0:
        outcome = "worse"
    elif min(delta) < 0:
        outcome = "improved"
    else:
        outcome = "unchanged"
    body = dict(solution_id=context["solution_id"], project_id=context["project_id"],
                model_id=new.model_id, model_hash=new.model_hash, scope=inspection_scope(spec),
                truth_hash=context["truth_hash"], ok=report["ok"], ng=report["ng"],
                unique_images=report["unique_images"], before=before, after=after,
                base_params=old.params, changes=changes, outcome=outcome,
                passed=gate["status"] == "pass", fixed=len(gate["fixed"]),
                introduced=len(gate["introduced"]))
    return dict(body, id="expnote_" + stable_hash(body))


def save(service, sid, expected_id):
    report = service.review(sid)
    record = report.get("experience_preview")
    if not record or record["id"] != expected_id:
        raise ValueError("复测证据或项目条件已变化，请重新检查后再保存")
    context, labels, bindings, _, _ = service._inputs(sid)
    if stable_hash(context) != report["context_id"]:
        raise ValueError("方案或回归集已变化，请重新检查")
    for role in ("before", "after"):
        ref = record[role]
        run = service.vision.get_run(ref["run_id"], user_id=service.uid)
        snapshot = build_snapshot(run, labels, "regression", bindings=bindings)
        if snapshot["id"] != ref["evaluation_id"]:
            raise ValueError("复测结果已变化，请重新检查")
        save_snapshot(service.projects, run, service.uid, snapshot)
    path = _root(service, context["project_id"]) / (record["id"] + ".json")
    publish_once(path, canonical_json(record).encode())
    if read_json(path) != record:
        raise ValueError("已有经验记录校验失败")
    return record


def _check_evidence(service, record):
    for role in ("before", "after"):
        ref = record[role]
        run = service.vision.get_run(ref["run_id"], user_id=service.uid)
        expected = dict(record["base_params"])
        if role == "after":
            expected.update(record["changes"])
        if (run.scope_hash != record["scope"] or run.project_id != record["project_id"] or run.solution_id != record["solution_id"]
                or run.solution_version != ref["version"] or run.params != expected
                or run.model_hash != record["model_hash"] or run.model_id != record["model_id"]):
            raise ValueError("原始版本与经验不一致")
        if not isinstance(ref["evaluation_id"], str) or not ref["evaluation_id"].startswith("eval_"):
            raise ValueError("评估标识无效")
        safe_segment(ref["evaluation_id"], "evaluation_id")
        stored = verify_snapshot(service.projects, run, service.uid, {"id": ref["evaluation_id"]})
        actual = build_snapshot(run, stored["labels"], "regression", bindings=stored["bindings"])
        if (actual["id"] != ref["evaluation_id"] or actual["truth_hash"] != record["truth_hash"]
                or any(actual["metrics"][k] != ref[k] for k in ("fn", "fp"))):
            raise ValueError("历史评估已变化")


def recall(service, context, spec, params, *, limit=5):
    """Prefer usable comparisons, then the newest records. Never use a different project."""
    pid = context["project_id"]
    scope = inspection_scope(spec)
    rows = []
    skipped = 0
    for path in _root(service, pid).glob("expnote_*.json"):
        try:
            item = read_json(path)
            if not isinstance(item, dict) or item.get("id") != path.stem:
                raise ValueError()
            body = {k: v for k, v in item.items() if k != "id"}
            if "expnote_" + stable_hash(body) != path.stem or body["project_id"] != pid:
                raise ValueError()
            reason = ""
            if item["model_id"] != context["model_id"] or item["model_hash"] != context["model_hash"]:
                reason = "模型或权重不同"
            elif scope != item["scope"]:
                reason = "项目条件已变化"
            elif not spec.get("workpiece") or not spec.get("defect_types"):
                reason = "保存时未明确工件或缺陷类型"
            elif item["outcome"] != "improved" or not item["passed"] or item["introduced"]:
                reason = "未通过门禁、没有改善或有新增误判"
            elif not item["ok"] or not item["ng"] or item["unique_images"] != item["ok"] + item["ng"]:
                reason = "历史样本类别不全或存在重复"
            elif params != item["base_params"]:
                reason = "当前参数与历史基线不同"
            rows.append((not reason, path.stat().st_mtime_ns, dict(
                item, reason=reason, same_set=item["truth_hash"] == context["truth_hash"])))
        except (OSError, ValueError, KeyError, TypeError):
            skipped += 1
    results = []
    for _, _, item in sorted(rows, key=lambda row: row[:2], reverse=True):
        try:
            _check_evidence(service, item)
        except (OSError, ValueError, KeyError, TypeError):
            skipped += 1
            continue
        results.append(item)
        if len(results) >= limit:
            break
    return results, skipped
