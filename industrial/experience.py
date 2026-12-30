"""Project-scoped, evidence-backed parameter comparisons. No automatic promotion."""

from .evaluation import build_snapshot, save_snapshot, verify_snapshot
from .runs import inspection_scope
from .samples import publish_once
from .util import canonical_json, read_json, safe_segment, stable_hash


POLICY = "verified-v1"


def policy(spec):
    # Unknown versions can be viewed, never used for a new trial.
    return POLICY if spec.get("experience_policy", POLICY) == POLICY else "off"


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
        version = service.solutions.get_version(record["solution_id"], ref["version"], user_id=service.uid)
        if (version.solution_id != record["solution_id"] or version.version != ref["version"]
                or version.spec_hash != stable_hash(version.spec) or run.spec_hash != version.spec_hash
                or run.status != "succeeded"):
            raise ValueError("历史方案版本或运行证据已变化")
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


def replay_result(service, trial, item):
    """Rebuild both scores from the frozen snapshots before counting a replay."""
    context = trial["context"]
    rows = sorted(trial["rows"], key=lambda row: row["index"])
    if [r["index"] for r in rows] != [0, 1] or rows[1]["changes"] != item["changes"]:
        raise ValueError("复验候选与经验不一致")
    metrics = []
    for row in rows:
        run = service.vision.get_run(row["run_id"], user_id=service.uid)
        expected = dict(item["base_params"])
        if row["index"]:
            expected.update(item["changes"])
        elif run.solution_id != context["solution_id"] or run.solution_version != context["version"]:
            raise ValueError("复验基线与方案不一致")
        if (run.status != "succeeded" or run.scope_hash != item["scope"] or run.params != expected or
                run.project_id != item["project_id"] or run.model_id != item["model_id"] or
                run.model_hash != item["model_hash"]):
            raise ValueError("复验条件不一致")
        safe_segment(row["evaluation_id"], "evaluation_id")
        stored = verify_snapshot(service.projects, run, service.uid, {"id": row["evaluation_id"]})
        snapshot = build_snapshot(run, stored["labels"], "regression", bindings=stored["bindings"])
        m = snapshot["metrics"]
        if (snapshot["id"] != row["evaluation_id"] or snapshot["truth_hash"] != context["truth_hash"]
                or m["matched"] != len(run.results) or m["matched"] != len(stored["labels"])
                or len(set(stored["bindings"].values())) != m["matched"]
                or set(stored["labels"].values()) != {"OK", "NG"}):
            raise ValueError("复验证据缺失、重复或类别不全")
        metrics.append(m)
    old, new = metrics
    errors = [{x["file"] for x in m["mismatches"]} for m in metrics]
    if errors[1] - errors[0] or any(new[k] > old[k] for k in ("fp", "fn")):
        return "regressed"
    return "improved" if errors[0] - errors[1] else "unchanged"


def _replays(service, sid, records):
    # Bound reads to the same 20 experiments as the solution's history panel.
    paths = sorted(service._root(sid).glob("exp_*.json"),
                   key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    results, skipped = {}, 0
    for path in paths[:20]:
        try:
            trial = service.get(sid, path.stem)
            key = trial.get("experience_id")
            if key not in records:
                continue
            truth = trial["context"]["truth_hash"]
            seen = results.setdefault(key, {})
            if truth not in seen:
                seen[truth] = replay_result(service, trial, records[key])
        except (KeyError, ValueError, TypeError, OSError, AttributeError):
            skipped += 1
    return results, skipped


def require_source(service, context, params, key):
    project = service.projects.get(context["project_id"], owner=service.uid)
    history, _ = recall(service, context, project.spec, params, requested=key)
    match = next((r for r in history if r["id"] == key and not r["reason"]), None)
    if not match:
        raise ValueError("经验已失效或条件不匹配，请刷新预检")
    return match


def _errors(metrics):
    return {k for k in ("fn", "fp") if metrics[k]}


def _rank(item, current, outcomes, truth_hash):
    previous = _errors(item["before"])
    match = "unknown"
    if current and _errors(current):
        target = _errors(current)
        match = "exact" if target == previous else "partial" if target & previous else "different"
    item["error_match"] = match
    item["replays"] = dict(total=len(outcomes), current=outcomes.get(truth_hash),
                           **{k: list(outcomes.values()).count(k) for k in ("improved", "unchanged", "regressed")})
    if not item["reason"] and outcomes.get(truth_hash) in ("regressed", "unchanged"):
        item["reason"] = "当前回归集复验已退化或无改善"
        item["caution"] = True
    score = {"exact": 2, "partial": 1, "different": 0, "unknown": 0}[match]
    stats = item["replays"]
    return (not item["reason"], item["caution"], score, stats["current"] == "improved",
            -stats["regressed"], stats["improved"], item["same_set"])


def recall(service, context, spec, params, *, current=None, limit=5, requested=None):
    """Rank comparable errors, keeping one relevant negative example for review."""
    pid = context["project_id"]
    scope = inspection_scope(spec)
    records, saved_at = {}, {}
    skipped = 0
    for path in _root(service, pid).glob("expnote_*.json"):
        if requested is not None and path.stem != requested:
            continue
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
            elif policy(spec) == "off":
                reason = "项目已停用经验复验或策略版本不受支持"
            caution = (item["scope"] == scope and item["model_id"] == context["model_id"]
                       and item["model_hash"] == context["model_hash"] and params == item["base_params"]
                       and (item["outcome"] != "improved" or item["introduced"] > 0))
            saved_at[path.stem] = path.stat().st_mtime_ns
            records[path.stem] = dict(item, reason=reason, caution=caution,
                                      same_set=item["truth_hash"] == context["truth_hash"])
        except (OSError, ValueError, KeyError, TypeError):
            skipped += 1
    replays, invalid = _replays(service, context["solution_id"], records) if records else ({}, 0)
    skipped += invalid
    ranked = []
    for key, item in records.items():
        try:
            rank = _rank(item, current, replays.get(key, {}), context["truth_hash"])
            ranked.append((rank, saved_at[key], key, item))
        except (KeyError, TypeError, ValueError):
            skipped += 1
    results = []
    for _, _, _, item in sorted(ranked, reverse=True):
        if len(results) >= limit and (not item["caution"] or any(r["caution"] for r in results)):
            continue
        try:
            _check_evidence(service, item)
        except (OSError, ValueError, KeyError, TypeError):
            skipped += 1
            continue
        if len(results) >= limit:
            results[-1] = item
            break
        results.append(item)
    return results, skipped
