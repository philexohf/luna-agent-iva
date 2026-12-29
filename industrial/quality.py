"""Compare release evidence on one frozen regression set, without running inference."""

from .evaluation import build_snapshot, norm_verdict, sample_path, save_snapshot, verify_snapshot
from .feedback import FeedbackStore
from .vision.runner import verified_run


def quality_gate(service, pid, version, candidate, uid, *, persist=False, acceptance=None):
    # Review and acceptance must keep the caller's pinned run, even if it is missing.
    return _assess(service, pid, version, uid, candidate=candidate, persist=persist, acceptance=acceptance)[1]


def deployment_evidence(service, pid, version, uid, *, images=None, persist=False):
    """Select and score against the same regression manifest."""
    return _assess(service, pid, version, uid, select=True, images=images, persist=persist)


def _assess(service, pid, version, uid, *, candidate=None, select=False, images=None,
            persist=False, acceptance=None):
    report = {"status": "fail", "detail": "", "candidate": None, "baseline": None}
    try:
        entries = FeedbackStore(service.projects, service.runs).list_regression(pid, user_id=uid)
        if any(not isinstance(row.get("sample"), str) or not row["sample"].strip() for row in entries):
            raise ValueError("回归样本路径无效")
        if select:
            required = {sample_path(row["sample"]) for row in entries}
            candidate = verified_run(service.runs, service.registry, pid, version, uid,
                                     images=images, required_files=required)
        _compare(service, pid, version, candidate, uid, persist, acceptance, report, entries)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        report["detail"] = f"质量门禁未通过：{exc}"
    return candidate, report


def _compare(service, pid, version, candidate, uid, persist, acceptance, report, entries):
    spec = version.spec
    if not entries:
        if "quality_gate" in spec:
            raise ValueError("方案已配置质量门禁，请先建立回归集")
        report.update(status="warn", detail="无回归集，未评估质量（兼容模式）")
        return
    policy = spec.get("quality_gate", {})
    if not isinstance(policy, dict) or set(policy) - {"max_fp", "max_fn", "baseline_version"}:
        raise ValueError("quality_gate 仅支持 max_fp、max_fn 和 baseline_version")
    limits = {k: policy.get(k, 0) for k in ("max_fp", "max_fn")}
    if any(type(v) is not int or v < 0 for v in limits.values()):
        raise ValueError("误检和漏检上限必须是非负整数")
    base = policy.get("baseline_version", version.version - 1)
    if type(base) is not int or not (1 <= base < version.version or (version.version == 1 and base == 0)):
        raise ValueError("基线必须是当前方案更早的版本")
    report["limits"] = limits
    labels, bindings, unique = {}, {}, {}
    for row in entries:
        key = sample_path(row["sample"])
        if key in labels or not row.get("sha256"):
            raise ValueError(f"回归样本重复或缺少哈希，请核实后重新加入：{key}")
        labels[key] = norm_verdict(row["expected_verdict"])
        bindings[key] = row["sha256"]
        if unique.setdefault(bindings[key], labels[key]) != labels[key]:
            raise ValueError("相同图片存在冲突标注，请核实 OK 和 NG 标签")
    report["size"] = len(labels)
    snapshots = []

    def score(role, number, run):
        if run is None:
            raise ValueError(f"请用完整回归集试跑 v{number}，核对模型、参数与工作区原图")
        files = [item["file"] for item in run.input_manifest]
        if len(set(files)) != len(files) or not labels.keys() <= set(files):
            raise ValueError(f"v{number} 输入重复或未覆盖全部回归路径，请完整试跑")
        snapshot = build_snapshot(run, labels, "regression", bindings=bindings)
        metrics = snapshot["metrics"]
        if metrics["matched"] != len(labels):
            raise ValueError(f"v{number} 回归样本内容已变，请核实后重新标注并试跑")
        report[role] = {
            "version": number, "run_id": run.id, "evaluation_id": snapshot["id"],
            **{k: metrics[k] for k in ("accuracy", "precision", "recall", "fp", "fn", "tp", "tn")},
        }
        report["truth_hash"] = snapshot["truth_hash"]
        snapshots.append((run, snapshot))
        return {x["file"] for x in metrics["mismatches"]}

    errors = score("candidate", version.version, candidate)
    current = report["candidate"]
    reasons = []
    if len(set(unique.values())) < 2:
        reasons.append("回归证据不足，请同时提供内容不同的 OK 和 NG 样本")
    for key, name in (("fp", "误检"), ("fn", "漏检")):
        if current[key] > limits["max_" + key]:
            reasons.append(f"{name} {current[key]} 超过上限 {limits['max_' + key]}")
    if base:
        previous = service.solutions.get_version(version.solution_id, base, user_id=uid)
        pinned = ((acceptance or {}).get("baseline") or {}).get("run_id")
        baseline = verified_run(service.runs, service.registry, pid, previous, uid,
                                required_files=set(labels), run_id=pinned)
        old_errors = score("baseline", base, baseline)
        report["fixed"] = sorted(old_errors - errors)
        report["introduced"] = sorted(errors - old_errors)
        if any(current[k] > report["baseline"][k] for k in ("fp", "fn")):
            reasons.append(f"误检数或漏检数较 v{base} 增加")
    if reasons:
        raise ValueError("，".join(reasons))
    for run, snapshot in snapshots:
        if persist:
            save_snapshot(service.projects, run, uid, snapshot)
        elif acceptance is not None:
            verify_snapshot(service.projects, run, uid, snapshot)
    report.update(status="pass", detail=f"v{version.version} 覆盖全部 {len(labels)} 条回归样本，"
                  f"误检 {current['fp']}，漏检 {current['fn']}")
