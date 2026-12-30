"""Deterministic selection and read-only threshold simulations."""
from .evaluation import build_snapshot
from .runs import inspection_scope
from .vision.runner import normalize_params

PATIENCE = 3
BUDGET = 8


def best_trial(rows, *, adaptive=False):
    eligible = [r for r in rows if r["index"] and r["fixed"] and not r["introduced"]]
    if adaptive:
        # Reconstruct the incumbent in execution order, not the table's ranking order.
        best, fixed = None, set()
        for row in sorted(eligible, key=lambda r: r["index"]):
            if set(row["fixed"]) > fixed:
                best, fixed = row, set(row["fixed"])
        return best
    return min(eligible, key=lambda r: (r["fn"], r["fp"], len(r["changes"]), r["index"]), default=None)


class ThresholdSearch:
    """Retain the incumbent on ties and reject newly misclassified samples."""

    def __init__(self, scores, threshold, risks=()):
        if not scores or any(type(s) not in (float, int) or not 0 <= s <= 1 for s, _ in scores):
            raise ValueError("缺少有效二分类得分")
        if {label for _, label in scores} != {"OK", "NG"}:
            raise ValueError("阈值试算需要同时覆盖 OK 和 NG")
        self.scores = scores
        self.risks = risks
        self.seen = {threshold}
        self.best, self.errors = self._score(threshold)
        self.baseline = self.best
        self.stale = 0
        self.stop = "" if self.errors else "基线已无误判"

    def _score(self, threshold):
        errors = {i for i, (score, label) in enumerate(self.scores)
                  if (score >= threshold) != (label == "NG")}
        fn = sum(self.scores[i][1] == "NG" for i in errors)
        return dict(threshold=threshold, fn=fn, fp=len(errors) - fn), errors

    def offer(self, threshold):
        normalize_params({"threshold": threshold}, "mobile_binary")
        row = None
        if self.stop:
            status = "stopped"
        elif threshold in self.seen:
            status = "duplicate"
        elif {"threshold": threshold} in self.risks:
            status = "risk"
        else:
            self.seen.add(threshold)
            row, errors = self._score(threshold)
            if errors < self.errors:
                self.best, self.errors = row, errors
                self.stale = 0
                status = "improved"
            else:
                self.stale += 1
                status = "regressed" if errors - self.errors else "unchanged"
            if not self.errors:
                self.stop = "误判已清零"
            elif self.stale >= PATIENCE:
                self.stop = f"连续 {PATIENCE} 组未改善"
            elif len(self.seen) - 1 >= BUDGET:
                self.stop = "试算预算已用完"
        return dict(status=status, candidate=row, baseline=self.baseline, best=self.best,
                    used=len(self.seen) - 1, budget=BUDGET, stop=self.stop, simulation_only=True)


def verified_search(service, sid, evidence_id):
    review = service.review(sid)
    if not evidence_id or review.get("evidence_id") != evidence_id:
        raise ValueError("复测证据已变化，请重新预检")
    context, labels, bindings, base, framework = service._inputs(sid)
    if framework != "mobile_binary" or len(set(bindings.values())) != len(labels):
        raise ValueError("仅支持已去重的二分类回归集")
    run = service.vision.get_run(review["run_id"], user_id=service.uid)
    scope = inspection_scope(service.projects.get(context["project_id"], owner=service.uid).spec)
    snapshot = build_snapshot(run, labels, "regression", bindings=bindings)
    candidate = review["gate"].get("candidate") or {}
    if (run.scope_hash != scope or run.params != base or run.solution_version != context["version"]
            or run.spec_hash != context["spec_hash"] or run.model_hash != context["model_hash"]
            or snapshot["id"] != candidate.get("evaluation_id") or snapshot["metrics"]["matched"] != len(labels)):
        raise ValueError("工况或运行记录已变化，请重新复测")
    items = [r for r in run.results if r["file"] in labels]
    scores = [(r.get("score"), labels[r["file"]]) for r in items]
    threshold = base["threshold"]
    search = ThresholdSearch(scores, threshold, [e["changes"] for e in review["experiences"] if e["caution"]])
    if len(items) != len(labels) or any((r["score"] >= threshold) != (r["verdict"] == "NG") for r in items):
        raise ValueError("原始得分与判定不一致，请重新复测")
    return search, run.id


class ThresholdSession:
    """One bounded search per solution during the current user turn."""

    def __init__(self):
        self.entries = {}

    def probe(self, service, pid, sid, evidence_id, threshold):
        if not pid or service.solutions.get(sid, user_id=service.uid).project_id != pid:
            raise ValueError("请先打开该方案所属项目")
        normalize_params({"threshold": threshold}, "mobile_binary")
        entry = self.entries.get(sid)
        if entry and entry[0] != evidence_id:
            raise ValueError("本轮复测证据已变化，请开启新一轮试算")
        if not entry:
            search, run_id = verified_search(service, sid, evidence_id)
            self.entries[sid] = evidence_id, search, run_id, service
        else:
            _, search, run_id, _ = entry
            if service.review(sid).get("evidence_id") != evidence_id:
                raise ValueError("复测证据已变化，停止试算")
        return dict(search.offer(threshold), run_id=run_id, evidence_id=evidence_id)

    def verdict(self, pid):
        lines = []
        for sid, (eid, search, run_id, service) in self.entries.items():
            try:
                if (service.solutions.get(sid, user_id=service.uid).project_id != pid
                        or service.review(sid).get("evidence_id") != eid):
                    raise ValueError()
            except (ValueError, KeyError, TypeError, OSError):
                lines.append("阈值试算证据已失效，请重新预检。")
                continue
            best = search.best
            action = "保留基线" if best == search.baseline else "建议复测候选"
            stop = f"（{search.stop}）" if search.stop else ""
            lines.append(f"系统核验 · {sid} · {run_id}：{action} {best['threshold']}，"
                         f"误检 {best['fp']} 张，漏检 {best['fn']} 张{stop}。仅为试算，未写入方案。")
        return "\n".join(lines)
