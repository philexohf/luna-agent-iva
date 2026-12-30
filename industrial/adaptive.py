"""A bounded search over diagnostic patches. No changes to the live solution."""

from functools import partial

from .decision import PATIENCE
from .diagnosis import diagnose
from .strategy_plugins import DEFAULT
from .vision.runner import normalize_params


class AdaptiveSearch:
    def __init__(self, budget, review, base, framework, scope, *, strategy=DEFAULT, goal=None):
        self.goal = goal
        self.progress = None
        self.strategy = strategy
        self.scope = scope
        self.budget = budget
        self.evidence_id = review["evidence_id"]
        self.initial_errors = {e["file"] for e in review["errors"]}
        self.risks = [e["changes"] for e in review["experiences"] if e["caution"]]
        self.base = base
        self.framework = framework
        self.best = 0
        self.errors = self.initial_errors
        self.queue = []
        self.seen = [base]
        self.trace = []
        self.stop = None
        self.stale = 0

    def _offer(self, parent, patch, reason, *, refined=False):
        candidate = normalize_params({**parent, **patch}, self.framework)
        changes = {key: val for key, val in candidate.items() if val != self.base[key]}
        if changes in self.risks or patch in self.risks or candidate in self.seen:
            return
        if not any(candidate == row[0] for row in self.queue):
            self.queue.append((candidate, reason, refined))

    def advance(self, run, labels, read, errors):
        index = len(self.trace)
        if index == 0:
            if errors != self.initial_errors:
                raise ValueError("基线误判样本与预检不同，请核对后重新确认")
            decision = "建立基线"
        elif errors < self.errors:
            decision = "修复误判且未新增，保留此候选"
        elif errors - self.errors:
            decision = "引入新误判，回退到上一个最佳结果"
        else:
            decision = "没有改善，保留上一个最佳结果"
        improved = index == 0 or errors < self.errors
        self.stale = 0 if improved else self.stale + 1
        self.trace.append(dict(index=index, parent=self.best, decision=decision,
                               best=index if improved else self.best, stale=self.stale,
                               reason="确认基线" if not index else self.reason,
                               fixed=len(self.errors - errors), introduced=len(errors - self.errors)))
        if improved:
            self.best, self.errors = index, errors
            self.queue.clear()
        if self.goal:
            self.progress = self.goal.evaluate(labels, self.errors)
            self.trace[-1]["retained"] = self.progress
        if self.progress and self.progress["met"]:
            self.stop = "当前回归集已达到目标，请用独立样本复核"
        elif not self.errors:
            self.stop = "当前回归集误判已清零，请用独立样本验证"
        elif self.stale >= PATIENCE:
            self.stop = f"连续 {PATIENCE} 组候选未改善，保留最佳结果，请复核困难样本"
        elif index >= self.budget:
            self.stop = "候选预算已用完，仍有误判，请复核困难样本"
        elif improved:
            diagnostic = diagnose
            if self.goal:
                focus = set()
                if self.progress["fn"] > self.goal.max_fn:
                    focus.add("NG")
                if self.progress["fp"] > self.goal.max_fp:
                    focus.add("OK")
                diagnostic = partial(diagnose, focus=focus)
            patches = self.strategy.diagnose(diagnostic, run, labels, self.framework, read)["patches"]
            for patch in patches:
                self._offer(run.params, patch, "根据剩余误判调整 " + next(iter(patch)))
        elif errors - self.errors:
            # A single midpoint check per direction, after the other diagnostic options.
            parent = self.seen[self.best]
            if not self.refined:
                for key, value in run.params.items():
                    if value != parent[key]:
                        mid = (value + parent[key]) / 2
                        mid = int(mid) if key == "min_area" else round(mid, 6)
                        if not min(value, parent[key]) < mid < max(value, parent[key]):
                            continue
                        self._offer(parent, {key: mid}, "缩小步长复查 " + key, refined=True)
        if self.stop:
            return None
        if not self.queue:
            self.stop = "没有未试过的可用候选，请核对标注、采集条件并补充困难样本"
            return None
        candidate, self.reason, self.refined = self.queue.pop(0)
        self.seen.append(candidate)
        return candidate

    def summary(self):
        return dict(**({"goal": self.progress} if self.goal else {}),
                    plugins=self.strategy.identity, budget=self.budget, used=len(self.trace) - 1, stop=self.stop,
                    evidence_id=self.evidence_id, scope=self.scope, rounds=self.trace)

