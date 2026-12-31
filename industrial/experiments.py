"""Bounded parameter trials with frozen labels and explicit promotion."""

from datetime import datetime

from . import experience
from .adaptive import AdaptiveSearch
from .decision import best_trial
from .diagnosis import diagnose
from .evaluation import build_snapshot, norm_verdict, save_snapshot, verify_snapshot
from .feedback import FeedbackStore
from .goals import RegressionGoal
from .quality import quality_gate
from .requirements import assess_requirements
from .strategy import review_steps
from .runs import inspection_scope
from .samples import SampleStore, publish_once
from .util import canonical_json, file_sha256, read_json, safe_segment, stable_hash
from .vision.runner import (MAX_IMAGES_PER_RUN, ULTRALYTICS_FRAMEWORKS, normalize_params,
                            project_model, valid_run_inputs, verified_run)


def candidates(base, framework, patches=None):
    if patches is None:
        if framework == "mobile_binary":
            patches = [{"threshold": round(min(1, max(.01, base["threshold"] + delta)), 6)}
                       for delta in (-.1, .1)]
        elif framework in ULTRALYTICS_FRAMEWORKS:
            patches = [{k: round(min(1, max(0.01, base[k] + delta)), 6)}
                       for k in ("conf", "iou") for delta in (-0.1, 0.1)]
        else:
            patches = [{"min_area": max(1, base["min_area"] // 2)}, {"min_area": base["min_area"] * 2}]
            for key in ("dark_threshold", "bright_threshold"):
                for delta in (-15, 15):
                    value = {key: min(255, max(0, base[key] + delta))}
                    merged = {**base, **value}
                    if merged["dark_threshold"] < merged["bright_threshold"]:
                        patches.append(value)
    if not isinstance(patches, list) or not 1 <= len(patches) <= 8:
        raise ValueError("请提供 1 至 8 组候选参数")
    result = [base]
    for patch in patches:
        if not isinstance(patch, dict):
            raise ValueError("候选参数必须为对象")
        params = normalize_params({**base, **patch}, framework)
        if params not in result:
            result.append(params)
    if len(result) == 1:
        raise ValueError("候选参数与基线完全相同")
    return result


class Experiments:
    def __init__(self, solutions, vision, user_id):
        self.solutions, self.vision, self.uid = solutions, vision, user_id
        self.projects, self.runs, self.registry = vision.projects, vision.runs, vision.registry
        self.feedback = FeedbackStore(vision.projects, vision.runs)

    def _root(self, sid):
        return self.solutions.solution_dir(sid, user_id=self.uid) / "experiments"

    def _inputs(self, sid):
        sol = self.solutions.get(sid, user_id=self.uid)
        ver = self.solutions.get_version(sid, sol.version, user_id=self.uid)
        if stable_hash(ver.spec) != ver.spec_hash:
            raise ValueError("方案版本校验失败")
        config = ver.spec.get("model")
        model_id = config.get("id") if isinstance(config, dict) else None
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("请先配置方案模型")
        model = project_model(self.registry, self.projects, sol.project_id, self.uid, model_id)
        if not model.available() or model.framework not in ULTRALYTICS_FRAMEWORKS | {"builtin", "mobile_binary"}:
            raise ValueError("实验需要可用的内置、二分类或 YOLO 模型")
        entries = self.feedback.list_regression(sol.project_id, user_id=self.uid)
        if not 1 <= len(entries) <= MAX_IMAGES_PER_RUN:
            raise ValueError(f"回归集需要 1 至 {MAX_IMAGES_PER_RUN} 个样本")
        labels, bindings, verdicts = {}, {}, {}
        for entry in entries:
            name = entry.get("sample")
            if not isinstance(name, str) or not name or name in labels or not entry.get("sha256"):
                raise ValueError("回归路径无效、重复或未绑定哈希，请重新标注")
            path = self.vision.projects.workspace_file(sol.project_id, name, owner=self.uid)
            if not path.is_file() or file_sha256(path) != entry["sha256"]:
                raise ValueError(f"回归样本已变化或缺失：{name}")
            labels[name] = norm_verdict(entry.get("expected_verdict"))
            digest = bindings[name] = entry["sha256"]
            if verdicts.setdefault(digest, labels[name]) != labels[name]:
                raise ValueError(f"同一图片存在冲突标注，请核实：{name}")
        context = dict(solution_id=sid, project_id=sol.project_id, version=sol.version,
                       spec_hash=ver.spec_hash, model_id=model_id, model_hash=model.model_hash(),
                       truth_hash=stable_hash([labels, bindings]), size=len(labels))
        base = normalize_params(ver.spec.get("params"), model.framework)
        if model.framework == "mobile_binary" and "threshold" not in base:
            raise ValueError("分类参数实验需要在方案中明确 threshold，不能假设权重内置阈值")
        return context, labels, bindings, base, model.framework

    def review(self, sid, jobs=None):
        """Read-only experiment readiness and evidence for the current version."""
        return self._review(sid, jobs, self.vision.strategies.snapshot())

    def _review(self, sid, jobs, strategy):
        sol = self.solutions.get(sid, user_id=self.uid)
        project = self.projects.get(sol.project_id, owner=self.uid)
        missing = assess_requirements(project.spec)["missing_required"]
        steps, warnings = [], []
        report = dict(plugins=strategy.identity, version=sol.version, ready=False, missing=missing, warnings=warnings,
                      experience_policy=experience.policy(project.spec),
                      steps=steps, errors=[], gate=None, context_id=None)
        if missing:
            warnings.append("需求尚未补齐，实验结果不能作为验收结论")
        try:
            context, labels, bindings, base, framework = self._inputs(sid)
        except KeyError:
            steps.append("核对方案绑定的模型是否已注册、回归样本是否仍存在")
            return report
        except (ValueError, TypeError, OSError) as exc:
            steps.append(str(exc) if isinstance(exc, ValueError) else "无法读取实验输入，请检查方案和样本文件")
            return report
        if context["version"] != sol.version:
            steps.append("方案版本已变化，请刷新")
            return report
        report.update(ready=True, context_id=stable_hash(context), model=context["model_id"],
                      ok=sum(v == "OK" for v in labels.values()), ng=sum(v == "NG" for v in labels.values()),
                      unique_images=len(set(bindings.values())))
        if len(set(labels.values())) < 2:
            warnings.append("缺少 OK 或 NG 样本，仅可试跑，请补齐后再选择参数")
        if report["unique_images"] < len(labels):
            warnings.append("不同路径含有相同图片，重复计数可能影响指标")

        def recall(current=None):
            report["experiences"], skipped = experience.recall(self, context, project.spec, base, current=current)
            if not report["ok"] or not report["ng"] or report["unique_images"] != len(labels):
                for item in report["experiences"]:
                    if not item["reason"]:
                        item["reason"] = "经验复验需要去重且同时包含 OK 和 NG 的回归集"
            if skipped:
                warnings.append(f"已跳过 {skipped} 条缺少证据或校验失败的经验或实验记录")

        active = self.active_job(jobs, sid)
        if active:
            steps.append(f"先跟踪任务 {active['id']}，结束后重新核对输入和结果")
        version = self.solutions.get_version(sid, sol.version, user_id=self.uid)
        try:
            run = verified_run(self.runs, self.registry, sol.project_id, version, self.uid,
                               required_files=set(labels))
            if run is None:
                recall()
                steps.append("仅复测当前版本以建立基线，也可确认后启动包含基线的参数实验")
                return report
            snapshot = build_snapshot(run, labels, "regression", bindings=bindings)
        except (ValueError, KeyError, TypeError, OSError):
            steps.append("历史运行记录无法核验，请重新试跑完整回归集建立基线")
            return report
        if snapshot["metrics"]["matched"] != len(labels):
            report.update(ready=False, context_id=None)
            steps.append("运行记录与当前回归样本不一致，请重新核对图片和标注")
            return report
        gate = quality_gate(self, sol.project_id, version, run, self.uid)
        if gate.get("candidate") and gate["truth_hash"] != context["truth_hash"]:
            report.update(ready=False, context_id=None)
            steps.append("回归标注在检查期间发生变化，请刷新")
            return report
        report.update(gate=gate, errors=snapshot["metrics"]["mismatches"], run_id=run.id)
        recall(snapshot["metrics"])
        try:
            report["experience_preview"] = experience.preview(self, context, project.spec, report)
        except (KeyError, ValueError, TypeError, OSError):
            report["experience_preview"] = None
            warnings.append("无法核验历史运行记录，已跳过经验预览。请检查记录后重试。")
        if report["errors"]:
            report["diagnosis"] = strategy.diagnose(
                diagnose,
                run, labels, framework, lambda index: self.vision.sample_bytes(run, index, self.uid)
            )
            # Do not independently suggest the same patch as a recalled failure.
            risks = [item["changes"] for item in report["experiences"] if item["caution"]]
            diagnosis = report["diagnosis"]
            kept = [patch for patch in diagnosis["patches"] if patch not in risks]
            if len(kept) != len(diagnosis["patches"]):
                diagnosis["patches"] = kept
                warnings.append("已从诊断建议中排除与历史风险记录相同的参数组合")
        report["strategy"] = review_steps(report)
        budget = project.spec.get("review_request_budget", 8)
        report["request_budget"] = budget if type(budget) is int and 0 <= budget <= 8 else 0
        report["allow_primary"] = project.spec.get("review_allow_primary") is True
        report["evidence_id"] = stable_hash([
            report["context_id"], project.spec, run.id, gate, snapshot["id"],
            report.get("diagnosis"), report["experiences"], report["strategy"], report["plugins"],
        ])
        if not report["errors"] and gate["status"] == "pass":
            steps.append("回归集未发现误判，保留当前参数并用独立样本复核")
        elif gate["status"] != "pass":
            steps.append(gate["detail"])
        return report

    def save_experience(self, sid, expected_id):
        return experience.save(self, sid, expected_id)

    def submit(self, jobs, sid, patches=None, *, expected_version=None, expected_context=None,
               baseline_only=False, experience_id=None, adaptive_budget=None, evidence_id=None, goal=None):
        context, labels, bindings, base, framework = self._inputs(sid)
        if expected_version is not None and expected_version != context["version"]:
            raise ValueError("方案版本已变化，请刷新后再开始实验")
        if expected_context is not None and expected_context != stable_hash(context):
            raise ValueError("预检后方案、模型或回归集已变化，请刷新预检后重新确认")
        if not isinstance(baseline_only, bool) or (baseline_only and patches is not None):
            raise ValueError("baseline_only 必须为布尔值，单独复测时不能指定候选")
        if adaptive_budget is not None or evidence_id is not None or goal is not None:
            if type(adaptive_budget) is not int or not 1 <= adaptive_budget <= 8:
                raise ValueError("多轮实验预算必须是 1 至 8 的整数")
            if patches is not None or baseline_only or experience_id is not None:
                raise ValueError("多轮实验不能同时指定候选、经验或单独复测")
            if not expected_context or not evidence_id:
                raise ValueError("多轮实验需要预检标识和复测证据")
            if len(set(labels.values())) < 2 or len(set(bindings.values())) != len(labels):
                raise ValueError("多轮实验需要去重且同时包含 OK 和 NG 的回归集")
            strategy = self.vision.strategies.snapshot()
            review = self._review(sid, None, strategy)
            if review.get("context_id") != expected_context or review.get("evidence_id") != evidence_id:
                raise ValueError("复测证据已变化，请刷新后重新确认")
            target = RegressionGoal.parse(goal, labels) if goal is not None else None
            met = target and target.evaluate(labels, {e["file"] for e in review["errors"]})["met"]
            if not met and not review.get("diagnosis", {}).get("patches"):
                raise ValueError("没有可试跑的诊断候选，请先核查样本")
            scope = inspection_scope(self.projects.get(context["project_id"], owner=self.uid).spec)
            if self.vision.get_run(review["run_id"], user_id=self.uid).scope_hash != scope:
                raise ValueError("工况已变化，请重新复测当前版本")
            search = AdaptiveSearch(adaptive_budget, review, base, framework, scope, strategy=strategy, goal=target)
            return jobs.submit(lambda job: self._execute(job, context, labels, bindings, [base], search=search),
                               owner=self.uid, kind="experiment", reuse_active=True,
                               metadata={**context, **({"goal": dict(goal)} if target else {}),
                                         "adaptive_budget": adaptive_budget,
                                         "evidence_id": evidence_id, "trials": adaptive_budget + 1})
        if experience_id is not None:
            if not expected_context or patches is not None or baseline_only:
                raise ValueError("复用经验需要预检标识，不能同时指定其他候选或单独复测")
            match = experience.require_source(self, context, base, experience_id)
            if len(set(labels.values())) < 2 or len(set(bindings.values())) != len(labels):
                raise ValueError("经验复验需要去重且同时包含 OK 和 NG 的回归集")
            patches = [match["changes"]]
        params = [base] if baseline_only else candidates(base, framework, patches)
        return jobs.submit(lambda job: self._execute(job, context, labels, bindings, params, experience_id),
                           owner=self.uid, kind="experiment", reuse_active=True,
                           metadata={**context, **({"experience_id": experience_id} if experience_id else {}), "trials": len(params), "params_hash": stable_hash(params)})

    def _score(self, context, rid, labels, bindings, params):
        run = self.vision.get_run(rid, user_id=self.uid)
        if (not valid_run_inputs(run) or run.owner != self.uid or run.id != rid
                or run.project_id != context["project_id"] or run.model_id != context["model_id"]
                or run.model_hash != context["model_hash"] or run.params != params
                or sorted(labels) != [item["file"] for item in run.input_manifest]):
            raise ValueError("实验模型、参数或输入已变化")
        snapshot = build_snapshot(run, labels, "regression", bindings=bindings)
        if snapshot["metrics"]["matched"] != len(labels):
            raise ValueError("回归样本未完全匹配，实验无效")
        return run, snapshot

    def verify_trial(self, context, row, labels, bindings, checked_inputs):
        """Recompute a stored trial for both job recovery and candidate adoption."""
        run, snapshot = self._score(context, row["run_id"], labels, bindings, row["params"])
        if row["index"] == 0 and (run.solution_id != context["solution_id"]
                                  or run.solution_version != context["version"]
                                  or run.spec_hash != context["spec_hash"]):
            raise ValueError("实验基线与方案版本不一致")
        if snapshot["id"] != row["evaluation_id"]:
            raise ValueError("实验运行结果已变化")
        verify_snapshot(self.projects, run, self.uid, snapshot)
        # _inputs has checked the working copies. Hash identical archives once per verification.
        if run.input_hash not in checked_inputs:
            SampleStore(self.projects, run.project_id, self.uid).verify_sources(run.input_manifest)
            checked_inputs.add(run.input_hash)
        return snapshot

    def _execute(self, job, context, labels, bindings, params, experience_id=None, *, search=None):
        sid = context["solution_id"]
        if search and search.goal:
            current = self._review(sid, None, search.strategy)
            if current.get("evidence_id") != search.evidence_id:
                raise ValueError("排队期间目标实验依据发生变化，请重新确认")
        rows = []
        baseline_errors = set()
        maximum = search.budget + 1 if search else len(params)
        for index in range(maximum):
            if job.cancel_event.is_set():
                raise ValueError("实验已取消")
            if search:
                if self._inputs(sid)[0] != context or inspection_scope(
                        self.projects.get(context["project_id"], owner=self.uid).spec) != search.scope:
                    raise ValueError("多轮实验输入已变化，请刷新后重新确认")
            if experience_id:
                if self._inputs(sid)[0] != context:
                    raise ValueError("复验输入已变化，请刷新预检")
                experience.require_source(self, context, params[0], experience_id)
            trial = params[index]
            message = f"参数试跑 {index + 1}/{maximum}"
            if search and search.progress:
                message += f" · 当前保留结果漏检 {search.progress['fn']}，误检 {search.progress['fp']}"
            job.update(index / maximum, message)
            rid = self.vision.run(project_id=context["project_id"], user_id=self.uid,
                                  model_id=context["model_id"], images=sorted(labels), params=trial,
                                  solution_id=sid if index == 0 else None, device="auto",
                                  solution_version=context["version"] if index == 0 else None,
                                  cancel_event=job.cancel_event)
            run, snapshot = self._score(context, rid, labels, bindings, trial)
            save_snapshot(self.vision.projects, run, self.uid, snapshot)
            errors = {item["file"] for item in snapshot["metrics"]["mismatches"]}
            if index == 0:
                baseline_errors = errors
            rows.append(dict(index=index, params=trial, run_id=rid, evaluation_id=snapshot["id"],
                             fixed=sorted(baseline_errors - errors), introduced=sorted(errors - baseline_errors),
                             changes={k: v for k, v in trial.items() if params[0][k] != v},
                             **{k: snapshot["metrics"][k] for k in ("fn", "fp", "accuracy", "recall", "precision")}))
            if search:
                if job.cancel_event.is_set():
                    raise ValueError("实验已取消")
                if run.scope_hash != search.scope:
                    raise ValueError("工况已变化，请重新实验")
                following = search.advance(run, labels, lambda i: self.vision.sample_bytes(run, i, self.uid), errors)
                if following is None:
                    break
                params.append(following)
        if self._inputs(sid)[0] != context or job.cancel_event.is_set():
            raise ValueError("实验已取消或输入已变化，请重新实验")
        rows.sort(key=lambda r: (r["fn"], r["fp"], len(r["changes"]), r["index"]))
        best = best_trial(rows, adaptive=search is not None)
        if search:
            if (best["index"] if best else 0) != search.best:
                raise ValueError("调参轨迹与最优候选不一致，请重新实验")
            note = ("推荐候选未引入新误判。" if best else "无安全改善，保留原方案。") + search.stop
            if search.goal:
                if not search.progress["met"]:
                    best = None
                    note = "目标未达成，不推荐采用。" + search.stop
                elif not best:
                    note = "基线已达标，保留原方案。" + search.stop
        elif len(rows) == 1:
            note = "仅复测当前版本，请查看回归检查与误判分布"
        elif len(set(labels.values())) < 2:
            best = None
            note = "缺少 OK 或 NG 样本，仅展示结果，不推荐采用"
        else:
            note = "修复已有误判且无新增误判" if best else "没有符合条件的改善，保留原方案"
        body = dict(context=context, rows=rows, recommended=best["index"] if best else None,
                    note=note, job_id=job.job_id, created_at=datetime.now().astimezone().isoformat())
        if search:
            if inspection_scope(self.projects.get(context["project_id"], owner=self.uid).spec) != search.scope:
                raise ValueError("工况已变化，请重新实验")
            body["adaptive"] = search.summary()
        if experience_id:
            source = experience.require_source(self, context, params[0], experience_id)
            body.update(experience_id=experience_id, experience_policy=experience.POLICY)
            outcome = experience.replay_result(self, body, source)
            if outcome != "improved":
                body.update(recommended=None, note="复验未改善或新增误判，保留当前版本")
        selected = next(r for r in rows if r["index"] == (body["recommended"] or 0))
        body["decision"] = {k: selected[k] for k in ("index", "params", "fp", "fn", "run_id", "evaluation_id")}
        eid = "exp_" + stable_hash(body)
        job.begin_commit("正在保存实验结果")
        publish_once(self._root(sid) / (eid + ".json"), canonical_json(body).encode())
        return {"experiment_id": eid, "recommended": body["recommended"], "note": body["note"],
                "decision": body["decision"],
                **({"goal": search.progress} if search and search.goal else {})}

    def get(self, sid, eid):
        path = self._root(sid) / (safe_segment(eid, "experiment_id") + ".json")
        data = read_json(path)
        if not data or "exp_" + stable_hash(data) != eid or data["context"]["solution_id"] != sid:
            raise ValueError("实验不存在或校验失败")
        return {"id": eid, **data, "context_id": stable_hash(data["context"])}

    def active_job(self, jobs, sid):
        if jobs is None:
            return None
        current = jobs.list(owner=self.uid, kind="experiment", metadata={"solution_id": sid},
                            active_only=True, limit=1)
        return current[0].to_dict() if current else None

    def history(self, sid):
        paths = sorted(self._root(sid).glob("exp_*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        return [self.get(sid, p.stem) for p in paths[:20]]

    def adopt(self, sid, eid):
        # Hold regression membership stable through the version-checked commit.
        # Lock order is regression then solution, never the reverse.
        project_id = self.solutions.get(sid, user_id=self.uid).project_id
        with self.feedback.regression_lock(project_id):
            return self._adopt_locked(sid, eid)

    def _adopt_locked(self, sid, eid):
        data = self.get(sid, eid)
        if data["recommended"] is None:
            raise ValueError("本次实验没有推荐候选")
        context, labels, bindings, base, framework = self._inputs(sid)
        if data["context"] != context:
            raise ValueError("方案、模型或回归集已变化，请重新实验")
        if data.get("adaptive") and data["adaptive"]["scope"] != inspection_scope(
                self.projects.get(context["project_id"], owner=self.uid).spec):
            raise ValueError("工况已变化，请重新实验")
        trials = {r["index"]: r for r in data["rows"]}
        best = best_trial(data["rows"], adaptive=bool(data.get("adaptive")))
        if (not best or best["index"] != data["recommended"] or trials[0]["params"] != base
                or normalize_params({**base, **best["changes"]}, framework) != best["params"]
                or len(set(labels.values())) < 2):
            raise ValueError("推荐候选与实验依据不一致，请重新实验")
        errors = []
        checked_inputs = set()
        for row in (trials[0], best):
            snapshot = self.verify_trial(context, row, labels, bindings, checked_inputs)
            errors.append({m["file"] for m in snapshot["metrics"]["mismatches"]})
        if not errors[1] < errors[0]:
            raise ValueError("候选未减少误判或引入新误判，拒绝采用")
        goal = data.get("adaptive", {}).get("goal")
        if goal is not None:
            target = RegressionGoal.parse({k: goal.get(k) for k in ("max_fn", "max_fp")}, labels)
            verified = target.evaluate(labels, errors[1])
            if not verified["met"] or verified != goal:
                raise ValueError("复核结果与回归目标不一致，拒绝采用")
        if data.get("experience_id"):
            if data.get("experience_policy", experience.POLICY) != experience.POLICY:
                raise ValueError("复验策略版本已变化，请重新实验")
            source = experience.require_source(self, context, trials[0]["params"], data["experience_id"])
            if data["recommended"] != 1 or experience.replay_result(self, data, source) != "improved":
                raise ValueError("经验复验未改善或引入新误判，请重新实验")
        patch = trials[data["recommended"]]["changes"]
        return self.solutions.apply(sid, {"params": patch}, expected_version=context["version"],
                                    user_id=self.uid, reason=f"采用实验 {eid} 候选 {data['recommended']}")
