"""Parallel read-only reviews of a single verified regression record."""

from concurrent.futures import ThreadPoolExecutor
from time import time_ns

from .util import canonical_json


def _data(review):
    repeats = review["ok"] + review["ng"] - review["unique_images"]
    facts = [f"OK {review['ok']} 张，NG {review['ng']} 张，重复路径样本 {repeats} 张"]
    if review["missing"]:
        facts.append(f"还有 {len(review['missing'])} 项关键需求待确认")
    if not review["ok"] or not review["ng"]:
        facts.append("缺少一类标注，不能同时评估误检率和漏检率")
    return facts


def _vision(review):
    if not review["errors"]:
        return ["当前回归集未发现误判，尚不能判断其他工况的表现"]
    diagnosis = review["diagnosis"]
    facts = []
    for group in diagnosis["groups"]:
        if not group["count"]:
            continue
        facts.append(f"去重后{group['kind']} {group['count']}/{group['total']} 张，"
                     f"其中 {group['no_box']} 张没有预测框")
        control = group["control"]
        values = [x["gray_mean"] for x in group["examples"] if "gray_mean" in x]
        if control and "gray_mean" in control and values:
            differences = [round(x - control["gray_mean"], 1) for x in values]
            facts.append(f"{group['kind']}代表图与同类判对图的平均灰度差为 {differences}，"
                         "请核对曝光和纹理，不能据此认定根因")
        else:
            facts.append(f"{group['kind']}缺少可用灰度对照，先复核原图与标注")
    return facts or ["相同图片判定不一致，请先验证推理稳定性"]


def _plan(review):
    patches = review.get("diagnosis", {}).get("patches", [])
    usable = sum(not row["reason"] for row in review["experiences"])
    facts = [f"可复验的历史经验 {usable} 条，单参数候选 {len(patches)} 组"]
    if patches:
        facts.append("逐组对照，不合并调整。候选 " + canonical_json(patches))
    if usable:
        facts.append("历史参数须在当前回归集重新试跑，不能直接采用")
    if not patches and not usable:
        facts.append("暂不建议扩大参数搜索范围")
    return facts


def _quality(review):
    gate = review["gate"]
    candidate = gate.get("candidate")
    if not candidate:
        return ["质量门禁证据不足，请重新检查回归集与版本"]
    facts = ["回归门禁通过" if gate["status"] == "pass" else "回归门禁未通过"]
    for key, label in (("fn", "漏检"), ("fp", "误检")):
        count, limit = candidate[key], gate["limits"]["max_" + key]
        facts.append(f"{label} {count} 张，上限 {limit} 张，至少还需减少 {max(0, count - limit)} 张")
    if gate.get("baseline"):
        facts.append(f"较基线修复 {len(gate.get('fixed', []))} 张，新增误判 {len(gate.get('introduced', []))} 张")
    return facts


_ROLES = (("数据分析", _data), ("视觉诊断", _vision), ("实验规划", _plan), ("质量审查", _quality))


def _decision(review):
    if review["errors"] and not review["diagnosis"]["groups"]:
        return "先验证同一图片的推理一致性"
    if not review["ok"] or not review["ng"]:
        return "先补齐 OK 和 NG 两类标注，再复测当前版本"
    if review["unique_images"] < review["ok"] + review["ng"]:
        return "先清理重复图片，再复测当前版本"
    if review["gate"].get("introduced"):
        return "优先复核本版本新增的误判，再决定是否继续调参"
    if review["errors"]:
        return "先看图核对误判和对照样本，再确认对照实验"
    if review["gate"]["status"] != "pass":
        return "先补齐质量门禁所需的可比证据"
    if review["missing"]:
        return "先确认缺失的关键需求，再进行独立验证"
    return "保留当前参数，用未参与调参的独立样本复核"


def _analyze(review, delegate, job):
    job.update(.1, "并行核对数据、视觉、实验与质量证据")
    with ThreadPoolExecutor(max_workers=len(_ROLES), thread_name_prefix="iva-review") as pool:
        futures = [(name, pool.submit(fn, review)) for name, fn in _ROLES]
        roles = [dict(name=name, facts=future.result()) for name, future in futures]
    if delegate and not job.cancel_event.is_set():
        job.update(.45, "本地模型正在分角色复核统计摘要")
        tasks = [
            f"你负责工业检测的{r['name']}。只根据下列统计给出一项风险和一项验证建议，"
            "不假设见过原图，不执行操作，不作验收结论。中文回答，不超过120字。\n" + "\n".join(r["facts"])
            for r in roles
        ]
        try:
            responses = delegate(tasks, cancelled=job.cancel_event.is_set)
        except Exception:
            responses = []
        for index, role in enumerate(roles):
            answer = responses[index] if isinstance(responses, list) and index < len(responses) else None
            if not isinstance(answer, dict):
                role["status"] = "error"
                continue
            status, text = answer.get("status"), answer.get("text")
            if status == "ok" and isinstance(text, str) and text.strip():
                role.update(status="ok", suggestion=text.strip()[:600])
            else:
                role["status"] = status if status in ("timeout", "cancelled", "empty") else "error"
    return dict(roles=roles, decision=_decision(review), run_id=review["run_id"],
                version=review["version"], evidence_id=review["evidence_id"])


def submit(service, jobs, sid, evidence_id, use_model=False, delegate=None):
    if type(use_model) is not bool or (use_model and not callable(delegate)):
        raise ValueError("本地模型未配置或评审模式无效")
    review = service.review(sid)
    if not evidence_id or review.get("evidence_id") != evidence_id:
        raise ValueError("缺少完整复测证据或依据已变更，请刷新检查")

    def execute(job):
        result = _analyze(review, delegate if use_model else None, job)
        if job.cancel_event.is_set():
            return None
        job.update(.9, "复核版本及证据是否发生变化")
        if service.review(sid).get("evidence_id") != evidence_id:
            raise ValueError("评审期间证据发生变化，请重新检查")
        result["finished_ns"] = str(time_ns())
        return result

    return jobs.submit(execute, owner=service.uid, kind="joint_review", reuse_active=True,
                       metadata=dict(solution_id=sid, evidence_id=evidence_id, use_model=use_model))


def latest(jobs, uid, sid, review):
    if not review.get("evidence_id"):
        return None
    rows = jobs.list(owner=uid, kind="joint_review",
                     metadata=dict(solution_id=sid, evidence_id=review["evidence_id"]))
    active = next((row for row in rows if row.status in ("queued", "running")), None)
    selected = active or max((row for row in rows if row.status == "succeeded"),
                             key=lambda row: row.result["finished_ns"], default=None)
    return selected.to_dict() if selected else None
