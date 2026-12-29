"""Ordered, read-only troubleshooting steps from labelled evidence."""

from collections import Counter


CHECKS = {
    "highlight": ("局部高亮", "固定工件和曝光，只改变光源角度。对照亮斑位置和判定，复核真实亮缺陷。"),
    "bright": ("整体偏亮", "保持光源与工件不变，降低曝光复拍。检查亮区细节和新增漏检。"),
    "dark": ("整体偏暗", "保持工件不变，单独增加补光复拍。对比暗部纹理和误检数。"),
    "soft": ("边缘平缓", "用同倍率清晰参考图对照，先固定工件复拍，再分别检查焦距和运动速度。"),
}


def step(code, title, evidence, verify):
    return dict(code=code, title=title, evidence=evidence, verify=verify)


def imaging_steps(groups):
    """Compare errors to correct controls of the same true class. Unknown focus is not sharp."""
    steps = []
    for group in groups:
        examples = group["examples"]
        controls = group["controls"]
        for key, (label, action) in CHECKS.items():
            def tally(samples):
                eligible = [q for q in samples if key != "soft" or q["focus"] is not None]
                return sum(key in q["signals"] for q in eligible), len(eligible)

            hits, total = tally(examples)
            if not hits:
                continue
            matched, n = tally(controls)
            if n and hits * n <= matched * total:
                continue
            ref = f"同类判对图 {matched}/{n} 张" if n else "缺少可用的同类判对图"
            steps.append(step(key, "排查" + label, f"{group['kind']}抽查图中 {hits}/{total} 张{label}，{ref}。", action))
    return steps


def batch_steps(report, groups):
    current, comparison = report["current"], report["comparison"]
    profiles = [current] + ([report["baseline"]] if comparison else [])
    steps = []
    if comparison and not comparison["same_model_and_params"]:
        steps.append(step("align", "固定模型和参数", "两次运行的模型、权重或参数不同。",
                          "先用同一模型和参数重跑两批，再比较误检率、漏检率和成像分布。"))
    if any(p["coverage"] < 1 or not p["labeled_ok"] or not p["labeled_ng"] for p in profiles):
        steps.append(step("labels", "补齐回归标注", "至少一批标注不完整或缺少一个类别。",
                          "按批次抽取正常件和缺陷件，人工确认后加入回归集。不要用预测 NG 占比估算误检率。"))
    if comparison and comparison["shared"]:
        steps.append(step("overlap", "区分复测与独立验证", f"两批共享 {comparison['shared']} 张图。",
                          "同图用于对照参数；判断跨批次表现时另选未参与调参的工件。"))
    if current["fn"]:
        steps.append(step("miss", "复核漏检", f"已标注的 {current['labeled_ng']} 张缺陷图中漏检 {current['fn']} 张。",
                          "逐张复核缺陷位置和严重度，保留漏检样本作为后续回归用例。"))
    steps.extend(imaging_steps(groups))
    if comparison:
        delta = comparison["delta"]
        if abs(delta["median_gray"]) >= 15 or abs(delta["highlight_rate"]) >= .2:
            steps.append(step("drift", "复查采集条件",
                              f"灰度中位数变化 {delta['median_gray']:+.2f}，高亮图占比变化 {delta['highlight_rate']*100:+.1f} 个百分点。",
                              "固定工件与模型，按原采集参数复拍。核对光源角度、曝光记录和工件材质。"))
    if current["fp"] or current["fn"]:
        steps.append(step("review", "对照误判与判对样本",
                          f"当前去重后已标注子集有 {(current['fp'] or 0) + (current['fn'] or 0)} 张误判。",
                          "核对标注与原图。排除采集差异后，在方案参数实验中复测完整回归集。"))
    if not steps:
        steps.append(step("validate", "补充独立验证", "当前标注未发现误判。",
                          "保持方案不变，按工件批次抽取独立样本，分别检查误检与漏检。"))
    return steps


def review_steps(review):
    gate = review["gate"]
    if not review["ok"] or not review["ng"] or review["unique_images"] < review["ok"] + review["ng"]:
        return [step("labels", "补齐独立样本", "回归集缺少一类标注或包含重复图片。",
                     "按图片内容去重，补齐 OK 和 NG，再建立可比较的基线。")]
    if not gate.get("candidate") or (review["version"] > 1 and not gate.get("baseline")):
        return [step("baseline", "补齐可比运行", gate["detail"], "核对模型、图片和版本，在完整回归集复测两版。")]
    if gate["status"] != "pass" and not review["errors"]:
        return [step("baseline", "核对质量门禁", gate["detail"], "修复门禁阻断项后重新复测。")]
    if not review["errors"]:
        return [step("validate", "保留当前参数", "当前回归集未发现误判。",
                     "另选未参与调参的工件验证，确认关键缺陷没有漏检。")]
    steps = []
    if gate.get("introduced"):
        steps.append(step("regression", "先核查新增误判",
                          f"相对基线新增 {len(gate['introduced'])} 张误判，修复 {len(gate['fixed'])} 张。",
                          "逐张对照新旧判定，优先复核新增漏检，不能只比较总错误数。"))
    diagnosis = review["diagnosis"]
    groups = []
    for group in diagnosis["groups"]:
        def quality(rows):
            return [r["image_quality"] for r in rows if r and r.get("image_quality")]
        groups.append(dict(kind=group["kind"], examples=quality(group["examples"]),
                           controls=quality([group["control"]])))
    steps.extend(imaging_steps(groups))
    risks = [r for r in review["experiences"] if r.get("caution") and r["error_match"] in ("exact", "partial")]
    if risks:
        risk = risks[0]
        steps.append(step("history_risk", "先复盘历史风险",
                          f"发现 {len(risks)} 条同类误判的风险记录，涉及参数 {', '.join(sorted(risk['changes']))}。",
                          "对照原始误检和漏检变化，核对新增误判。风险记录仅供复盘，不直接套用。"))
    usable = [r for r in review["experiences"] if not r["reason"]]
    if usable:
        steps.append(step("replay", "优先复验历史参数", f"当前工况有 {len(usable)} 条可复验经验。",
                          "核对历史参数差异，确认后逐条与当前基线对照，检查新增误判。"))
    if diagnosis["patches"]:
        steps.append(step("trial", "验证单参数候选", f"诊断生成 {len(diagnosis['patches'])} 组候选。",
                          "核实标注与成像条件后，经确认逐组试跑。检查误检和漏检变化，再用独立样本复验。"))
    baseline, candidate = gate.get("baseline"), gate["candidate"]
    if baseline and (any(candidate[k] > baseline[k] for k in ("fp", "fn")) or
                     all(candidate[k] == baseline[k] for k in ("fp", "fn"))):
        counts = f"基线到当前版本，误检 {baseline['fp']} → {candidate['fp']}，漏检 {baseline['fn']} → {candidate['fn']}。"
        steps.append(step("data", "补充困难样本并评估训练需求", counts,
                          "复核标签和采集条件，按缺陷类型补样。若多组参数仍无改善，再比较新模型与基线的独立验证结果。"))
    return steps or [step("inspect", "人工复核样本", "当前证据不足以提出参数候选。", "检查原图、标注和模型支持范围。")]
