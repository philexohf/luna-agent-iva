"""Read-only image-level error analysis on a verified regression run."""

from collections import Counter
from io import BytesIO

from .vision.runner import ULTRALYTICS_FRAMEWORKS
from .vision.imaging import image_quality


def _example(row, read):
    index, item = row
    result = dict(file=item["file"], score=item.get("score"), boxes=len(item.get("defects") or []))
    try:
        from PIL import Image, ImageStat
    except ImportError:
        return {**result, "unavailable": True}
    try:
        with Image.open(BytesIO(read(index))) as image:
            gray = image.convert("RGB").convert("L")
            result.update(gray_mean=round(ImageStat.Stat(gray).mean[0], 1),
                          gray_range=list(gray.getextrema()), image_quality=image_quality(gray))
    except (OSError, ValueError, KeyError, SyntaxError, Image.DecompressionBombError):
        result["unavailable"] = True
    return result


def diagnose(run, labels, framework, read, *, focus=None):
    """Count each hash once. Decode only score extremes and one same-label control per group."""
    unique = {}
    for index, item in enumerate(run.results):
        # A run may include unlabelled aliases. Keep the original sample index.
        if item["file"] not in labels:
            continue
        previous = unique.setdefault(item["sha256"], (index, item))
        if previous[1]["verdict"] != item["verdict"]:
            return dict(groups=[], patches=[], advice=["相同图片出现不同判定，请先检查推理一致性并复测"])

    groups, patches, advice = [], [], []
    params = run.params
    for expected, kind in (("NG", "漏检"), ("OK", "误检")):
        rows = [row for row in unique.values() if labels[row[1]["file"]] == expected]
        errors = [row for row in rows if row[1]["verdict"] != expected]
        correct = [row for row in rows if row[1]["verdict"] == expected]
        errors.sort(key=lambda row: (row[1].get("score") or 0, row[1]["file"]))
        types = Counter()
        for _, item in errors:
            types.update({str(d.get("type", "未知")) for d in item.get("defects") or []})
        group = dict(kind=kind, expected=expected, total=len(rows), count=len(errors),
                     rate=round(len(errors) / len(rows), 6) if rows else None,
                     no_box=sum(not item.get("defects") for _, item in errors),
                     types=types.most_common(3), examples=[], control=None)
        groups.append(group)
        if not errors or (focus and expected not in focus):
            continue
        selected = [errors[0], errors[-1]] if len(errors) > 1 else errors
        group["examples"] = [_example(row, read) for row in selected]
        if correct:
            control = min(correct, key=lambda row: row[1]["file"])
            group["control"] = _example(control, read)
        else:
            advice.append(f"缺少判对的 {expected} 对照图，请补充同工况样本并复核标注")

        miss = expected == "NG"
        if framework in ULTRALYTICS_FRAMEWORKS or framework == "mobile_binary":
            key = "threshold" if framework == "mobile_binary" else "conf"
            conf = params[key]
            value = round(max(0.01, conf - 0.1) if miss else min(1.0, conf + 0.1), 6)
            if (miss and value < conf) or (not miss and value > conf):
                patches.append({key: value})
                advice.append("降低置信度阈值，检验是否能找回漏检，同时检查新增误检" if miss else
                              "提高置信度阈值，检验误检能否减少，同时检查新增漏检")
            else:
                advice.append(f"{kind}方向已无合适的阈值步长，请复核标注及训练集覆盖情况")
        else:
            area = params["min_area"]
            masked = sum((item.get("anomaly_ratio") or 0) > 0 for _, item in errors)
            if miss:
                if masked < len(errors):
                    advice.append(f"{len(errors) - masked} 张漏检图未记录超出明暗阈值的像素，优先核对亮度和阈值")
                if masked and area > 1:
                    advice.append(f"{masked} 张漏检图有越界像素但没有保留区域，检验最小面积过滤的影响")
                    patches.append({"min_area": max(1, area // 2)})
            else:
                if group["no_box"]:
                    advice.append(f"{group['no_box']} 张误检图无预测框，由整图得分触发，检查评分阈值")
                    threshold = params["score_threshold"]
                    if threshold < 1:
                        patches.append({"score_threshold": min(1.0, threshold + .1)})
                if group["no_box"] < len(errors):
                    patches.append({"min_area": area * 2})
            dark, bright = params["dark_threshold"], params["bright_threshold"]
            new_dark = max(0, dark + (15 if miss else -15))
            new_bright = min(255, bright + (-15 if miss else 15))
            if new_dark != dark and new_dark < bright:
                patches.append({"dark_threshold": new_dark})
            if new_bright != bright and new_bright > dark:
                patches.append({"bright_threshold": new_bright})
            advice.append("分别放宽暗区和亮区的检出条件，检查新增误检" if miss else
                          "分别收紧暗区和亮区的检出条件，检查新增漏检")
    if patches:
        advice.append("对比同类判对图的光照与纹理。若调参仍无改善，先复核标注和采集条件，再决定是否补样训练")
    return dict(groups=groups, patches=patches, advice=advice)
