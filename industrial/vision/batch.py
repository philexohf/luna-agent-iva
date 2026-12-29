"""Read-only run comparison. No access to live workspace images or model inference."""

from collections import Counter
from io import BytesIO
from statistics import median, mean

from ..evaluation import norm_verdict
from ..feedback import FeedbackStore
from ..strategy import batch_steps
from ..util import stable_hash
from .imaging import image_quality


MAX_PROBES = 32


def _ratio(n, d):
    return round(n / d, 6) if d else None


def _profile(vision, run, uid, labels, groups=None):
    from PIL import Image, ImageStat

    if (run.status != "succeeded" or not run.results or len(run.results) != len(run.input_manifest)
            or stable_hash(run.input_manifest) != run.input_hash):
        raise ValueError("需要成功且输入清单完整的运行记录")
    unique = {}
    counts = Counter()
    for index, (src, row) in enumerate(zip(run.input_manifest, run.results)):
        if not src.get("sha256") or any(src.get(k) != row.get(k) for k in ("sha256", "file", "sample_id")):
            raise ValueError("运行记录与样本清单不一致")
        digest, verdict = src["sha256"], norm_verdict(row["verdict"])
        if digest in unique:
            if unique[digest][1] != verdict:
                raise ValueError("相同图片的判定不一致，请复测")
            continue
        unique[digest] = (index, verdict)
        counts["predicted_ng"] += verdict == "NG"
        truth = labels.get(digest)
        if truth:
            counts[truth] += 1
            counts["fp"] += truth == "OK" and verdict == "NG"
            counts["fn"] += truth == "NG" and verdict == "OK"

    # SHA order makes sampling independent of filenames and directory order.
    probes = sorted(unique)[:MAX_PROBES]
    brightness, focus, bright, dark, dimensions = [], [], [], [], set()
    highlights = 0
    for digest in probes:
        index = unique[digest][0]
        with Image.open(BytesIO(vision.sample_bytes(run, index, uid))) as image:
            gray = image.convert("RGB").convert("L")
            dimensions.add(gray.size)
            brightness.append(ImageStat.Stat(gray).mean[0])
            q = image_quality(gray)
            truth = labels.get(digest)
            if groups and truth:
                bucket = "controls" if truth == unique[digest][1] else "examples"
                groups[truth][bucket].append(q)
            bright.append(q["bright_fraction"])
            dark.append(q["dark_fraction"])
            highlights += q["highlight"] is not None
            if q["focus"] is not None:
                focus.append(q["focus"])
    ok, ng = counts["OK"], counts["NG"]
    profile = dict(
        run_id=run.id, total=len(run.results), unique=len(unique), duplicates=len(run.results) - len(unique),
        labeled_ok=ok, labeled_ng=ng, coverage=_ratio(ok + ng, len(unique)),
        predicted_ng_rate=_ratio(counts["predicted_ng"], len(unique)),
        fp=counts["fp"] if ok else None, fn=counts["fn"] if ng else None,
        fpr=_ratio(counts["fp"], ok), fnr=_ratio(counts["fn"], ng),
        sampled=len(probes), median_gray=round(median(brightness), 2),
        bright_fraction=round(mean(bright), 6), dark_fraction=round(mean(dark), 6),
        highlight_rate=_ratio(highlights, len(probes)), focus_count=len(focus),
        median_focus=round(median(focus), 4) if focus and len(dimensions) == 1 else None,
    )
    return profile, set(unique), dimensions, Counter(int(v // 16) for v in brightness)


def batch_report(vision, run_id, baseline_id=None, *, user_id="default"):
    current = vision.get_run(run_id, user_id=user_id)
    baseline = None
    if baseline_id is not None:
        baseline = vision.get_run(baseline_id, user_id=user_id)
        if baseline.project_id != current.project_id or baseline.id == current.id:
            raise ValueError("请选择同一项目中的另一条运行记录作为基线")
    relevant = {item.get("sha256") for run in (current, baseline) if run for item in run.input_manifest}
    labels = {}
    for row in FeedbackStore(vision.projects, vision.runs).list_regression(current.project_id, user_id=user_id):
        digest = row.get("sha256")
        if digest and digest in relevant:
            truth = norm_verdict(row["expected_verdict"])
            if labels.setdefault(digest, truth) != truth:
                raise ValueError("回归集中同一图片存在冲突标注，请先核对")

    groups = {label: dict(kind=kind, examples=[], controls=[]) for label, kind in (("NG", "漏检"), ("OK", "误检"))}
    now, hashes, sizes, bins = _profile(vision, current, user_id, labels, groups)
    warnings = []
    report = dict(current=now, baseline=None, comparison=None, warnings=warnings)
    profiles = [now]
    if baseline:
        old, previous, old_sizes, old_bins = _profile(vision, baseline, user_id, labels)
        report["baseline"] = old
        profiles.append(old)
        shared = len(hashes & previous)
        same_model = (current.model_id, current.model_hash, current.params) == (
            baseline.model_id, baseline.model_hash, baseline.params)
        if shared:
            warnings.append(f"两批有 {shared} 张相同图片，不能作为完全独立的批次。")
        if not same_model:
            warnings.append("模型或参数不同，判定变化不能单独归因于成像。")
        if sizes != old_sizes or len(sizes) != 1:
            warnings.append("抽样图像尺寸不统一，不比较边缘清晰度。")
        # Total variation of per-image mean brightness histograms, not a significance test.
        distance = sum(abs(bins[i] / now["sampled"] - old_bins[i] / old["sampled"]) for i in range(16)) / 2
        delta = {}
        for key in ("median_gray", "bright_fraction", "dark_fraction", "highlight_rate",
                    "median_focus", "predicted_ng_rate", "fpr", "fnr"):
            valid = now[key] is not None and old[key] is not None and (key != "median_focus" or sizes == old_sizes)
            delta[key] = round(now[key] - old[key], 6) if valid else None
        report["comparison"] = dict(shared=shared, same_model_and_params=same_model,
                                    gray_tv=round(distance, 6), delta=delta)
    if any(p["coverage"] < 1 for p in profiles):
        warnings.append("回归标注覆盖不全，误检率与漏检率仅反映已标注子集。")
    if any(not p["labeled_ok"] or not p["labeled_ng"] for p in profiles):
        warnings.append("缺少 OK 或 NG 标注，对应错误率无法计算。预测 NG 比例不等于误检率。")
    if any(p["sampled"] < 10 for p in profiles):
        warnings.append("至少一个批次不足 10 张独立样本，请补充样本后再判断趋势。")
    if any(p["sampled"] < p["unique"] for p in profiles):
        warnings.append("成像指标按图片哈希顺序抽样，标注和判定统计覆盖整批去重图片。")
    if any(p["focus_count"] < p["sampled"] for p in profiles):
        warnings.append("部分图片缺少可用纹理，清晰度仅统计可计算的样本。")
    report["strategy"] = batch_steps(report, groups.values())
    return report
