"""Pair offline reports by case and exact inputs, without using holdout data for tuning."""

import math


def _number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("基准指标必须是非负有限数")
    return value


def _index(report):
    if report["schema"] != 7 or not isinstance(report["cases"], list) or not report["cases"]:
        raise ValueError("需要非空的 schema 7 基准报告")
    cases = {item["case"]: item for item in report["cases"]}
    if len(cases) != len(report["cases"]):
        raise ValueError("基准场景重复")
    return cases


def compare(previous, current, *, max_slowdown_pct=None, max_extra_images=None):
    try:
        old, new = _index(previous), _index(current)
        if old.keys() != new.keys() or previous["model"] != current["model"]:
            raise ValueError("场景或模型不一致，不能比较")
        rows = []
        for name, b in new.items():
            a = old[name]
            if any(a[k] != b[k] for k in ("dataset_hash", "model_hash", "baseline_params")):
                raise ValueError("数据、模型权重或基线参数变化，不能比较")
            delta = {k: _number(b["test"]["after"][k]) - _number(a["test"]["after"][k])
                     for k in ("fp", "fn")}
            images = _number(b["cost"]["images"]) - _number(a["cost"]["images"])
            elapsed = _number(current["elapsed_ms"][name])
            prior = _number(previous["elapsed_ms"][name])
            if not prior:
                raise ValueError("基准耗时无效")
            slowdown = (elapsed / prior - 1) * 100
            failures = [k for k, v in delta.items() if v > 0]
            if a["tune"]["after"]["gate"] == "pass" and b["tune"]["after"]["gate"] != "pass":
                failures.append("gate")
            if max_slowdown_pct is not None and elapsed - prior > prior * _number(max_slowdown_pct) / 100:
                failures.append("latency")
            if max_extra_images is not None and images > _number(max_extra_images):
                failures.append("cost")
            rows.append(dict(case=name, delta_fp=delta["fp"], delta_fn=delta["fn"],
                             extra_images=images, slowdown_pct=round(slowdown, 2), failures=failures))
        return dict(baseline_policy=previous["policy"], cases=rows,
                    max_slowdown_pct=max_slowdown_pct, max_extra_images=max_extra_images,
                    passed=not any(r["failures"] for r in rows))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("基准报告字段缺失或格式无效") from exc
