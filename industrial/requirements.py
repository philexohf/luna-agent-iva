"""需求采集表：结构化字段、缺失关键项与最晚决定时间评估。"""

from __future__ import annotations

import datetime as _dt
from typing import Any

REQUIREMENT_FIELDS: tuple[dict[str, Any], ...] = (
    {
        "key": "workpiece",
        "label": "工件/被测对象",
        "required": True,
        "hint": "如：连接器端子、外壳、PCB 焊点",
    },
    {
        "key": "defect_types",
        "label": "缺陷类型",
        "required": True,
        "hint": "如：划伤、缺料、变形、污渍",
    },
    {
        "key": "judgement",
        "label": "判定口径",
        "required": True,
        "hint": "OK/NG 规则、阈值、漏检/误检优先级",
    },
    {
        "key": "sample_stats",
        "label": "样图与真值",
        "required": True,
        "hint": "样图数量、分辨率、NG/OK 比例、是否有标注",
    },
    {
        "key": "cycle_time_ms",
        "label": "节拍(ms)",
        "required": False,
        "hint": "单件允许的检测节拍",
    },
    {
        "key": "camera",
        "label": "相机/分辨率",
        "required": False,
        "hint": "相机型号、分辨率、触发方式",
    },
    {
        "key": "lighting",
        "label": "光照条件",
        "required": False,
        "hint": "光源类型、方向、亮度或曝光设置，便于复核历史检测经验",
    },
    {
        "key": "delivery",
        "label": "交付形态",
        "required": False,
        "hint": "副驾 / 脚本包 / exe 安装包 / 加密狗",
    },
    {
        "key": "environment",
        "label": "部署环境",
        "required": False,
        "hint": "目标机配置、是否 CUDA、是否离线内网",
    },
)

DECISION_DEADLINE_HINT = "请在 spec.decision_deadline（或 decision_deadlines.<字段>）填写 YYYY-MM-DD"


def _empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, set)):
        return len(value) == 0
    if isinstance(value, dict):
        return len(value) == 0
    return False


def _parse_date(raw: Any) -> _dt.date | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return _dt.date.fromisoformat(text[:10])
    except ValueError:
        return None


def assess_requirements(spec: dict[str, Any] | None) -> dict[str, Any]:
    """按模板评估项目 spec，返回缺失项、字段表、截止时间与 markdown 表格。"""
    data = spec if isinstance(spec, dict) else {}
    today = _dt.date.today()
    fields: list[dict[str, Any]] = []
    missing_required: list[str] = []
    missing_optional: list[str] = []
    for item in REQUIREMENT_FIELDS:
        key = str(item["key"])
        value = data.get(key)
        present = not _empty(value)
        row = {
            "key": key,
            "label": item["label"],
            "required": bool(item["required"]),
            "hint": item["hint"],
            "present": present,
            "value": value,
        }
        fields.append(row)
        if not present:
            if item["required"]:
                missing_required.append(str(item["label"]))
            else:
                missing_optional.append(str(item["label"]))

    deadlines_raw = data.get("decision_deadlines") if isinstance(data.get("decision_deadlines"), dict) else {}
    general_deadline = data.get("decision_deadline")
    deadline_rows: list[dict[str, Any]] = []
    if not _empty(general_deadline):
        d = _parse_date(general_deadline)
        deadline_rows.append({
            "scope": "整体需求",
            "date": str(general_deadline),
            "days_left": (d - today).days if d else None,
            "overdue": bool(d and d < today),
        })
    for key, raw in deadlines_raw.items():
        if _empty(raw):
            continue
        d = _parse_date(raw)
        deadline_rows.append({
            "scope": str(key),
            "date": str(raw),
            "days_left": (d - today).days if d else None,
            "overdue": bool(d and d < today),
        })
    valid_dates = [d for d in (_parse_date(r["date"]) for r in deadline_rows) if d is not None]
    latest_decision_time = min(valid_dates).isoformat() if valid_dates else ""
    if not deadline_rows:
        latest_decision_time = "未设置"

    complete = not missing_required
    lines = [
        "| 项目 | 必需 | 状态 | 当前值/提示 |",
        "|---|---|---|---|",
    ]
    for row in fields:
        status = "已提供" if row["present"] else ("缺失(关键)" if row["required"] else "缺失(可选)")
        value = row["value"] if row["present"] else f"待确认：{row['hint']}"
        if isinstance(value, (dict, list)):
            import json

            value = json.dumps(value, ensure_ascii=False)
        lines.append(f"| {row['label']} | {'是' if row['required'] else '否'} | {status} | {value} |")
    if deadline_rows:
        lines.extend(["", "| 决定项 | 最晚决定时间 | 剩余天数 |", "|---|---|---|"])
        for row in deadline_rows:
            left = "—" if row["days_left"] is None else (f"已超期 {abs(row['days_left'])} 天" if row["overdue"] else f"{row['days_left']} 天")
            lines.append(f"| {row['scope']} | {row['date']} | {left} |")
    else:
        lines.extend(["", f"> 最晚决定时间：未设置（{DECISION_DEADLINE_HINT}）"])

    return {
        "complete": complete,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "fields": fields,
        "deadlines": deadline_rows,
        "latest_decision_time": latest_decision_time,
        "deadline_hint": DECISION_DEADLINE_HINT,
        "table": "\n".join(lines),
    }
