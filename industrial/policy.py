"""工业风险策略矩阵：工具风险分级、敏感字段识别与确认要求。"""

from __future__ import annotations

from typing import Any

RISK_READ = "read"
RISK_COMPUTE = "compute"
RISK_PARAM = "param"
RISK_PRODUCTION = "production"
RISK_EXTERNAL = "external"
RISK_DELIVERABLE = "deliverable"

_RISK_MATRIX: dict[str, dict[str, Any]] = {
    "result_read": {"level": RISK_READ, "confirm": False, "why": "分页读取当前会话的工具结果"},
    "session_search": {"level": RISK_READ, "confirm": False, "why": "检索当前项目已保存的会话"},
    "session_read": {"level": RISK_READ, "confirm": False, "why": "只读历史消息片段"},
    "image_recall": {"level": RISK_READ, "confirm": False, "why": "复查当前会话已发送的图片"},
    "discover_tools": {"level": RISK_READ, "confirm": False, "why": "仅查询和选择当前可见的工具"},
    "system_overview": {"level": RISK_READ, "confirm": False, "why": "读取系统架构说明"},
    "system_diagnose": {"level": RISK_READ, "confirm": False, "why": "只读本地故障分析"},
    "system_status": {"level": RISK_READ, "confirm": False, "why": "读取本地运行状态摘要"},
    "project_list": {"level": RISK_READ, "confirm": False, "why": "只读项目列表"},
    "project_create": {"level": RISK_PARAM, "confirm": True, "why": "创建项目"},
    "project_open": {"level": RISK_PARAM, "confirm": True, "why": "切换项目会重建会话与工作区上下文"},
    "project_update": {"level": RISK_PARAM, "confirm": True, "why": "修改项目需求 spec"},
    "project_memory_read": {"level": RISK_READ, "confirm": False, "why": "只读项目记忆"},
    "project_memory_append": {"level": RISK_PARAM, "confirm": True, "why": "写入项目记忆"},
    "mcp_servers": {"level": RISK_READ, "confirm": False, "why": "只读 MCP 配置"},
    "mcp_test": {"level": RISK_EXTERNAL, "confirm": True, "why": "连接外部 MCP 服务"},
    "vision_models": {"level": RISK_READ, "confirm": False, "why": "只读模型清单"},
    "dataset_import": {"level": RISK_PARAM, "confirm": True, "why": "归档图片并创建数据集"},
    "training_list": {"level": RISK_READ, "confirm": False, "why": "查询训练记录和模型"},
    "training_start": {"level": RISK_COMPUTE, "confirm": True, "why": "训练模型并保存权重"},
    "training_register": {"level": RISK_PRODUCTION, "confirm": True, "why": "注册项目推理模型"},
    "inspection_review": {"level": RISK_COMPUTE, "confirm": True, "why": "启动四角色联合评审任务"},
    "experiment_start": {"level": RISK_COMPUTE, "confirm": True, "why": "批量试跑回归集并写入实验记录"},
    "experiment_threshold": {"level": RISK_READ, "confirm": False, "why": "只读试算分类阈值"},
    "experiment_list": {"level": RISK_READ, "confirm": False, "why": "查看实验历史"},
    "experience_save": {"level": RISK_PARAM, "confirm": True, "why": "保存项目内的版本复测经验"},
    "experiment_adopt": {"level": RISK_PRODUCTION, "confirm": True, "why": "采用实验参数生成方案新版本"},
    "vision_run": {"level": RISK_COMPUTE, "confirm": True, "why": "批量/GPU 推理占用算力并写执行记录"},
    "vision_inspect_sample": {"level": RISK_READ, "confirm": False, "why": "读取已校验样本的检测证据"},
    "vision_batch_quality": {"level": RISK_READ, "confirm": False, "why": "读取同项目运行快照和回归标注，比较批次统计"},
    "vision_overlay": {"level": RISK_READ, "confirm": False, "why": "生成派生叠加图"},
    "vision_metrics": {"level": RISK_READ, "confirm": False, "why": "只读指标"},
    "solution_create": {"level": RISK_PARAM, "confirm": True, "why": "创建方案"},
    "solution_list": {"level": RISK_READ, "confirm": False, "why": "只读方案列表"},
    "solution_get": {"level": RISK_READ, "confirm": False, "why": "只读方案详情"},
    "solution_compare": {"level": RISK_READ, "confirm": False, "why": "只读候选方案对比"},
    "solution_apply": {"level": RISK_PRODUCTION, "confirm": True, "why": "修改检测参数/判定口径会影响生产"},
    "solution_diff": {"level": RISK_READ, "confirm": False, "why": "只读版本差异"},
    "solution_rollback": {"level": RISK_PRODUCTION, "confirm": True, "why": "回滚方案参数"},
    "solution_preview": {"level": RISK_READ, "confirm": False, "why": "只读预览"},
    "solution_export": {"level": RISK_DELIVERABLE, "confirm": True, "why": "生成交付制品"},
    "run_list": {"level": RISK_READ, "confirm": False, "why": "只读执行记录"},
    "run_get": {"level": RISK_READ, "confirm": False, "why": "只读执行记录"},
    "job_status": {"level": RISK_READ, "confirm": False, "why": "只读任务状态"},
    "job_list": {"level": RISK_READ, "confirm": False, "why": "只读任务列表"},
    "job_cancel": {"level": RISK_COMPUTE, "confirm": True, "why": "取消正在运行的任务"},
    "device_probe": {"level": RISK_READ, "confirm": False, "why": "只读本机环境探测"},
    "camera_list": {"level": RISK_READ, "confirm": False, "why": "只读相机列表"},
    "camera_status": {"level": RISK_READ, "confirm": False, "why": "只读相机状态"},
    "camera_capture": {"level": RISK_COMPUTE, "confirm": True, "why": "触发相机采集并保存帧"},
    "signal_read": {"level": RISK_READ, "confirm": False, "why": "只读设备 IO 信号"},
    "signal_write": {"level": RISK_PRODUCTION, "confirm": True, "why": "写入设备/PLC 信号影响生产"},
    "device_snapshot": {"level": RISK_READ, "confirm": False, "why": "采集设备状态快照"},
    "device_restore": {"level": RISK_PRODUCTION, "confirm": True, "why": "恢复设备参数/IO 状态"},
    "plc_list": {"level": RISK_READ, "confirm": False, "why": "只读 PLC 列表"},
    "plc_status": {"level": RISK_READ, "confirm": False, "why": "只读 PLC 状态与信号"},
    "plc_cycle_run": {"level": RISK_PRODUCTION, "confirm": True, "why": "运行触发周期并回写结果/剔除信号"},
    "plc_cycles": {"level": RISK_READ, "confirm": False, "why": "只读触发周期记录"},
    "plc_signal_write": {"level": RISK_PRODUCTION, "confirm": True, "why": "写入 PLC 生产信号"},
    "knowledge_search": {"level": RISK_READ, "confirm": False, "why": "只读知识库检索"},
    "knowledge_list": {"level": RISK_READ, "confirm": False, "why": "只读知识库文档列表"},
    "knowledge_add": {"level": RISK_PARAM, "confirm": True, "why": "写入/覆盖知识库文档"},
    "knowledge_delete": {"level": RISK_PARAM, "confirm": True, "why": "删除知识库文档"},
    "skill_list": {"level": RISK_READ, "confirm": False, "why": "只读技能列表"},
    "skill_read": {"level": RISK_READ, "confirm": False, "why": "只读技能正文"},
    "skill_save": {"level": RISK_PARAM, "confirm": True, "why": "写入/覆盖技能卡"},
    "skill_delete": {"level": RISK_PARAM, "confirm": True, "why": "删除技能卡"},
    "read_project_file": {"level": RISK_READ, "confirm": False, "why": "只读读取项目工作区文件（含 PDF/Word 抽文）"},
    "read_upload": {"level": RISK_READ, "confirm": False, "why": "只读读取项目上传附件文本"},
    "math_calc": {"level": RISK_READ, "confirm": False, "why": "只读符号计算"},
    "run_python_code": {"level": RISK_COMPUTE, "confirm": False, "why": "只读 AST 沙箱数值计算"},
    "render_plot": {"level": RISK_COMPUTE, "confirm": False, "why": "沙箱绘图并写入项目 drawings/ 目录"},
    "requirements_assess": {"level": RISK_READ, "confirm": False, "why": "只读需求完整性评估"},
    "ask_user": {"level": RISK_READ, "confirm": False, "why": "向用户提问澄清需求"},
    "step_confirm": {"level": RISK_READ, "confirm": False, "why": "请求人工确认后继续下一步"},
    "feedback_create": {"level": RISK_PARAM, "confirm": True, "why": "创建效果反馈工单"},
    "feedback_list": {"level": RISK_READ, "confirm": False, "why": "只读反馈工单列表"},
    "feedback_compare": {"level": RISK_READ, "confirm": False, "why": "只读基线/当前版本对比"},
    "regression_add": {"level": RISK_PARAM, "confirm": True, "why": "写入回归集真值条目"},
    "regression_list": {"level": RISK_READ, "confirm": False, "why": "只读回归集"},
    "regression_eval": {"level": RISK_READ, "confirm": False, "why": "只读回归评测"},
    "diagnostics_collect": {"level": RISK_READ, "confirm": False, "why": "只读采集诊断证据包"},
    "diagnostics_list": {"level": RISK_READ, "confirm": False, "why": "只读诊断证据包列表"},
    "deployment_check": {"level": RISK_READ, "confirm": False, "why": "只读部署环境/交付前检查"},
    "deployment_package": {"level": RISK_DELIVERABLE, "confirm": True, "why": "生成部署交付包（模型/配置/脚本）"},
    "deployment_verify": {"level": RISK_COMPUTE, "confirm": True, "why": "运行目标环境自检脚本"},
    "deployment_accept": {"level": RISK_DELIVERABLE, "confirm": True, "why": "记录交付验收结果"},
    "deployment_list": {"level": RISK_READ, "confirm": False, "why": "只读部署包列表"},
}

SENSITIVE_SPEC_FIELDS = frozenset({
    "params",
    "judgement",
    "model",
    "postprocess",
    "export",
    "threshold",
    "thresholds",
    "rule",
    "cycle_time_ms",
})


# Mandatory even when a tool advertises a weaker approval tier.
MANDATORY_APPROVALS = frozenset(name for name, rule in _RISK_MATRIX.items() if rule["confirm"])


def risk_for(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    tool_name = str(name or "")
    if tool_name.startswith("mcp__"):
        info = {"level": RISK_EXTERNAL, "confirm": True, "why": "调用外部 MCP 工具"}
    else:
        info = dict(_RISK_MATRIX.get(tool_name, {"level": RISK_PARAM, "confirm": True, "why": "未知工具默认要求确认"}))
    sensitive: list[str] = []
    if isinstance(args, dict):
        patch = args.get("patch") if isinstance(args.get("patch"), dict) else None
        if patch is not None:
            sensitive = sensitive_patch_fields(patch)
            if sensitive and info["level"] == RISK_PARAM:
                info["level"] = RISK_PRODUCTION
                info["why"] = f"修改敏感字段: {', '.join(sensitive)}"
    info["sensitive_fields"] = sensitive
    return info


def sensitive_patch_fields(patch: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(patch, dict):
        for key, value in patch.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if str(key).lower() in SENSITIVE_SPEC_FIELDS:
                found.append(path)
            elif isinstance(value, dict):
                found.extend(sensitive_patch_fields(value, path))
    return found


def requires_confirmation(name: str, args: dict[str, Any] | None = None) -> bool:
    return bool(risk_for(name, args).get("confirm"))
