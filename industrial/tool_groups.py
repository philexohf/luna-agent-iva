"""Industrial vocabulary for the first model request; discovery handles missed intent."""

from ..engine.discovery import ToolGroup

GROUPS = {
    "history": ToolGroup("session_search session_read", "历史 会话 上次 之前 聊过 讨论 以前 当时 history session"),
    "common": ToolGroup("discover_tools ask_user step_confirm todo_write system_ project_list job_status result_read image_recall", ""),
    "project": ToolGroup("project_ requirements_assess", "项目 需求 工件 规格 节拍 project requirements"),
    "solution": ToolGroup("solution_ requirements_assess vision_models", "方案 版本 回滚 对比 定稿 solution rollback"),
    "vision": ToolGroup("vision_ run_list run_get solution_list solution_get",
                        "检测 缺陷 推理 试跑 复测 模型 批次 叠加图 指标 复核 inspect inspection vision inference yolo model"),
    "review": ToolGroup("experiment_ experience_ inspection_review parallel_review solution_list solution_get run_get",
                        "实验 评审 调参 候选 经验 互审 阈值 试算 experiment review tuning threshold"),
    "feedback": ToolGroup("feedback_ regression_ run_get vision_inspect_sample vision_batch_quality",
                          "误检 漏检 误判 反馈 回归 工单 feedback regression"),
    "training": ToolGroup("training_ dataset_import vision_models", "训练 数据集 权重 标注 training train dataset"),
    "devices": ToolGroup("camera_ plc_ device_ signal_", "相机 摄像头 采集 设备 信号 触发 工位 产线 camera plc capture"),
    "deployment": ToolGroup("deployment_ solution_export solution_list solution_get", "部署 验收 交付 打包 导出 deploy deployment export"),
    "jobs": ToolGroup("job_ diagnostics_", "任务 取消 后台 诊断 排障 日志 job jobs diagnostics"),
    "knowledge": ToolGroup("knowledge_ skill_ project_memory_ read_upload", "知识 手册 规范 技能 记忆 检索 knowledge skill memory"),
    "search": ToolGroup("mcp_", "联网 网页 搜索 官网 互联网 文献 最新 mcp search web"),
    "files": ToolGroup("read grep list read_project_file read_upload", "文件 附件 目录 样图 文档 读取 file files upload"),
    "code": ToolGroup("read grep list edit write run", "命令 脚本 代码 终端 编程 shell command code"),
    "compute": ToolGroup("math_calc run_python_code render_plot", "计算 验算 统计 绘图 画图 插画 图表 曲线 python png plot"),
}
