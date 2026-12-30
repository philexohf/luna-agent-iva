"""Read-only fault triage. Separate observed failures from unverified connectivity."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Callable

from ..engine.system_info import read_sections
from ..engine.tools import ApprovalTier, CostHint, CostTier, Tool
from .mcp.client import LocalSearchClient

if TYPE_CHECKING:
    from .agent import IndustrialAgent


_TARGETS = ("search", "mcp", "devices", "vision", "tasks")
_FAILURES = {
    "port_occupied": ("启动时本机端口被其他服务占用", "核对本机 8765 端口归属，勿直接结束进程"),
    "key_preflight_failed": ("启动时凭据预检失败", "核对下方当前预检结果，配置修正后再申请启动"),
    "script_missing": ("启动时缺少搜索脚本", "检查安装包中的 luna-search-mcp/server.py"),
    "process_exited": ("搜索进程已退出，退出原因未确认", "在本机检查退出码和已脱敏的启动日志"),
    "startup_timeout": ("搜索服务启动超时", "检查启动耗时与本地 MCP 初始化日志"),
    "startup_exception": ("启动过程出现异常", "检查工作台使用的 Python 环境与启动日志"),
}


def _search(agent) -> dict:
    # Resolve the configured route first. A remote service does not use the local key.
    server = next((s for s in agent.mcp.servers() if s.id == "luna_search"), None)
    if server is None:
        return {"configured": False}
    local = LocalSearchClient.matches(server)
    name = agent.mcp.local_tool_name(server, "web_search")
    return {
        "configured": True, "enabled": server.enabled, "local": local,
        "allowed": server.allow is None or "web_search" in server.allow,
        "registered": name in agent.tool_map, "tool": name,
        "cached_health": agent.mcp.cached_health(server.id) if server.enabled else "disabled",
    }


def _recent_jobs(agent) -> dict:
    pid = agent.current_project_id
    if not pid:
        return {"project_open": False}
    agent.projects.get(pid, owner=agent.user_id)
    jobs = agent.jobs.list(owner=agent.user_id, metadata={"project_id": pid}, limit=10)
    evidence = {}
    try:
        from .task_runtime import ProjectTask

        evidence = (ProjectTask(agent).snapshot() or {}).get("job_evidence") or {}
    except (KeyError, ValueError, TypeError, OSError):
        evidence = {}
    return {"project_open": True, "recent": [
        {"id": j.id, "kind": j.kind, "status": j.status,
         "evidence_verified": (evidence.get(j.id) or {}).get("verified")
         if isinstance(evidence, dict) else None} for j in jobs
    ]}


def _connection(item, add):
    health = item["cached_health"]
    server = item.get("id", "luna_search")
    if health == "disabled":
        add("disabled", server, "MCP 配置已停用", "核对是否需要启用该配置")
    elif health == "unavailable":
        add("unavailable", server, "最近可用性检查失败，具体原因未验证", "经批准后使用 mcp_test 复查")
    elif health != "available":
        add("unverified", server, "连接缓存未检查、已过期或在宽限期内", "需要实时验证时经批准调用 mcp_test")


def _search_findings(route, service, add):
    if not route["configured"]:
        add("missing", "luna_search", "未配置内置搜索 MCP", "检查 MCP 列表，其他搜索提供方需单独核实")
        return
    _connection(route, add)
    if not route["enabled"]:
        return
    if not route["allowed"]:
        add("restricted", "web_search", "配置未允许 web_search", "请管理员核对工具白名单")
    elif not route["registered"]:
        add("unregistered", "web_search", "当前未注册搜索工具", "检查工具权限、MCP 工具发现和注册刷新情况")
    if not route["local"] or not service:
        return
    state = service.get("supervisor_state")
    if state == "failed":
        cause, step = _FAILURES.get(service.get("failure_code"), ("托管服务失败，原因未确认", "检查本机启动日志"))
        add("failed", "search", cause, step)
    elif state == "disabled":
        add("disabled", "search", "本机自动启动已停用，外部进程状态未知", "核对自动启动策略和外部实例")
    elif state in ("stopped", "starting", "unknown"):
        add("unverified", "search", "尚未确认托管服务就绪", "检查托管进程状态，勿重复启动")
    if service.get("key_preflight") is False:
        add("preflight", "search", "当前本机凭据缺失或格式不符合启动要求", "在本机核对 Tavily 配置，不在聊天中发送密钥")
    if service.get("script_present") is False:
        add("missing", "search", "当前本机搜索脚本不存在", "检查搜索组件安装是否完整")


def _diagnose(agent, sections, target):
    readers = {}
    if target in ("all", "search"):
        readers["search"] = lambda: _search(agent)
    if target in ("all", "mcp"):
        readers["mcp"] = sections["mcp"]
    if target in ("all", "devices"):
        readers.update(cameras=sections["cameras"], plcs=sections["plcs"])
    if target in ("all", "vision"):
        readers["vision"] = sections["vision"]
    if target in ("all", "tasks"):
        readers["tasks"] = lambda: _recent_jobs(agent)
    evidence = read_sections(readers)
    route = evidence.get("search", {})
    if route.get("local") and route.get("enabled"):
        read = agent.search_diagnostics or sections["search"]
        evidence["supervisor"] = read_sections({"local": read})["local"]

    findings = []

    def add(code, subject, observation, next_check):
        findings.append({"code": code, "subject": subject, "observation": observation, "next_check": next_check})

    for name, data in evidence.items():
        if isinstance(data, dict) and data.get("state") == "unknown":
            add("unknown", name, "读取状态失败，无法判断", "检查对应服务是否已装配")
        elif name == "search":
            _search_findings(data, evidence.get("supervisor"), add)
        elif name == "mcp":
            for item in data:
                if item["id"] != "luna_search" or "configured" not in route:
                    _connection(item, add)
        elif name in ("cameras", "plcs"):
            for item in data:
                device = name + "/" + item["id"]
                if not item["enabled"]:
                    add("disabled", device, "设备配置已停用", "核对目标设备与启用策略")
                elif item["read_error"] or item["observed_connected"] is None:
                    add("unknown", device, "无可靠连接记录", "请现场确认设备状态，勿自动采集或写信号")
                elif not item["observed_connected"]:
                    add("disconnected", device, "适配器记录为未连接，物理故障未确认", "核对设备配置与连接记录")
        elif name == "vision":
            for item in data:
                if not item["available"]:
                    step = "检查 Pillow 和 NumPy 是否安装" if item["framework"] == "builtin" else "检查权重文件是否存在及校验值是否匹配"
                    add("unavailable", item["id"], "模型未通过本地可用性检查", step)
        elif name == "tasks":
            if not data["project_open"]:
                add("unknown", name, "未打开项目，无法检查后台任务", "选择目标项目后再查")
            for job in data.get("recent", []):
                if job["status"] == "failed":
                    add("failed", job["id"], "项目最近十条任务中有失败记录，不代表当前仍故障", "用 job_status 核对此任务及后续重试结果")
                elif job.get("evidence_verified") is False:
                    add("evidence_unverified", job["id"], "后台任务证据核验失败或证据已变化", "核对运行记录、样本和报告后重新核验")
    return {"target": target, "evidence": evidence, "findings": findings,
            "scope": "仅检查本地记录。未实测网络、凭据有效性、设备或推理。无发现不等于运行正常。"}


def diagnosis_tool(agent: IndustrialAgent, sections: dict[str, Callable]) -> Tool:
    def diagnose(args):
        target = args.get("target", "all")
        if target not in ("all", *_TARGETS):
            return json.dumps({"error": "未知诊断范围", "targets": _TARGETS}, ensure_ascii=False)
        return json.dumps(_diagnose(agent, sections, target), ensure_ascii=False, separators=(",", ":"))

    return Tool(name="system_diagnose", description="只读排障。按范围返回运行证据、异常发现与下一步检查建议，不发起连接或修复。",
                parameters={"target": {"type": "string", "enum": ["all", *_TARGETS], "optional": True,
                                       "description": "搜索、MCP、设备、视觉模型、项目任务或全部"}},
                handler=diagnose, readonly=True, cost_hint=CostHint(CostTier.FREE, note="本地检查"),
                approval_tier=ApprovalTier.ALLOW)
