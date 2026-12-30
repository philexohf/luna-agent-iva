"""Industrial status projections. Never return raw configs, payloads or exceptions."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Callable

from ..engine.system_info import system_tools
from ..engine.tools import Tool
from .system_diagnosis import diagnosis_tool
from .task_runtime import ProjectTask

if TYPE_CHECKING:
    from .agent import IndustrialAgent


def _devices(items):
    return [
        {"id": item["id"], "type": item["type"], "enabled": item["enabled"],
         "observed_connected": item["status"].get("connected"),
         "read_error": bool(item.get("error"))}
        for item in items
    ]


def industrial_system_tools(agent: IndustrialAgent, overview: Callable[[], str]) -> list[Tool]:
    def model():
        llm = agent.llm
        mode = getattr(llm, "mode", "off")
        return {
            "model": agent._current_model_name() or None,
            "provider": "local" if mode == "local" else getattr(getattr(llm, "config", None), "provider", None),
            "edge_mode": mode,
            "edge_model": getattr(llm, "local_model", None),
            "tools_enabled": agent._tools_enabled,
        }

    def tools():
        # Use the active dispatch table. Rebuilding tools can initiate MCP discovery.
        return {"registered": sorted(agent.tool_map),
                "advertised": sorted(agent._advertised) if agent._advertised is not None else None,
                "conditional": sorted(t.name for t in agent.tool_map.values() if t.check_fn)}

    def skills():
        items = agent.skills.list_skills(agent.current_project_id, user_id=agent.user_id)
        return [{"scope": s["scope"], "name": s["name"]} for s in items]

    def mcp():
        return [{"id": s.id, "enabled": s.enabled,
                 "cached_health": agent.mcp.cached_health(s.id) if s.enabled else "disabled"}
                for s in agent.mcp.servers()]

    def vision():
        registry = agent.vision.registry
        models = (registry.get(key) for key in registry.ids())
        return [{"id": m.id, "framework": m.framework, "available": m.available()} for m in models]

    def project():
        pid = agent.current_project_id
        if not pid:
            return {"open": False}
        current = agent.projects.get(pid, owner=agent.user_id)
        return {"open": True, "id": current.id, "status": current.status}

    def budget():
        getter = getattr(agent, "budget_status", None)
        return getter() if callable(getter) else {"state": "unknown"}

    def tasks():
        pid = agent.current_project_id
        result = {"session_todos": dict(Counter(t["status"] for t in agent.todo_list.items)),
                  "project_id": pid, "active_jobs": []}
        if pid:
            agent.projects.get(pid, owner=agent.user_id)
            try:
                result["checkpoint"] = ProjectTask(agent).snapshot()
            except (OSError, ValueError, TypeError):
                result["checkpoint"] = {"state": "unknown"}
            jobs = agent.jobs.list(owner=agent.user_id, metadata={"project_id": pid},
                                   active_only=True, limit=None)
            result["active_jobs"] = [{"id": j.id, "kind": j.kind, "status": j.status} for j in jobs]
            evidence = (result.get("checkpoint") or {}).get("job_evidence", {}) if isinstance(
                result.get("checkpoint"), dict) else {}
            recent = agent.jobs.list(owner=agent.user_id, metadata={"project_id": pid}, limit=10)
            result["recent_jobs"] = [{
                "id": j.id, "kind": j.kind, "status": j.status,
                "evidence_verified": (evidence.get(j.id) or {}).get("verified"),
            } for j in recent]
        return result

    sections = {
        "model": model, "budget": budget, "tools": tools, "skills": skills, "mcp": mcp,
        "search": lambda: {"supervisor_state": agent.search_state() if agent.search_state else "unknown"},
        "cameras": lambda: _devices(agent.acquisition.list_cameras(passive=True)),
        "plcs": lambda: _devices(agent.trigger.list_plcs(passive=True)),
        "vision": vision, "project": project, "tasks": tasks,
    }
    return [*system_tools(overview, sections), diagnosis_tool(agent, sections)]
