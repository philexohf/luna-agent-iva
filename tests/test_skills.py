"""技能库：内置技能、全局/项目自定义、安全边界、Agent 注入与工具注册。"""

from __future__ import annotations

import json

from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.skills import SkillStore

from _fakes import FakeLLM


def _setup(tmp_path):
    base = tmp_path / "data"
    projects = ProjectStore(base)
    p = projects.create("P", owner="default")
    store = SkillStore(projects, data_dir=base)
    return projects, store, p


def test_builtin_skills_list_read_and_catalog(tmp_path):
    _, store, p = _setup(tmp_path)
    summary = store.summary(p.id)
    names = {s["name"] for s in summary["skills"]}
    assert {"需求澄清", "方案设计", "采集排障", "模型评估与阈值", "部署验收"} <= names
    assert summary["builtin_count"] >= 5
    assert all(s["readonly"] for s in summary["skills"] if s["scope"] == "builtin")

    skill = store.read_skill("需求澄清", scope="builtin")
    assert "requirements_assess" in skill["content"]
    catalog = store.catalog(project_id=p.id)
    assert "可用技能" in catalog and "skill_read" in catalog and "需求澄清" in catalog


def test_skill_save_overwrite_read_delete_global_and_project(tmp_path):
    _, store, p = _setup(tmp_path)
    saved = store.save_skill(
        "来料抽检",
        "# 来料抽检\n\n1. 先检查批次号\n2. 采集 5 张样图\n",
        description="来料抽检标准流程",
        scope="project",
        project_id=p.id,
        user_id="default",
    )
    assert saved["ok"] and saved["scope"] == "project"
    got = store.read_skill("来料抽检", project_id=p.id)
    assert got["scope"] == "project" and "批次号" in got["content"]
    assert "来料抽检" in store.catalog(project_id=p.id)
    assert store.summary(p.id)["project_count"] == 1

    try:
        store.save_skill("来料抽检", "新内容", scope="project", project_id=p.id)
        assert False
    except ValueError:
        pass
    store.save_skill("来料抽检", "新内容", scope="project", project_id=p.id, overwrite=True)
    assert "新内容" in store.read_skill("来料抽检", project_id=p.id)["content"]

    store.save_skill("全局规范", "全局技能正文", scope="global")
    assert store.summary(p.id)["global_count"] == 1
    assert store.read_skill("全局规范")["scope"] == "global"

    store.delete_skill("来料抽检", scope="project", project_id=p.id)
    assert store.summary(p.id)["project_count"] == 0
    assert any(s["name"] == "需求澄清" for s in store.list_skills(p.id))


def test_skill_security_and_builtin_protection(tmp_path):
    projects, store, p = _setup(tmp_path)
    for bad in ("../evil", "..\\evil", "", "."):
        try:
            store.save_skill(bad, "x", scope="project", project_id=p.id)
            assert False, bad
        except ValueError:
            pass
    try:
        store.save_skill("x", "x", scope="builtin")
        assert False
    except ValueError:
        pass
    try:
        store.delete_skill("需求澄清", scope="builtin")
        assert False
    except ValueError:
        pass
    try:
        store.save_skill("x", "x", scope="project", project_id=p.id, user_id="other")
        assert False
    except KeyError:
        pass
    try:
        store.read_skill("不存在技能")
        assert False
    except ValueError:
        pass


def test_skills_injected_into_agent_prompt_and_tools(tmp_path):
    agent = IndustrialAgent(llm=FakeLLM([]), data_dir=tmp_path / "data", user_id="default")
    names = {t.name for t in agent.tools}
    assert {"skill_list", "skill_read", "skill_save", "skill_delete"} <= names
    prompt = agent._build_system_prompt()
    assert "可用技能（Skills）" in prompt and "需求澄清" in prompt
    raw = agent.tool_map["skill_read"].handler({"name": "需求澄清"})
    data = json.loads(raw)
    assert "requirements_assess" in data["content"]
