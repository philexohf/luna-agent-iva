"""项目对象、记忆、工作区路径守卫与事件 trace。"""

from __future__ import annotations

import json

import pytest

from luna_industrial.industrial.project import ProjectStore


def test_project_create_get_list_owner_isolated(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("连接器检测", {"workpiece": "连接器"}, owner="alice")
    assert p.id.startswith("prj_")
    assert store.get(p.id, owner="alice").name == "连接器检测"
    with pytest.raises(KeyError):
        store.get(p.id, owner="bob")
    assert [x.id for x in store.list(owner="alice")] == [p.id]
    assert store.list(owner="bob") == []


def test_project_update_spec_deep_merge(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("工件A", {"judgement": {"ng_if": "score>=0.5"}, "cycle_time_ms": 300})
    updated = store.update_spec(p.id, {"judgement": {"min_recall": 0.95}}, owner="default")
    assert updated.spec["cycle_time_ms"] == 300
    assert updated.spec["judgement"] == {"ng_if": "score>=0.5", "min_recall": 0.95}


def test_memory_sections_append_and_replace(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("工件B")
    mem = store.read_memory(p.id)
    for section in ("项目目标", "已验证结论", "未验证推测"):
        assert f"## {section}" in mem
    store.update_memory(p.id, "已验证结论", "run_1: 阈值 0.5 召回 0.96")
    mem2 = store.read_memory(p.id)
    assert "run_1: 阈值 0.5 召回 0.96" in mem2
    store.update_memory(p.id, "未验证推测", "[未验证] 提升分辨率可能提升召回")
    mem3 = store.read_memory(p.id)
    assert "[未验证]" in mem3
    assert "run_1" in mem3
    store.update_memory(p.id, "未验证推测", "[未验证] 仅保留这条", mode="replace")
    mem4 = store.read_memory(p.id)
    assert "仅保留这条" in mem4
    assert "提升分辨率可能提升召回" not in mem4
    with pytest.raises(ValueError):
        store.update_memory(p.id, "不存在分节", "x")


def test_workspace_path_guard_and_sensitive_file(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("工件C")
    ws = store.workspace(p.id)
    (ws / "ok.txt").write_text("hello", encoding="utf-8")
    (ws / "api_key.json").write_text('{"deepseek": "secret"}', encoding="utf-8")
    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")
    assert store.read_workspace_file(p.id, "ok.txt") == "hello"
    with pytest.raises(ValueError):
        store.read_workspace_file(p.id, "../outside.txt")
    with pytest.raises(ValueError):
        store.read_workspace_file(p.id, "api_key.json")
    listed = store.list_workspace(p.id)
    by_path = {item["path"]: item for item in listed}
    assert by_path["ok.txt"]["readable"] is True
    assert by_path["api_key.json"]["readable"] is False


def test_trace_jsonl(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("工件D")
    store.trace(p.id, "solution.apply", "v2", {"k": 1})
    traces = store.list_traces(p.id)
    assert traces[-1]["type"] == "solution.apply"
    assert traces[-1]["detail"] == {"k": 1}
