"""沙箱绘图 render_plot 工具。"""

from __future__ import annotations

from pathlib import Path

from luna_industrial.industrial.agent import IndustrialAgent

from _fakes import FakeLLM


def _agent(tmp_path):
    ag = IndustrialAgent(llm=FakeLLM([]), data_dir=tmp_path / "data")
    p = ag.projects.create("P", owner="default")
    ag.set_current_project(p.id)
    return ag, p


def test_render_plot_generates_png_in_project(tmp_path):
    ag, p = _agent(tmp_path)
    tool = ag.tool_map["render_plot"]
    assert tool.readonly is True
    out = tool.handler({"code": "plt.figure(figsize=(4,2))\nplt.plot([1,2,3],[2,1,3])\nplt.title('flow')"})
    assert "[render] 已生成图像" in out
    assert f"/api/projects/{p.id}/files/drawings/" in out
    ws = ag.projects.workspace(p.id)
    pngs = list((ws / "drawings").glob("*.png"))
    assert len(pngs) == 1 and pngs[0].stat().st_size > 100


def test_render_plot_blocks_unsafe_code_and_requires_project(tmp_path):
    ag, _ = _agent(tmp_path)
    out = ag.tool_map["render_plot"].handler({"code": "import os\nos.system('echo hi')"})
    assert "未通过安全校验" in out
    ag.clear_current_project()
    out2 = ag.tool_map["render_plot"].handler({"code": "plt.plot([1],[1])"})
    assert "当前未打开项目" in out2 or "失败" in out2 or "错误" in out2

def test_invalid_render_override_fails_before_code(tmp_path, monkeypatch):
    from luna_industrial.industrial.render import plot_environment

    monkeypatch.setenv("LUNA_RENDER_PYTHON", str(tmp_path / "missing-python"))
    assert not plot_environment()["ok"]
    agent, _ = _agent(tmp_path)
    result = agent.tool_map["render_plot"].handler({"code": "plt.plot([1], [1])"})
    assert "doctor" in result and "LUNA_RENDER_PYTHON" in result
