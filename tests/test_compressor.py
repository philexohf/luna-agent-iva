"""压缩器：分节、未验证标注、降级。"""

from __future__ import annotations

from luna_industrial.industrial.compressor import IndustrialCompressor

from _fakes import FakeLLM


def test_compressor_llm_keeps_required_sections():
    comp = IndustrialCompressor(FakeLLM())
    out = comp.summarize("用户: 试跑\n助手: 阈值 0.5 召回 0.96", prior_summary="")
    assert "已验证事实" in out
    assert "未验证推测" in out
    assert "[未验证]" in out


def test_compressor_fallback_sections():
    comp = IndustrialCompressor(None)
    out = comp.summarize("很长的一段对话内容")
    for section in ("项目目标", "当前方案", "已验证事实", "未验证推测", "失败尝试与原因", "未决项"):
        assert section in out
    assert "[未验证]" in out
