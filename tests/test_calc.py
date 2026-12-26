"""只读计算工具：math_calc（sympy）与 run_python_code（AST 沙箱）。"""

from __future__ import annotations

import json

from luna_industrial.industrial.agent import IndustrialAgent

from _fakes import FakeLLM


def _agent(tmp_path):
    return IndustrialAgent(llm=FakeLLM([]), data_dir=tmp_path / "data")


def test_math_calc_exact_and_python_calc_sandbox(tmp_path):
    ag = _agent(tmp_path)
    assert "math_calc" in ag.tool_map and "run_python_code" in ag.tool_map
    assert ag.tool_map["math_calc"].readonly is True
    assert ag.tool_map["run_python_code"].readonly is True

    calc = json.loads(ag.tool_map["math_calc"].handler({"expression": "2**10"}))
    assert calc.get("ok") is True
    assert "1024" in json.dumps(calc, ensure_ascii=False)

    run = json.loads(ag.tool_map["run_python_code"].handler({"code": "print(2**10)"}))
    assert run["ok"] is True and "1024" in run["output"]

    blocked = json.loads(ag.tool_map["run_python_code"].handler({"code": "import os\nprint(os.getcwd())"}))
    assert blocked["ok"] is False and "禁止" in blocked["output"]
