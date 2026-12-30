import base64
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from _fakes import FakeLLM
from luna_industrial.industrial.agent import IndustrialAgent
from luna_industrial.industrial.compressor import IndustrialCompressor
from luna_industrial.industrial.context_memory import INLINE_LIMIT


def make_agent(root, *script):
    llm = FakeLLM(list(script))
    llm.config = SimpleNamespace(effective_model=lambda: "deepseek-v4.1",
                                 resolve_route=lambda: SimpleNamespace(model="deepseek-v4.1", context_tokens=64000))
    agent = IndustrialAgent(llm=llm, data_dir=root)
    agent.set_current_project(agent.projects.create("demo").id)
    return agent


def spill(agent):
    result = json.dumps({"run_id": "run_ab12", "rows": "测" * 25000}, ensure_ascii=False)
    agent.tool_map["vision_models"].handler = lambda _: result
    agent.llm.script = [{"tool_calls": [{"name": "vision_models", "args": {}}]}, "done"]
    agent.chat("查看检测模型")
    preview = next(m["content"] for m in agent.messages if m["role"] == "tool")
    assert len(preview) < 3000 and len(result) > INLINE_LIMIT
    assert json.loads(preview)["run_id"] == "run_ab12"
    assert "result_read" in {t["function"]["name"] for t in agent.llm.calls[-1]["tools"]}
    return json.loads(preview)["_luna_result"], result


def test_spill_restart_paging_pruning_and_index(tmp_path):
    a = make_agent(tmp_path)
    ref, full = spill(a)
    b = IndustrialAgent(llm=FakeLLM(), data_dir=tmp_path, current_project_id=a.current_project_id)
    b.messages.extend([{"role": "user", "content": "next"}, {"role": "user", "content": "now"}])
    original = deepcopy(b.messages)
    assert b._prune_tool_outputs() > 0
    reduced = next(m["content"] for m in b._outbound_messages() if m["role"] == "tool")
    assert ref in reduced and "run_ab12" in reduced and len(reduced) < 200
    b._compaction_boundary = len(b.messages) - 1
    assert ref in b._outbound_messages()[0]["content"]
    offset, text = 0, ""
    while offset is not None:
        page = json.loads(b._execute_tool("result_read", {"result_id": ref, "offset": offset}))
        text += page["text"]
        offset = page["next_offset"]
    assert text == full and original == b.messages


def test_spill_scope_corruption_and_missing_file(tmp_path):
    a = make_agent(tmp_path)
    ref, _ = spill(a)
    args = {"result_id": ref}
    path = a.context_memory._path(a.current_project_id, ref)
    for invalid in ({"offset": -1}, {"limit": 4001}, {"result_id": "../other"}, {"limit": True}):
        with pytest.raises(ValueError):
            a.context_memory.read({**args, **invalid})
    history = deepcopy(a.messages)
    a.replace_history([])
    with pytest.raises(ValueError):
        a.context_memory.read(args)
    a.replace_history(history)
    a._denied_tools = frozenset({"vision_models"})
    with pytest.raises(ValueError):
        a.context_memory.read(args)
    a._denied_tools = frozenset()
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        a.context_memory.read(args)
    path.unlink()
    with pytest.raises(ValueError):
        a.context_memory.read(args)
    a.set_current_project(a.projects.create("other").id)
    a.replace_history(history)
    with pytest.raises(ValueError):
        a.context_memory.read(args)


def test_spill_write_failure_preserves_original(tmp_path, monkeypatch):
    a = make_agent(tmp_path)
    result = "x" * (INLINE_LIMIT + 1)
    def fail(*args):
        raise OSError("unavailable")
    monkeypatch.setattr("luna_industrial.industrial.context_memory.publish_once", fail)
    assert a._history_result("vision_models", {}, "success", result) == result


def pictures(messages):
    return [p["image_url"]["url"] for m in messages if isinstance(m.get("content"), list)
            for p in m["content"] if p.get("type") == "image_url"]


def add_images(a):
    refs = []
    for i in range(7):
        url = f"/api/projects/{a.current_project_id}/uploads/{i:012x}/raw"
        refs.append(url)
        a.messages.append({"role": "user", "content": a._build_user_content(
            "误检复核" if not i else "普通图片", [url])})
    return refs


def test_priority_duplicate_and_recall_after_compression(tmp_path, monkeypatch):
    a = make_agent(tmp_path)
    refs = add_images(a)
    assert pictures(a._outbound_messages(resolve_images=False)) == [refs[0], *refs[3:]]
    a.messages.insert(-1, deepcopy(a.messages[0]))
    before = deepcopy(a.messages)
    assert pictures(a._outbound_messages(resolve_images=False)) == [refs[3], refs[4], refs[5], refs[0], refs[6]]
    a._compaction_boundary = len(a.messages) - 1
    assert "000000000001" in a._outbound_messages(resolve_images=False)[0]["content"]
    monkeypatch.setattr(a, "_resolve_image_url", lambda s: s)
    assert "已选中" in a._execute_tool("image_recall", {"file_id": "000000000001"})
    assert pictures(a._outbound_messages()) == [refs[-1], refs[1]]
    assert before == a.messages
    a._on_turn_end()
    assert pictures(a._outbound_messages()) == [refs[-1]]
    assert "参数错误" in a._execute_tool("image_recall", {"file_id": "ffffffffffff"})


def test_image_limit_retries_once_and_keeps_current_image(tmp_path, monkeypatch):
    def reject(_):
        raise ValueError("too many images")
    a = make_agent(tmp_path, reject, "ok")
    refs = add_images(a)
    monkeypatch.setattr(a, "_resolve_image_url", lambda s: s)
    a._trim_history()
    assert a._stream_turn_recover(lambda _: None)[1] == "ok"
    assert len(pictures(a.llm.calls[0]["messages"])) == 5
    assert pictures(a.llm.calls[1]["messages"]) == [refs[-1]]
    assert pictures(a.messages) == refs


def test_image_retry_falls_back_to_prune_when_context_still_overflow(tmp_path, monkeypatch):
    def reject(messages):
        raise ValueError("too many images")

    def overflow(messages):
        raise ValueError("maximum context length exceeded")

    a = make_agent(tmp_path, reject, overflow, "ok")
    add_images(a)
    a.messages.insert(0, {"role": "tool", "tool_call_id": "old", "content": "x" * 5000})
    monkeypatch.setattr(a, "_resolve_image_url", lambda s: s)
    a._trim_history()
    assert a._stream_turn_recover(lambda _: None)[1] == "ok"
    assert a._omit_history_images is True
    assert len(a.llm.calls) >= 3


def test_recalled_images_clear_when_turn_aborts(tmp_path, monkeypatch):
    def fail(messages):
        raise ValueError("upstream failure")

    a = make_agent(tmp_path, fail)
    add_images(a)
    monkeypatch.setattr(a, "_resolve_image_url", lambda s: s)
    a.context_memory.recall({"file_id": "000000000001"})
    assert a.context_memory.recalled
    with pytest.raises(ValueError):
        a.chat("继续")
    assert not a.context_memory.recalled


def test_summary_and_size_estimation_do_not_load_image_bytes(tmp_path, monkeypatch):
    a = make_agent(tmp_path)
    add_images(a)
    monkeypatch.setattr(a, "_resolve_image_url", lambda _: pytest.fail("unexpected resolution"))
    a._trim_history()
    data = "data:image/png;base64," + base64.b64encode(b"private-bytes").decode()
    supplied = []
    IndustrialCompressor(chat_fn=lambda msgs: supplied.extend(msgs)).summarize([
        {"role": "user", "content": a._build_user_content("请检查", [data])},
        {"role": "assistant", "reasoning_content": "private-thinking", "content": "ok"}])
    text = supplied[-1]["content"]
    assert "请检查" in text and data not in text and "private-thinking" not in text


def test_long_single_turn_retains_question_recent_page_and_reference(tmp_path):
    a = make_agent(tmp_path)
    ref, full = spill(a)
    a.max_history_chars = 1800
    a.messages.pop()  # Continue the same tool loop.
    a.messages.extend([
        {"role": "assistant", "content": "", "tool_calls": [{"id": "read1", "type": "function",
         "function": {"name": "result_read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "read1", "content": full[5000:6100]},
    ])
    a._trim_history()
    sent = a._outbound_messages()
    assert sent[0]["role"] == "user" and sent[-1]["content"] == full[5000:6100]
    assert ref in sent[2]["content"] and len(sent[2]["content"]) < 200
    assert len(a.messages[2]["content"]) > 1500


def test_real_attachment_recall_and_project_isolation(tmp_path):
    a = make_agent(tmp_path)
    refs = add_images(a)
    fid = "000000000001"
    directory = a.projects.workspace(a.current_project_id).parent / "uploads"
    directory.mkdir(exist_ok=True)
    path = directory / (fid + "_original.png")
    path.write_bytes(bytes.fromhex("89504e470d0a1a0a") + b"demo")
    a._compaction_boundary = 6
    a.context_memory.recall({"file_id": fid})
    assert pictures(a._outbound_messages())[0].startswith("data:image/png;base64,")
    path.unlink()
    assert not pictures(a._outbound_messages())
    with pytest.raises(ValueError):
        a.context_memory.recall({"file_id": fid})
    a.set_current_project(a.projects.create("another").id)
    assert not a.context_memory.recalled and a._resolve_image_url(refs[1]) is None
