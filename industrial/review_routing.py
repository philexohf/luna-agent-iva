"""Plan review calls before approval. No automatic escalation or chat history."""

from dataclasses import replace
from urllib.parse import urlsplit

import httpx
from openai import OpenAI

from ..engine.llm import LLMClient, _build_chat_request
from .util import canonical_json, stable_hash


def _summary(review):
    """Only fixed keys and aggregate counts may cross the primary-model boundary."""
    gate = review["gate"]
    candidate = gate["candidate"]
    return dict(ok=review["ok"], ng=review["ng"], fn=candidate["fn"], fp=candidate["fp"],
                max_fn=gate["limits"]["max_fn"], max_fp=gate["limits"]["max_fp"],
                compared=bool(gate.get("baseline")), fixed=len(gate.get("fixed", [])),
                introduced=len(gate.get("introduced", [])), passed=gate["status"] == "pass")


def prepare(review, llm):
    if not review.get("evidence_id"):
        return None, None
    budget = review["request_budget"]
    local = callable(getattr(llm, "delegate", None))
    gate = review["gate"]
    candidate = gate.get("candidate")
    primary = None
    local_calls = 0
    difficult = bool(gate.get("introduced") or (candidate and candidate["fn"] and candidate["fp"]))
    if not candidate or not review["ok"] or not review["ng"] or review["unique_images"] != review["ok"] + review["ng"]:
        reason = "数据不完整或有重复，先核对样本与质量证据"
    elif not review["errors"]:
        reason = "当前回归集没有误判，保留预算用于独立样本验证"
    elif not budget:
        reason = "项目自动评审请求预算为零"
    else:
        if local and budget >= 4:
            local_calls = 8 if difficult and budget >= 8 else 4
        allowed = (review["allow_primary"] and isinstance(llm, LLMClient)
                   and getattr(llm, "mode", None) != "local")
        if allowed and budget > local_calls and (not local or (difficult and local_calls == 4)):
            config = replace(llm.config, extra={})
            route = config.resolve_route()
            try:
                url = urlsplit(route.base_url)
                if (url.scheme == "https" and url.hostname and url.username is None and url.password is None
                        and not url.query and not url.fragment and len(url.netloc) + len(route.model) <= 180
                        and config.effective_api_key() and config.provider == route.id):
                    primary = replace(config, api_key=config.effective_api_key())
            except ValueError:
                pass
        if local_calls == 8:
            reason = "存在新增误判或两类错误并存，安排两轮本地互审"
        elif local_calls and primary:
            reason = "复杂案例，预算可容纳四个本地角色和一次主模型独立复核"
        elif local_calls:
            reason = "采用四个本地角色独立核对，不外发统计信息"
        elif primary:
            reason = "未配置本地评审模型，建议由主模型复核一次汇总指标"
        else:
            reason = "没有符合项目权限、模型能力和预算的推理路径，使用规则"
    plan = dict(reason=reason, local_calls=local_calls, budget=budget,
                primary_calls=int(primary is not None), local_model=getattr(llm, "local_model", "") if local_calls else "")
    if local_calls and getattr(llm, "worker_reasoning", ""):
        plan["worker_reasoning"] = llm.worker_reasoning
    if primary:
        plan.update(destination=url.netloc, model=route.model, summary=_summary(review))
    plan["id"] = stable_hash([review["evidence_id"], plan, primary.effective_base_url() if primary else None])
    return plan, primary


def primary_review(llm, config, summary, cancelled):
    """One bounded request, without provider extras, retries, redirects or tools."""
    if cancelled():
        return {"status": "cancelled"}
    messages = [
        {"role": "system", "content": "你是工业视觉质量复核员。仅依据计数指出一项风险和一个对照验证建议。"
         "fn 是漏检，fp 是误检，compared 为假时不存在版本对比。不要批准上线或推断现场根因。限120字。"},
        {"role": "user", "content": canonical_json(summary)},
    ]
    kwargs = _build_chat_request(replace(config, extra={}), messages, None)
    key = "max_completion_tokens" if "max_completion_tokens" in kwargs else "max_tokens"
    kwargs[key] = min(kwargs[key], 1024)
    parts, usage = [], None
    route = config.resolve_route()
    try:
        timeout = min(60.0, config.timeout)
        with OpenAI(api_key=config.effective_api_key(), base_url=route.base_url, max_retries=0,
                    timeout=timeout, http_client=httpx.Client(timeout=timeout, follow_redirects=False)) as client:
            with client.chat.completions.create(**kwargs) as stream:
                for chunk in stream:
                    if cancelled():
                        return {"status": "cancelled"}
                    if getattr(chunk, "usage", None):
                        usage = chunk.usage
                    if chunk.choices:
                        parts.append(chunk.choices[0].delta.content or "")
        text = "".join(parts).strip()
        return dict(status="ok", suggestion=text[:600]) if text else dict(status="empty")
    except Exception:
        return dict(status="error")
    finally:
        llm._report_usage(usage, "review", provider=route.id, model=route.model, update_last=False)
