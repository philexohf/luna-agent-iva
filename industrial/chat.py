"""装配层：LLM + 工业 Agent + 流程/密钥读取。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..engine.llm import LLMClient, LLMConfig
from ..engine.edge import configured_client
from .agent import IndustrialAgent

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_KEY_FILE = PROJECT_ROOT / "api_key.json"

MAX_HISTORY_CHARS = 400_000
COMPRESSION_KEEP_RECENT = 6


def load_api_key(key_file: str | Path | None = None, *, required: bool = False) -> str:
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_key
    candidates = [Path(key_file)] if key_file else [LOCAL_KEY_FILE]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            key = data.get("deepseek") or (data.get("keys") or {}).get("deepseek") or ""
            if isinstance(key, str) and key.strip():
                return key.strip()
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
    if required:
        raise RuntimeError(
            "缺少 DeepSeek API Key：请在环境变量 DEEPSEEK_API_KEY 或 api_key.json 中配置。"
        )
    return ""


def make_llm(
    *,
    provider: str = "deepseek",
    model: str | None = None,
    base_url: str | None = None,
    api_key_file: str | Path | None = None,
    api_key: str | None = None,
    required_key: bool = False,
) -> LLMClient:
    key = api_key
    if key is None and provider == "deepseek" and os.getenv("LUNA_EDGE_MODE", "").strip().lower() != "local":
        key = load_api_key(api_key_file, required=required_key)
    return configured_client(LLMConfig(provider=provider, model=model, base_url=base_url, api_key=key))


def auto_confirm(_name: str, _args: dict[str, Any]) -> bool:
    return True


def deny_confirm(_name: str, _args: dict[str, Any]) -> bool:
    return False


def build_interactive_confirm():
    def confirm(name: str, args: dict[str, Any]) -> bool:
        try:
            answer = input(f"确认执行 {name}? 参数: {json.dumps(args, ensure_ascii=False)[:300]} [y/N] ")
        except EOFError:
            return False
        return answer.strip().lower() in ("y", "yes", "是")

    return confirm


def build_interactive_ask():
    def ask(question: str, options: list[str] | None = None, _multi: bool = False, _allow_skip: bool = True) -> dict[str, Any]:
        opts = list(options or [])
        suffix = f"（可选: {' / '.join(opts)}）" if opts else ""
        try:
            answer = input(f"{question}{suffix}\n> ")
        except EOFError:
            answer = ""
        return {"answer": answer.strip(), "skipped": not bool(answer.strip())}

    return ask


@dataclass
class ChatSession:
    agent: IndustrialAgent
    llm: Any


def build_session(
    *,
    data_dir: str | Path = "data",
    user_id: str = "default",
    confirm: Callable[[str, dict[str, Any]], bool] | None = None,
    api_key_file: str | Path | None = None,
    provider: str = "deepseek",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    max_turns: int = 12,
    chain: str | Path | None = None,
    llm: Any = None,
    current_project_id: str | None = None,
    max_history_chars: int | None = MAX_HISTORY_CHARS,
    compression_enabled: bool = True,
    compression_keep_recent: int = COMPRESSION_KEEP_RECENT,
    mcp_manager=None,
    vision_runner=None,
    job_manager=None,
    acquisition_service=None,
    trigger_service=None,
    knowledge_service=None,
    feedback_store=None,
    diagnostics_service=None,
    deployment_service=None,
    ask_callback=None,
    phase: str = "execute",
    log_enabled: bool = False,
) -> ChatSession:
    llm_client = llm or make_llm(
        provider=provider, model=model, base_url=base_url, api_key=api_key, api_key_file=api_key_file
    )
    agent = IndustrialAgent(
        llm=llm_client,
        data_dir=data_dir,
        user_id=user_id,
        confirm=confirm,
        current_project_id=current_project_id,
        max_turns=max_turns,
        max_history_chars=max_history_chars or MAX_HISTORY_CHARS,
        compression_enabled=compression_enabled,
        compression_keep_recent=compression_keep_recent,
        mcp_manager=mcp_manager,
        vision_runner=vision_runner,
        job_manager=job_manager,
        acquisition_service=acquisition_service,
        trigger_service=trigger_service,
        knowledge_service=knowledge_service,
        feedback_store=feedback_store,
        diagnostics_service=diagnostics_service,
        deployment_service=deployment_service,
        ask_callback=ask_callback,
        phase=phase,
        log_enabled=log_enabled,
        tools_enabled=not getattr(llm_client, "text_only", False),
    )
    if chain:
        agent.set_chain_yaml(chain)
    return ChatSession(agent=agent, llm=llm_client)
