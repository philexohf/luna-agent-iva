"""CLI 入口：chat / serve / projects / doctor。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .project import ProjectStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="luna-industrial", description="露娜工业智能体 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="终端对话")
    chat.add_argument("--message", required=True)
    chat.add_argument("--data-dir", default="data")
    chat.add_argument("--user-id", default="default")
    chat.add_argument("--project-id", default="")
    chat.add_argument("--model", default=None)
    chat.add_argument("--provider", default="deepseek")
    chat.add_argument("--base-url", default=None)
    chat.add_argument("--api-key-file", default="")
    chat.add_argument("--confirm", choices=["interactive", "auto", "deny"], default="deny")
    chat.add_argument("--chain", default="")
    chat.add_argument("--max-turns", type=int, default=12)

    serve = sub.add_parser("serve", help="启动 Web 服务")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--data-dir", default="data")
    serve.add_argument("--user-id", default="default")
    serve.add_argument("--model", default=None)
    serve.add_argument("--provider", default="deepseek")
    serve.add_argument("--base-url", default=None)
    serve.add_argument("--api-key-file", default="")
    serve.add_argument("--confirm", choices=["interactive", "auto", "deny"], help=argparse.SUPPRESS)

    projects = sub.add_parser("projects", help="列出/创建项目")
    projects.add_argument("--data-dir", default="data")
    projects.add_argument("--user-id", default="default")
    projects.add_argument("--create", default="")
    projects.add_argument("--spec", default="")

    doctor = sub.add_parser("doctor", help="环境自检")
    doctor.add_argument("--data-dir", default="data")

    return parser


def _confirm_from_mode(mode: str):
    from .chat import auto_confirm, deny_confirm

    if mode == "auto":
        return auto_confirm
    if mode == "deny":
        return deny_confirm
    from .chat import build_interactive_confirm

    return build_interactive_confirm()


def cmd_chat(args: argparse.Namespace) -> int:
    from .chat import build_interactive_ask, build_session

    session = build_session(
        data_dir=args.data_dir,
        user_id=args.user_id,
        confirm=_confirm_from_mode(args.confirm),
        api_key_file=args.api_key_file or None,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        max_turns=args.max_turns,
        chain=args.chain or None,
        current_project_id=args.project_id or None,
        ask_callback=build_interactive_ask() if args.confirm == "interactive" else None,
    )
    answer = session.agent.chat(args.message, on_stream=lambda text: print(text, end="", flush=True))
    if not answer:
        print("")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import build_app

    if args.confirm is not None:
        print("serve 忽略 --confirm，工具审批由 Web 工作台处理。", file=sys.stderr)
    app = build_app(
        data_dir=args.data_dir,
        user_id=args.user_id,
        api_key_file=args.api_key_file or None,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_projects(args: argparse.Namespace) -> int:
    store = ProjectStore(args.data_dir)
    if args.create:
        spec = json.loads(args.spec) if args.spec else {}
        project = store.create(args.create, spec, owner=args.user_id)
        print(json.dumps(project.to_dict(), ensure_ascii=False, indent=2))
        return 0
    items = [p.to_dict() for p in store.list(owner=args.user_id)]
    print(json.dumps({"projects": items}, ensure_ascii=False, indent=2))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    import importlib.util
    import platform

    from .render import plot_environment

    checks = {
        "render": plot_environment(),
        "python": platform.python_version(),
        "yaml": importlib.util.find_spec("yaml") is not None,
        "openai": importlib.util.find_spec("openai") is not None,
        "fastapi": importlib.util.find_spec("fastapi") is not None,
        "PIL": importlib.util.find_spec("PIL") is not None,
        "numpy": importlib.util.find_spec("numpy") is not None,
        "mcp": importlib.util.find_spec("mcp") is not None,
        "data_dir_exists": Path(args.data_dir).exists(),
    }
    print(json.dumps(checks, ensure_ascii=True, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"chat", "serve"}:
        try:
            return cmd_chat(args) if args.command == "chat" else cmd_serve(args)
        except ModuleNotFoundError as exc:
            if exc.name not in {"openai", "httpx", "uvicorn", "fastapi", "psutil", "pydantic", "multipart"}:
                raise
            parser.error(f'缺少依赖 {exc.name}，请在当前环境安装 luna_industrial[engine] 或执行 pip install -r requirements.txt')
    if args.command == "projects":
        return cmd_projects(args)
    if args.command == "doctor":
        return cmd_doctor(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
