"""源码布局下的包引导：项目根即包根。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def ensure_package_importable(root: str | Path | None = None) -> Path:
    try:
        import luna_industrial  # noqa: F401

        return Path(root) if root else Path(__file__).resolve().parent
    except ModuleNotFoundError:
        pass

    project_root = Path(root).resolve() if root else Path(__file__).resolve().parent
    init = project_root / "__init__.py"
    if not init.is_file():
        raise RuntimeError(f"无法自举 luna_industrial：{init} 不存在")

    spec = importlib.util.spec_from_file_location(
        "luna_industrial",
        init,
        submodule_search_locations=[str(project_root)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法为 {init} 创建 luna_industrial 模块")

    module = importlib.util.module_from_spec(spec)
    sys.modules["luna_industrial"] = module
    spec.loader.exec_module(module)

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return project_root
