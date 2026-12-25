#!/usr/bin/env python
"""服务端入口 shim：等价于 python -m luna_industrial.industrial.server。"""

from __future__ import annotations

import sys
from pathlib import Path

from _bootstrap import ensure_package_importable

ensure_package_importable(Path(__file__).resolve().parent)

from luna_industrial.industrial.server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
