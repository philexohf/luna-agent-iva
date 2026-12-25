#!/usr/bin/env python
"""CLI 入口：未安装时通过源码布局引导。"""

from __future__ import annotations

import sys
from pathlib import Path

from _bootstrap import ensure_package_importable

ensure_package_importable(Path(__file__).resolve().parent)

from luna_industrial.industrial.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
