"""测试引导与危险子进程保险丝。"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _bootstrap import ensure_package_importable

ensure_package_importable(PROJECT_ROOT)

_DANGEROUS_CMD = re.compile(
    r"(?i)"
    r"\b(?:shutdown|logoff|reboot|poweroff|diskpart|bcdedit|vssadmin|wbadmin|cipher)\b"
    r"|\bformat\b"
    r"|\breg\s+delete\b"
    r"|\brm\s+-[a-z]*[rf][a-z]*\s+/"
    r"|\bdel\s+/s\b"
    r"|\btaskkill\b"
)


@pytest.fixture(autouse=True, scope="session")
def _forbid_dangerous_subprocess():
    real_popen = subprocess.Popen

    def guarded(args, *a, **kw):
        text = args if isinstance(args, str) else " ".join(str(x) for x in args)
        if _DANGEROUS_CMD.search(text):
            raise RuntimeError(f"危险命令被测试保险丝拦截: {text!r}")
        return real_popen(args, *a, **kw)

    subprocess.Popen = guarded
    try:
        yield
    finally:
        subprocess.Popen = real_popen
