"""引擎/应用层边界守卫：词表、依赖方向、公开接缝。"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "engine"
INDUSTRIAL_DIR = ROOT / "industrial"

CN_ENGINE_WORDS = (
    "工业",
    "缺陷",
    "工件",
    "产线",
    "检测方案",
    "教学",
    "学生",
    "学习",
    "学情",
    "学科",
    "测验",
    "导师",
    "学员",
)
LATIN_ENGINE_WORDS = ("quiz", "learner", "persona", "teaching")


def _py_files(directory: Path):
    return sorted(directory.rglob("*.py"))


def test_engine_dir_exists():
    assert ENGINE_DIR.is_dir()
    assert len(_py_files(ENGINE_DIR)) >= 20


def test_engine_zero_domain_vocabulary():
    offenders: list[tuple[str, int, str]] = []
    for path in _py_files(ENGINE_DIR):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for word in CN_ENGINE_WORDS:
                if word in line:
                    offenders.append((str(path.relative_to(ROOT)), line_no, word))
            low = line.lower()
            for word in LATIN_ENGINE_WORDS:
                if re.search(rf"\b{word}\b", low):
                    offenders.append((str(path.relative_to(ROOT)), line_no, word))
    assert not offenders, "engine 层出现领域词:\n" + "\n".join(
        f"  {p}:{ln} → {w}" for p, ln, w in offenders
    )


def test_engine_import_direction():
    pattern = re.compile(r"^\s*(?:from|import)\s+(?:\w+\.)*(?:industrial|teaching)\b|^\s*from\s+\.+industrial\b")
    offenders: list[tuple[str, int, str]] = []
    for path in _py_files(ENGINE_DIR):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.match(line) or re.match(r"^\s*from\s+\.\.+", line):
                offenders.append((str(path.relative_to(ROOT)), line_no, line.strip()))
    assert not offenders, "engine 反向依赖应用层:\n" + "\n".join(
        f"  {p}:{ln} → {line}" for p, ln, line in offenders
    )


def test_industrial_not_import_teaching():
    offenders: list[tuple[str, int, str]] = []
    for path in _py_files(INDUSTRIAL_DIR):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"^\s*(?:from|import)\s+(?:\w+\.)*teaching\b", line):
                offenders.append((str(path.relative_to(ROOT)), line_no, line.strip()))
    assert not offenders, "industrial 不得依赖 teaching:\n" + "\n".join(
        f"  {p}:{ln} → {line}" for p, ln, line in offenders
    )


def test_industrial_no_engine_private_reexport():
    pattern = re.compile(r"^\s*(?:from|import)\s+luna_industrial\.engine\b[^\n]*\b_[A-Za-z]\w*", re.M)
    offenders: list[str] = []
    for path in _py_files(INDUSTRIAL_DIR):
        for m in pattern.finditer(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.relative_to(ROOT)}: {m.group(0).strip()}")
    assert not offenders, "应用层不得 re-export engine 私有符号:\n" + "\n".join(offenders)
