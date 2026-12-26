"""Shared label validation and unambiguous sample matching."""

from collections import Counter
from pathlib import PurePosixPath
from typing import Any


def norm_verdict(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text in ("NG", "BAD", "DEFECT", "不良", "缺陷"):
        return "NG"
    if text in ("OK", "GOOD", "PASS", "\u826f\u54c1", "\u5408\u683c"):
        return "OK"
    raise ValueError(f"Invalid verdict: {value!r}")


def sample_path(value: str) -> str:
    return PurePosixPath(value.replace("\\", "/")).as_posix()


def match_labels(results: list[dict], labels: dict[str, str]) -> dict[str, str]:
    """Only fall back to a bare filename if unique on both sides."""
    paths = [sample_path(row["file"]) for row in results]
    counts = Counter(PurePosixPath(path).name for path in paths)
    by_name = {}
    for path in labels:
        name = PurePosixPath(path).name
        by_name[name] = None if name in by_name else path

    matched = {}
    for path in paths:
        if path in labels:
            matched[path] = labels[path]
            continue
        name = PurePosixPath(path).name
        key = by_name.get(name)
        if key and counts[name] == 1 and name in (path, key):
            matched[path] = labels[key]
    return matched
