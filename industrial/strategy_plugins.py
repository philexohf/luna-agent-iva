"""Reviewed, stateless experiment extensions. Never import user-provided code."""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
import subprocess
import sys
from threading import Lock
from types import MappingProxyType

from ..engine.process_guard import apply_process_memory_limit, release_process_handle


# Only parameter names go to the worker. It cannot supply new values or candidates.
_AREA_FIRST = """
import json, sys
keys = json.load(sys.stdin)
print(json.dumps(sorted(range(len(keys)), key=lambda i: "min_area" not in keys[i])))
"""


def _permutation(keys, source):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    with subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", source],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=env, cwd=sys.prefix) as proc:
        try:
            apply_process_memory_limit(proc, 128 * 1024 * 1024)
            data, _ = proc.communicate(json.dumps(keys).encode(), timeout=5)
            if proc.returncode:
                raise ValueError("候选排序进程失败")
            order = json.loads(data)
            if (not isinstance(order, list) or any(type(i) is not int for i in order)
                    or sorted(order) != list(range(len(keys)))):
                raise ValueError("候选排序结果无效")
            return order
        except subprocess.TimeoutExpired as exc:
            raise ValueError("候选排序超时") from exc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            release_process_handle(proc)


@dataclass(frozen=True)
class Strategy:
    version: str
    requires: tuple[str, ...] = ()
    worker: str = ""

    @property
    def identity(self):
        return dict(version=self.version, requires=list(self.requires),
                    worker_hash=sha256(self.worker.encode()).hexdigest() if self.worker else None)

    def diagnose(self, diagnose, *args):
        result = diagnose(*args)
        patches = result["patches"]
        if self.worker and len(patches) > 1:
            try:
                order = _permutation([sorted(p) for p in patches], self.worker)
            except Exception:  # noqa: BLE001 - 排序插件失败时回退默认诊断顺序
                return result
            return {**result, "patches": [patches[i] for i in order]}
        return result


DEFAULT = Strategy("diagnosis@1")
AREA = Strategy("area-first@1", (DEFAULT.version,), _AREA_FIRST)
_CATALOG = MappingProxyType({s.version: s for s in (DEFAULT, AREA)})


class StrategyPlugins:
    """Host-only activation. Each queued job retains its own immutable snapshot."""

    def __init__(self):
        self._lock = Lock()
        self._active = DEFAULT
        self._previous = None
        configured = os.environ.get("LUNA_EXPERIMENT_STRATEGY", "").strip()
        if configured:
            self.activate(configured, expected=DEFAULT.version)

    def snapshot(self):
        with self._lock:
            return self._active

    def activate(self, version, *, expected):
        selected = _CATALOG.get(version)
        if not selected or any(dep not in _CATALOG for dep in selected.requires):
            raise ValueError("未审核的策略版本或缺少依赖")
        with self._lock:
            if expected != self._active.version:
                raise ValueError("策略版本已变化")
            if selected != self._active:
                self._previous, self._active = self._active, selected

    def rollback(self, *, expected):
        with self._lock:
            if self._previous is None or self._active.version != expected:
                raise ValueError("策略无法回滚")
            self._active, self._previous = self._previous, None

    def unload(self, *, expected):
        self.activate(DEFAULT.version, expected=expected)
