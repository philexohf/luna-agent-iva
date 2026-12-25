"""执行记录状态流转与归属隔离。"""

from __future__ import annotations

import pytest

from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.runs import RunStore


def test_run_lifecycle_and_list(tmp_path):
    projects = ProjectStore(tmp_path)
    p = projects.create("P")
    runs = RunStore(projects)
    rid = runs.create_pending(p.id, {"model_id": "m", "params": {"a": 1}})
    rec = runs.get(rid)
    assert rec.status == "queued"
    runs.set_running(p.id, rid)
    finished = runs.finish(p.id, rid, [{"file": "a.png", "verdict": "OK"}], {"total": 1})
    assert finished.status == "succeeded"
    assert finished.finished_at
    assert runs.list(p.id)[0].id == rid
    with pytest.raises(ValueError):
        runs.finish(p.id, rid, [], {})
    with pytest.raises(ValueError):
        runs.fail(p.id, rid, "late")


def test_run_fail_cancel_and_isolation(tmp_path):
    projects = ProjectStore(tmp_path)
    p = projects.create("P", owner="alice")
    runs = RunStore(projects)
    r1 = runs.create_pending(p.id, {}, user_id="alice")
    failed = runs.fail(p.id, r1, "boom", user_id="alice")
    assert failed.status == "failed" and failed.error == "boom"
    r2 = runs.create_pending(p.id, {}, user_id="alice")
    cancelled = runs.fail(p.id, r2, "用户取消", status="cancelled", user_id="alice")
    assert cancelled.status == "cancelled"
    with pytest.raises(KeyError):
        runs.get(r1, user_id="bob")
    with pytest.raises(KeyError):
        runs.list(p.id, user_id="bob")
