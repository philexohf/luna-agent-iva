"""方案版本、diff、回滚、制品与状态机。"""

from __future__ import annotations

import pytest

# Spawned Windows workers import this module without pytest's conftest.
from _bootstrap import ensure_package_importable

ensure_package_importable()

from luna_industrial.industrial.project import ProjectStore
from luna_industrial.industrial.solution import SolutionStore


def _ctx(tmp_path):
    projects = ProjectStore(tmp_path)
    p = projects.create("P", owner="alice")
    solutions = SolutionStore(projects)
    return projects, solutions, p


def test_solution_versions_apply_diff_rollback(tmp_path):
    _, solutions, p = _ctx(tmp_path)
    sol = solutions.create(p.id, "方案A", {"model": {"id": "m1"}, "params": {"score_threshold": 0.5}}, user_id="alice")
    assert sol.version == 1 and sol.status == "draft"
    v1 = solutions.get_version(sol.id, 1, user_id="alice")
    assert v1.spec_hash
    v2 = solutions.apply(sol.id, {"params": {"score_threshold": 0.6}}, reason="调阈值", user_id="alice")
    assert v2.version == 2
    assert v2.spec["params"]["score_threshold"] == 0.6
    assert v2.spec["model"]["id"] == "m1"
    changes = solutions.diff(sol.id, 1, 2, user_id="alice")
    assert any(c["path"] == "params.score_threshold" and c["old"] == 0.5 and c["new"] == 0.6 for c in changes)
    v3 = solutions.rollback(sol.id, 1, user_id="alice")
    assert v3.version == 3
    assert v3.spec == v1.spec
    assert [v.version for v in solutions.list_versions(sol.id, user_id="alice")] == [1, 2, 3]
    assert solutions.get(sol.id, user_id="alice").version == 3


def test_solution_owner_isolation(tmp_path):
    _, solutions, p = _ctx(tmp_path)
    sol = solutions.create(p.id, "方案A", {}, user_id="alice")
    with pytest.raises(KeyError):
        solutions.get(sol.id, user_id="bob")
    with pytest.raises(KeyError):
        solutions.list(p.id, user_id="bob")


def test_solution_status_rules(tmp_path):
    _, solutions, p = _ctx(tmp_path)
    sol = solutions.create(p.id, "方案A", {}, user_id="alice")
    assert solutions.set_status(sol.id, "previewing", user_id="alice").status == "previewing"
    assert solutions.set_status(sol.id, "exported", user_id="alice").status == "exported"
    applied = solutions.apply(sol.id, {"params": {"x": 1}}, user_id="alice")
    assert applied.version == 2
    assert solutions.get(sol.id, user_id="alice").status == "draft"
    solutions.set_status(sol.id, "archived", user_id="alice")
    with pytest.raises(ValueError):
        solutions.set_status(sol.id, "exported", user_id="alice")
    solutions.set_status(sol.id, "draft", user_id="alice")


def test_artifact_record_hash_and_boundary(tmp_path):
    projects, solutions, p = _ctx(tmp_path)
    sol = solutions.create(p.id, "方案A", {"model": {"id": "builtin-anomaly-v1"}}, user_id="alice")
    sdir = solutions.solution_dir(sol.id, user_id="alice")
    target = sdir / "artifacts" / "v1" / "out.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("print('ok')\n", encoding="utf-8")
    art = solutions.record_artifact(sol.id, 1, "script", str(target), user_id="alice")
    assert art.kind == "script"
    assert len(art.sha256) == 64
    assert solutions.list_artifacts(sol.id, user_id="alice")[0].id == art.id
    outside = tmp_path / "outside.py"
    outside.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        solutions.record_artifact(sol.id, 1, "script", str(outside), user_id="alice")
    with pytest.raises(ValueError):
        solutions.record_artifact(sol.id, 1, "unknown", str(target), user_id="alice")


def _race_edit(root, sid, key, ready, start, results):
    from luna_industrial.industrial.util import WriteConflict

    store = SolutionStore(ProjectStore(root))
    ready.put(key)
    assert start.wait(15)
    try:
        results.put(store.apply(sid, {key: True}, user_id="alice", expected_version=1).version)
    except WriteConflict:
        results.put("conflict")


def test_version_compare_and_write_across_processes(tmp_path):
    import multiprocessing

    _, store, p = _ctx(tmp_path)
    sol = store.create(p.id, "shared", user_id="alice")
    ctx = multiprocessing.get_context("spawn")
    ready, start, results = ctx.Queue(), ctx.Event(), ctx.Queue()
    workers = [ctx.Process(target=_race_edit, args=(tmp_path, sol.id, key, ready, start, results))
               for key in ("a", "b")]
    for worker in workers:
        worker.start()
    try:
        assert {ready.get(timeout=15), ready.get(timeout=15)} == {"a", "b"}
        start.set()
        assert {results.get(timeout=15), results.get(timeout=15)} == {2, "conflict"}
    finally:
        start.set()
        for worker in workers:
            worker.join(15)
    assert all(w.exitcode == 0 for w in workers)
    assert [v.version for v in store.list_versions(sol.id, user_id="alice")] == [1, 2]
    assert store.get_version(sol.id, 2, user_id="alice").spec in ({"a": True}, {"b": True})
    with pytest.raises(ValueError, match="已变更"):
        store.set_status(sol.id, "exported", user_id="alice", expected_version=1)
    assert store.get(sol.id, user_id="alice").status == "draft"
