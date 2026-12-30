import json
import sys

import pytest
from PIL import Image

from benchmarks.__main__ import main, run_case
from benchmarks.samples import CASES


def test_offline_suite(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["benchmarks", "--output", str(output)])
    main()
    rows = {r["case"]: r for r in json.loads(output.read_text("utf-8"))["cases"]}
    assert rows.keys() == CASES.keys()
    for name, row in rows.items():
        assert len(set(row["review"]["roles"])) == 4
        assert row["drift"]["shared"] == 0 and row["drift"]["test_sampled"] == 4
        assert 0 <= row["drift"]["gray_tv"] <= 1
        assert row["review"]["gate"] == row["tune"]["before"]["gate"]
        assert row["test"]["regressed"] == (name == "shift")
        if name in ("clean", "only_ok"):
            assert not row["workflow"]["trials"]
        elif name != "blur":
            assert row["workflow"]["experience_replay"] == {
                "same_set": True, "candidate_count": 1, "reproduced": True, "verified_outcome": "improved",
            }
        assert row["tune"]["after"]["gate"] == ("fail" if name in ("only_ok", "blur") else "pass")
    assert {name: row["review"]["strategy"][0]["code"] for name, row in rows.items()} == {
        "clean": "validate", "glare": "highlight", "shift": "highlight", "blur": "soft",
        "overexposed": "bright", "underexposed": "dark", "only_ok": "labels",
        "faint_defect": "trial", "imbalanced": "trial",
    }
    assert len(rows["only_ok"]["review"]["strategy"]) == 1
    assert rows["glare"]["test"]["delta_fp"] == -1
    assert rows["faint_defect"]["test"]["delta_fn"] == -1
    assert rows["blur"]["test"]["after"]["fn"] == 1
    assert rows["glare"]["review"]["imaging"][0]["highlight"]["bbox"] == [12, 16, 12, 16]
    assert all(any("模糊" in h for h in item["hints"]) for item in rows["blur"]["review"]["imaging"])
    assert rows["overexposed"]["review"]["imaging"][0]["bright_fraction"] >= .6
    assert rows["underexposed"]["review"]["imaging"][0]["dark_fraction"] >= .6
    assert rows["clean"]["review"]["imaging"] == []
    assert rows["imbalanced"]["tune"]["ng"] == 8
    assert rows["only_ok"]["review"]["decision"].startswith("补齐 OK")
    shift = rows["shift"]
    assert shift["test"]["delta_fp"] == -1 and shift["test"]["delta_fn"] == 1
    assert shift["workflow"] == rows["glare"]["workflow"]
    assert shift == run_case("shift")
    assert shift["rollback"] == {"version": 3, "reproduced": True}
    assert rows["clean"]["rollback"] is None
    assert rows["clean"]["cost"] == dict(runs=2, images=8, model_requests=0)


def test_adaptive_benchmark_is_reproducible_and_bounded():
    row = run_case("faint_defect", adaptive_budget=4)
    assert row == run_case("faint_defect", adaptive_budget=4)
    assert row["workflow"]["adaptive"]["used"] == 1
    assert row["test"]["after"]["fn"] == 0
    assert run_case("only_ok", adaptive_budget=4)["workflow"]["adaptive"] is None


def manifest(tmp_path):
    rows = []
    for i, level in enumerate((120, 45, 130, 48)):
        filename = f"private-{i}.png"
        Image.new("L", (32, 32), level).save(tmp_path / filename)
        rows.append(dict(file=filename, group=f"batch-{i}", split="tune" if i < 2 else "test",
                         label="NG" if i % 2 else "OK"))
    return rows


def test_external_samples_are_isolated(tmp_path):
    rows = manifest(tmp_path)
    path = tmp_path / "samples.json"
    path.write_text(json.dumps({"samples": rows}), encoding="utf8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    row = run_case("external", path)
    assert row["test"]["delta_fn"] == -1
    assert not any(token in json.dumps(row) for token in ("private-", "batch-", tmp_path.name))
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize(("patch", "reason"), [
    ({"group": "batch-0"}, "跨组"),
    ({"file": "private-0.png"}, "重复图片"),
    ({"file": "../private.png"}, "越出"),
    ({"label": "NG"}, "独立测试集"),
    ({"label": "unknown"}, "OK/NG"),
])
def test_bad_manifest(tmp_path, patch, reason):
    rows = manifest(tmp_path)
    rows[2].update(patch)
    path = tmp_path / "samples.json"
    path.write_text(json.dumps({"samples": rows}), encoding="utf8")
    with pytest.raises(ValueError, match=reason):
        run_case("external", path)


def test_strategy_report_comparison(tmp_path, monkeypatch):
    from copy import deepcopy
    from benchmarks.regression import compare

    baseline = tmp_path / "baseline.json"
    argv = ["benchmarks", "--case", "clean"]
    monkeypatch.setattr(sys, "argv", argv + ["--output", str(baseline)])
    main()
    old = json.loads(baseline.read_text(encoding="utf8"))
    assert old["schema"] == 7 and old["elapsed_ms"]["clean"] > 0
    new = deepcopy(old)
    old["elapsed_ms"]["clean"] = 100
    new["elapsed_ms"]["clean"] = 110
    assert compare(old, new, max_slowdown_pct=10)["passed"]
    new["cases"][0]["cost"]["images"] += 1
    new["cases"][0]["test"]["after"]["fn"] += 1
    new["cases"][0]["tune"]["after"]["gate"] = "fail"
    check = compare(old, new, max_extra_images=0, max_slowdown_pct=5)
    assert check["cases"][0]["failures"] == ["fn", "gate", "latency", "cost"]
    new["cases"][0]["dataset_hash"] = "different"
    with pytest.raises(ValueError, match="不能比较"):
        compare(old, new)
    old["elapsed_ms"]["clean"] = .001
    baseline.write_text(json.dumps(old), encoding="utf8")
    output = tmp_path / "checked.json"
    monkeypatch.setattr(sys, "argv", argv + ["--compare", str(baseline), "--max-slowdown-pct", "0",
                                            "--output", str(output)])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 1
    assert not json.loads(output.read_text(encoding="utf8"))["comparison"]["passed"]
