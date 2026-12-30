from types import SimpleNamespace

import pytest

from luna_industrial.industrial import adaptive
from luna_industrial.industrial.decision import ThresholdSearch, best_trial


def test_last_candidate_cannot_override_incumbent():
    search = ThresholdSearch([(.1, "NG"), (.46, "NG"), (.31, "OK"), (.2, "OK")], .5)
    assert search.offer(.45)["status"] == "improved"
    assert search.offer(.45)["status"] == "duplicate"
    assert search.offer(.41)["status"] == "unchanged"
    assert search.offer(.3)["status"] == "regressed"
    result = search.offer(.05)
    assert result["used"] == 4 and result["stop"]
    assert result["best"] == dict(threshold=.45, fp=0, fn=1)
    assert search.offer(.44)["status"] == "stopped"


def test_risk_and_invalid_candidates_do_not_spend_budget():
    search = ThresholdSearch([(.4, "NG"), (.3, "OK")], .5, [{"threshold": .1}])
    for invalid in (True, 0, 1.1, float("nan")):
        with pytest.raises(ValueError):
            search.offer(invalid)
    assert search.offer(.1)["status"] == "risk"
    assert search.offer(.5)["used"] == 0
    assert search.offer(.4)["stop"]


def test_fixed_trials_filter_new_errors_even_if_counts_improve():
    first = dict(index=1, fixed=["a", "b"], introduced=["c"], fn=0, fp=1, changes={"x": 1})
    safe = dict(index=2, fixed=["a"], introduced=[], fn=1, fp=1, changes={"x": 2})
    alternate = dict(safe, index=3, fixed=["b", "c"], fn=0)
    assert best_trial([alternate, safe], adaptive=True) == safe
    assert best_trial([alternate, safe]) == alternate
    assert best_trial([first]) is None
    assert best_trial([first, safe, dict(safe, index=3)]) == safe


def test_adaptive_patience_preserves_best(monkeypatch):
    monkeypatch.setattr(adaptive, "diagnose", lambda *_: {"patches": [
        {"threshold": t} for t in (.4, .3, .2, .1, .05)]})
    review = dict(evidence_id="e", errors=[dict(file="a"), dict(file="b")], experiences=[])
    state = adaptive.AdaptiveSearch(8, review, {"threshold": .5}, "mobile_binary", "scope")
    params = state.base
    for errors in ({"a", "b"}, {"a"}, {"a"}, {"b"}, {"a"}):
        params = state.advance(SimpleNamespace(params=params), {}, None, errors)
    assert params is None and state.best == 1 and state.stale == 3
    assert "连续 3 组" in state.stop
