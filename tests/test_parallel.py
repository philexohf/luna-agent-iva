import threading

import pytest

from luna_industrial.engine.parallel import analyze_snapshot


def test_order_and_isolation():
    second = threading.Event()
    source = {"items": []}

    def first(data, stopped):
        data["items"].append(1)
        assert second.wait(2)
        return data["items"]

    def other(data, stopped):
        second.set()
        return data["items"]

    rows = analyze_snapshot([("first", first), ("second", other)], source, lambda: False)
    assert rows == [("first", "ok", [1]), ("second", "ok", [])]
    assert source["items"] == []
    with pytest.raises(ValueError):
        analyze_snapshot([("a", first)] * 9, source, lambda: False)


@pytest.mark.parametrize("cancel", [True, False])
def test_stop_propagates_and_late_results_are_discarded(cancel):
    event, finished = threading.Event(), threading.Event()

    def slow(data, stopped):
        if cancel:
            event.set()
        while not stopped():
            threading.Event().wait(.005)
        finished.set()
        return "late"

    rows = analyze_snapshot([("slow", slow)], {}, event.is_set, timeout=.3)
    assert rows == [("slow", "cancelled" if cancel else "timeout", None)]
    assert finished.wait(2)
