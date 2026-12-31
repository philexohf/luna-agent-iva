"""Synthetic evaluation only. No model weights or external services required."""

import pytest

from benchmarks.history_cases import CASES, MESSAGES
from benchmarks.session_recall import Recall, measure, prepare
from luna_industrial.industrial.session_search import SessionIndex


@pytest.mark.parametrize("fts", [True, False])
def test_identifier_boundaries_before_limit(tmp_path, fts):
    index = SessionIndex(("demo", "bench"), fts=fts)
    try:
        for i, body in enumerate(["先查 PLC-A120 再查plc-A12告警", "PLC-A12-1", "XPLC-A12", "PLC-A120"]):
            sid = f"ses_{i}"
            index.db.execute("INSERT INTO files VALUES (?,?,?,?)", (sid, "", sid, str(i)))
            index.db.execute("INSERT INTO docs VALUES (?,?,?,?)", (sid, 1, "user", body))
        hit, = index.search("PLC-A12", 1)
        assert hit["match"] == "plc-A12" and "PLC-A120" in hit["before"]
        assert index.search("PLC-A1", 5) == []
        assert len(index.search("PLC", 5)) == 4
    finally:
        index.db.close()


def test_session_benchmark_baseline(tmp_path):
    assert all(set(keys) <= MESSAGES.keys() for _, _, keys in CASES)
    index = prepare(tmp_path)
    try:
        recall = Recall(index)
        result = measure(recall, "literal", repeats=1)
        assert result["groups"]["id"]["irrelevant_hits"] == 0
        assert result["groups"]["short"]["recall_at_5"] == 1
        assert result["groups"]["id"]["recall_at_5"] == 1
        assert result["false_recall"] == 0 and result["absent"] == 18
        assert result["wrong_first_rate"] == 0
        assert result["groups"]["paraphrase"]["recall_at_5"] == 0
        assert result["mean_body_chars"] > 0
        assert measure(recall, "bm25", repeats=1)["false_recall"] > 0
    finally:
        index.db.close()


def test_hybrid_does_not_guess_identifiers_or_low_scores(tmp_path):
    class Encoder:
        def encode(self, texts):
            return [[1., 0.] if text == MESSAGES["glare"] else [0., 1.] for text in texts]

        def encode_query(self, query):
            assert query not in {"PLC-A1", "漏检"}
            return [1., 0.] if query == "高光错判" else [-1., 0.]

    index = prepare(tmp_path)
    try:
        recall = Recall(index, Encoder())
        assert recall.retrieve("PLC-A1", "hybrid", .65) == []
        assert sorted(recall.retrieve("漏检", "hybrid", .65)) == ["miss", "scratch"]
        assert recall.retrieve("高光错判", "hybrid", .65) == ["glare"]
        assert recall.retrieve("夜班采购预算", "hybrid", .65) == []
    finally:
        index.db.close()
