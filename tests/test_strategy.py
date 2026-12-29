from luna_industrial.industrial.strategy import imaging_steps, review_steps


def test_shared_highlight_and_missing_focus_are_not_negative_controls():
    patch = dict(signals=["highlight", "soft"], focus=.1)
    flat = dict(signals=["highlight"], focus=None)
    result = imaging_steps([dict(kind="误检", examples=[patch], controls=[flat])])
    assert [s["code"] for s in result] == ["soft"]
    assert "缺少可用" in result[0]["evidence"]


def test_tradeoff_prompts_error_review_before_training_assessment():
    review = dict(ok=8, ng=2, unique_images=10, errors=[{}], version=2,
                  gate=dict(status="fail", candidate={"fn": 1, "fp": 0}, baseline={"fn": 0, "fp": 1},
                            introduced=["a"], fixed=["b"]),
                  diagnosis=dict(groups=[], patches=[{"min_area": 12}]),
                  experiences=[{"reason": "模型或权重不同"}])
    assert [s["code"] for s in review_steps(review)] == ["regression", "trial", "data"]
    review["unique_images"] = 9
    assert [s["code"] for s in review_steps(review)] == ["labels"]
