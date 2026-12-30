import pytest

from expansion.chart_eval import (
    append_checkpoint, checkpoint_paths, load_checkpoint, relaxed, summarize,
)


def test_chart_answers():
    assert relaxed("100", "105")
    assert not relaxed("100", "106")
    assert relaxed("-40", "-42")
    assert relaxed("0", "0.0")
    assert not relaxed("0", "0.001")
    assert relaxed("25%", "0.25")
    assert not relaxed("25%", "25")
    assert not relaxed("25", "25 people")
    assert not relaxed("25", "NaN")
    assert relaxed("Blue", " blue ")
    assert not relaxed("Blue", "light blue")


def test_paired_gap():
    rows = [
        dict(correct=True, blank_correct=False, exact=False, origin="human", kind="numeric"),
        dict(correct=True, blank_correct=True, exact=True, origin="machine", kind="text"),
    ]
    metrics = summarize(rows)
    assert metrics["all"]["gap"] == 0.5
    assert metrics["human"]["gap"] == 1
    assert metrics["text"]["gap"] == 0


def test_checkpoint_resume_and_identity(tmp_path):
    output = tmp_path / "chart.json"
    identity = {"model": "base", "data": "abc"}
    expected = ["q1", "q2"]
    assert load_checkpoint(output, identity, expected) == []
    append_checkpoint(output, identity, {"id": "q1", "correct": True})
    assert load_checkpoint(output, identity, expected) == [{"id": "q1", "correct": True}]
    with pytest.raises(ValueError, match="different model"):
        load_checkpoint(output, {"model": "other"}, expected)
    append_checkpoint(output, identity, {"id": "q2", "correct": False})
    assert [row["id"] for row in load_checkpoint(output, identity, expected)] == expected


def test_checkpoint_rejects_wrong_row_order(tmp_path):
    output = tmp_path / "chart.json"
    append_checkpoint(output, {"model": "base"}, {"id": "q2"})
    with pytest.raises(ValueError, match="dataset order"):
        load_checkpoint(output, {"model": "base"}, ["q1", "q2"])
