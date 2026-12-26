"""The checklist judge: what it is shown, how its replies are read, and how points turn into marks."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import point_judge  # noqa: E402

APPEAL = {"id": "n1", "type": "single", "question": "How long do I have to appeal?",
          "points": [{"text": "Five business days", "must": True}, {"text": "Use the appeal form", "must": True},
                     {"text": "It needs a ground", "must": False}]}
PARKING = {"id": "n2", "type": "out_of_scope", "question": "Where can I park?"}


def verdict(stated=(), wrong=False, declined=False):
    return {"stated": list(stated), "wrong": wrong, "declined": declined}


def test_the_judge_sees_neither_the_run_nor_which_points_are_must_have():
    prompt = point_judge.build_prompt([(APPEAL, "Five days."), (PARKING, "I couldn't find that.")])
    assert "1. Five business days" in prompt and "3. It needs a ground" in prompt and point_judge.NO_POINTS in prompt
    assert "must" not in prompt.lower() and "ollama" not in prompt


def test_bad_items_are_left_out_so_they_are_asked_again():
    batch = [(APPEAL, "a"), (APPEAL, "b"), (PARKING, "c")]
    reply = json.dumps({"items": [{"item": 1, "stated": [1, 1, 9], "wrong": False, "declined": False},
                                  {"item": 2, "stated": "1", "wrong": False, "declined": False},
                                  {"item": 7, "stated": [], "wrong": False, "declined": True},
                                  {"item": 3, "stated": [], "wrong": False, "declined": True}]})
    assert point_judge.read_verdicts(reply, batch) == {0: verdict([1]), 2: verdict(declined=True)}
    assert point_judge.read_verdicts("no json {", batch) == {} and point_judge.read_verdicts('{"items": 3}', batch) == {}


@pytest.mark.parametrize("given, right", [
    (verdict([1, 2]), 1), (verdict([1, 2, 3]), 1), (verdict([1, 3]), 0),        # every must-have point, extras are free
    (verdict([1, 2], wrong=True), 0), (verdict([1, 2], declined=True), 0)])
def test_an_answer_is_right_with_every_must_have_point_and_nothing_wrong(given, right):
    assert point_judge.score(APPEAL, given)["right"] == right


def test_declining_is_right_only_when_the_code_has_no_answer():
    assert point_judge.score(PARKING, verdict(declined=True))["right"] == 1
    assert point_judge.score(PARKING, verdict())["right"] == 0
    declined = point_judge.score(APPEAL, verdict([1], declined=True))
    assert declined["covered"] == 0 and declined["declined"] == 1


def test_runs_are_compared_on_the_questions_both_answered():
    old = {"n1": point_judge.score(APPEAL, verdict([1])), "n2": point_judge.score(PARKING, verdict())}
    new = {"n1": point_judge.score(APPEAL, verdict([1, 2, 3])), "n2": point_judge.score(PARKING, verdict(declined=True)),
           "n3": point_judge.score(APPEAL, verdict())}
    result = point_judge.compare(old, new, {"n1": "appeals", "n2": "parking", "n3": "appeals"})
    assert result["questions"] == 2 and result["overall"]["difference"] == 1 and result["overall"]["only_a"] == 2
    assert result["covered"]["difference"] == pytest.approx(2 / 3)


def test_resampling_topics_widens_the_interval_when_a_topic_moves_together():
    ids = [f"n{i}" for i in range(40)]
    old, new = dict.fromkeys(ids, 0), {i: int(n < 20) for n, i in enumerate(ids)}
    alone = point_judge.topic_interval(new, old, {i: i for i in ids})
    together = point_judge.topic_interval(new, old, {i: f"topic {n // 10}" for n, i in enumerate(ids)})
    assert together[0] < alone[0] < 0.5 < alone[1] < together[1]
