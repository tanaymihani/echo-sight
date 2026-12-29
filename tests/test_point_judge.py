"""The checklist judge: what it is shown, how its replies are read, and how points turn into marks."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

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


def test_an_answer_that_two_runs_share_is_graded_once(tmp_path, monkeypatch):
    asked = []

    class Judge:
        name, waited_s = "judge", 0.0

        def __init__(self, _):
            pass

        def chat(self, messages, **_):
            asked.append(messages[0]["content"])
            items = [{"item": n + 1, **verdict([1, 2])} for n in range(messages[0]["content"].count("### Item"))]
            return SimpleNamespace(text=json.dumps({"items": items}), prompt_tokens=0, completion_tokens=0)

    def answers(run, *texts):
        rows = [json.dumps({"id": i, "text": text}) for i, text in zip(("n1", "n2"), texts)]
        (tmp_path / f"{run}.jsonl").write_text("\n".join(rows))

    monkeypatch.setattr(point_judge, "NEW_RESULTS", tmp_path)
    monkeypatch.setattr(point_judge, "LLM", Judge)
    monkeypatch.setattr(point_judge, "load_questions", lambda split: [APPEAL, PARKING])
    monkeypatch.setenv("GROQ_API_KEY", "unused")
    answers("old", "Five days.", "Anywhere.")
    answers("new", "Five days.", "I couldn't find that.")
    point_judge.grade(["old", "new"], "first", "test2", 8, 7000)
    assert len(asked) == 1 and asked[0].count("### Item") == 3 and asked[0].count("Five days.") == 1
    for run in ("old", "new"):
        assert {row["id"] for row in map(json.loads, open(tmp_path / f"{run}.first.points.jsonl"))} == {"n1", "n2"}
    answers("later", "Five days.", "Anywhere.")          # both known from the first run by now
    point_judge.grade(["old", "later"], "first", "test2", 8, 7000)
    assert len(asked) == 1 and len(open(tmp_path / "later.first.points.jsonl").readlines()) == 2


def test_declining_is_right_only_when_the_code_has_no_answer():
    assert point_judge.score(PARKING, verdict(declined=True))["right"] == 1
    assert point_judge.score(PARKING, verdict())["right"] == 0
    declined = point_judge.score(APPEAL, verdict([1], declined=True))
    assert declined["covered"] == 0 and declined["declined"] == 1


def test_runs_are_compared_on_the_questions_both_answered():
    old = {"n1": point_judge.score(APPEAL, verdict([1])), "n2": point_judge.score(PARKING, verdict())}
    new = {"n1": point_judge.score(APPEAL, verdict([1, 2, 3])), "n2": point_judge.score(PARKING, verdict(declined=True)),
           "n3": point_judge.score(APPEAL, verdict())}
    questions = {"n1": {**APPEAL, "topic": "appeals"}, "n2": {**PARKING, "topic": "parking"}, "n3": {**APPEAL, "topic": "appeals"}}
    result = point_judge.compare(old, new, questions)
    assert result["questions"] == 2 and result["overall"]["difference"] == 1 and result["overall"]["only_a"] == 2
    assert result["covered"]["difference"] == pytest.approx(2 / 3)
    assert result["single"]["n"] == 1 and "multi" not in result                  # n3 was answered by one run only


def test_code_checks_what_the_judge_is_not_asked(tmp_path, monkeypatch):
    texts = ["The Office of Student Conduct and Community Relations decides [2].", "The Office of Student Conduct and Conflict Resolution decides [1][9].",
             "The passages do not say."]
    (tmp_path / "test2.words.current.jsonl").write_text("\n".join(json.dumps({"id": f"n{i}", "text": t}) for i, t in enumerate(texts, 1)))
    given = [{"text": "Appeals go to OSCCR."}, {"text": "Parking is not covered."}]
    (tmp_path / "test2.words.passages.json").write_text(json.dumps(dict.fromkeys(("n1", "n2", "n3"), given)))
    monkeypatch.setattr(point_judge, "NEW_RESULTS", tmp_path)
    monkeypatch.setattr(point_judge, "passages_path", lambda split, search: tmp_path / f"{split}.{search}.passages.json")
    questions = {i: {**APPEAL, "evidence": [["Appeals go to OSCCR."]]} for i in ("n1", "n2", "n3")}
    assert point_judge.check_text("test2.words.current", questions) == {"wrong_office": 1, "mentions_passages": 1, "cited": 0.5}


def test_two_judges_are_compared_and_missed_refusals_counted(tmp_path, monkeypatch):
    texts = {"n1": "Five days.", "n2": "I couldn't find that in the Code of Student Conduct."}
    grades = {"first": {"n1": verdict([1, 2]), "n2": verdict(declined=True)}, "second": {"n1": verdict([1, 2]), "n2": verdict()}}
    monkeypatch.setattr(point_judge, "NEW_RESULTS", tmp_path)
    monkeypatch.setattr(point_judge, "load_questions", lambda split: [APPEAL, PARKING])
    (tmp_path / "test2.words.current.jsonl").write_text("\n".join(json.dumps({"id": i, "text": t}) for i, t in texts.items()))
    for judge, by_id in grades.items():
        (tmp_path / f"test2.words.current.{judge}.points.jsonl").write_text("\n".join(json.dumps({"id": i, **v}) for i, v in by_id.items()))
    second = {i: point_judge.score(q, grades["second"][i]) for i, q in (("n1", APPEAL), ("n2", PARKING))}
    result = point_judge.agreement(["test2.words.current"], "test2", [second])
    assert result["answers"] == 2 and result["agree"] == 0.5 and result["refusals_missed"] == {"first": 0, "second": 1}


def test_resampling_topics_widens_the_interval_when_a_topic_moves_together():
    ids = [f"n{i}" for i in range(40)]
    old, new = dict.fromkeys(ids, 0), {i: int(n < 20) for n, i in enumerate(ids)}
    alone = point_judge.topic_interval(new, old, {i: i for i in ids})
    together = point_judge.topic_interval(new, old, {i: f"topic {n // 10}" for n, i in enumerate(ids)})
    assert together[0] < alone[0] < 0.5 < alone[1] < together[1]
