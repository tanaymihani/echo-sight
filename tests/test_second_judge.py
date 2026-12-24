"""The second-judge check: a fair order, hand-checked agreement, and no report before the first judge is done."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import e2e_eval  # noqa: E402
import second_judge  # noqa: E402
import update_readme  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"

QUESTIONS = [{"id": f"a{i:02}", "type": "direct"} for i in range(20)] + [{"id": "o01", "type": "out_of_scope"}]


def test_every_stopping_point_has_graded_both_runs_on_the_same_questions():
    order = second_judge.grading_order(QUESTIONS)
    assert order == second_judge.grading_order(list(reversed(QUESTIONS)))         # the same order every time
    assert len(order) == 40 and all(q["type"] != "out_of_scope" for _, q in order)
    for i in range(0, 40, 2):
        (run_a, a), (run_b, b) = order[i: i + 2]
        assert a == b and (run_a, run_b) == second_judge.RUNS
    assert [q["id"] for _, q in order[::2]] != sorted(q["id"] for _, q in order[::2])


def test_kappa_matches_a_worked_example():
    # 85% observed agreement; by chance 0.5 x 0.45 + 0.5 x 0.55 = 50%, so (0.85 - 0.5) / (1 - 0.5) = 0.7
    pairs = [(1, 1)] * 40 + [(1, 0)] * 10 + [(0, 1)] * 5 + [(0, 0)] * 45
    assert second_judge.cohen_kappa(pairs) == pytest.approx(0.7)
    assert second_judge.cohen_kappa([(1, 1)] * 5) == 1.0


def verdict(correct):
    return {"declined": False, "correct": correct}


def test_only_questions_graded_by_both_judges_in_both_runs_count():
    first = {run: {q["id"]: verdict(2) for q in QUESTIONS} for run in second_judge.RUNS}
    second = {"v1-ollama": {"a00": verdict(1), "a01": verdict(2), "a02": verdict(0)},
              "v2-ollama": {"a00": verdict(2), "a01": verdict(2)}}
    result = second_judge.compare(QUESTIONS, {"first": first, "second": second})
    assert (result["questions"], result["answers"], result["agreement"]) == (2, 4, 0.75)
    assert (result["only_first_says_correct"], result["only_second_says_correct"]) == (1, 0)
    assert result["judges"]["first"]["difference"] == 0 and result["judges"]["second"]["difference"] == 0.5


def test_no_report_until_the_first_judge_has_graded_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(second_judge, "E2E", tmp_path)
    monkeypatch.setattr(second_judge, "RESULTS", tmp_path)
    monkeypatch.setattr(second_judge, "load_questions", lambda split: QUESTIONS)
    for run in second_judge.RUNS:
        rows = [{"id": q["id"], "judge": "first", **verdict(2)} for q in QUESTIONS]
        (tmp_path / f"{run}.judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[3:]))
        (tmp_path / f"{run}.second.judge.jsonl").write_text(json.dumps({**rows[5], "judge": "second"}) + "\n")
    with pytest.raises(SystemExit, match="6 answers"):
        second_judge.report()
    assert not list(tmp_path.glob("second_judge.*"))


def test_readme_shows_the_saved_second_judge_results():
    result = second_judge.compare(QUESTIONS, {"groq/qwen/big": {run: {q["id"]: verdict(2) for q in QUESTIONS}
                                                                for run in second_judge.RUNS},
                                              "groq/openai/small": {run: {q["id"]: verdict(2 if run == "v2-ollama" else 1)
                                                                          for q in QUESTIONS}
                                                                    for run in second_judge.RUNS}})
    lines = update_readme.second_judge_section(result)
    assert "| big | 100.0% | 100.0% | +0.0 points | +0.0 to +0.0 | 1.000 |" in lines
    assert "| small | 0.0% | 100.0% | +100.0 points | +100.0 to +100.0 | 0.000 |" in lines
    assert lines[-1].startswith("The two judges agree on 50.0% of the 40 answers (20 questions, two pipelines).")

    saved = RESULTS / "second_judge.json"
    if saved.exists():
        readme = (RESULTS.parent.parent / "README.md").read_text()
        assert "\n".join(update_readme.second_judge_section(json.loads(saved.read_text()))) in readme


def test_malformed_verdicts_are_asked_for_again_and_never_saved(tmp_path, monkeypatch):
    class Judge:
        name = "judge"

        def __init__(self, replies):
            self.replies, self.temperatures = list(replies), []

        def chat(self, messages, max_tokens=None, temperature=None, json_mode=False):
            self.temperatures.append(temperature)
            return SimpleNamespace(text=self.replies.pop(0), prompt_tokens=80, completion_tokens=20)

    judge = Judge(["", '{"declined": false}', '{"declined": false, "correct": 2}'])
    assert e2e_eval.ask_judge(judge, "prompt") == ({"declined": False, "correct": 2}, 300)
    assert judge.temperatures == [0, 0.5, 0.5]

    good = '{"declined": false, "correct": 1}'
    monkeypatch.setattr(e2e_eval, "E2E", tmp_path)
    monkeypatch.setattr(e2e_eval, "LLM", lambda cfg: Judge(["", "", "", good, good]))
    monkeypatch.setattr(e2e_eval, "load_questions", lambda: [{"id": i, "question": "?", "answer": "!"} for i in "abc"])
    texts = {"a": "I couldn't find that in the Code of Student Conduct.", "b": "An answer.", "c": "Another answer."}
    (tmp_path / "run.jsonl").write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in texts.items()))
    args = SimpleNamespace(judge_provider="ollama", judge_model="judge", run="run", first_drafts=False, tpm=None,
                           faithfulness=False)
    with pytest.raises(SystemExit, match="1 answers"):
        e2e_eval.judge(args)
    # b got no valid verdict, so it is not saved; the plain refusal a goes last
    assert list(e2e_eval.load_jsonl(tmp_path / "run.judge.jsonl")) == ["c", "a"]
