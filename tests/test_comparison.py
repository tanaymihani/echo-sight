"""The evaluation reports: which files are runs, and the statistics behind "clear difference"."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import compare_arms  # noqa: E402
import e2e_eval  # noqa: E402
import latency_eval  # noqa: E402
import update_readme  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"


def test_verdict_and_trace_files_are_not_runs(tmp_path, monkeypatch):
    for name in ("graph-groq", "graph-groq.judge", "graph-groq.trace", "graph-groq.firstdraft.judge", "v2-model-1.5"):
        (tmp_path / f"{name}.jsonl").touch()
    monkeypatch.setattr(e2e_eval, "E2E", tmp_path)
    assert e2e_eval.saved_runs() == ["graph-groq", "v2-model-1.5"]


def test_mcnemar_uses_only_the_questions_the_modes_disagree_on():
    both, first, second = [(1, 1)] * 50, [(1, 0)] * 8, [(0, 1)] * 2
    a, b = ({i: pair[side] for i, pair in enumerate(both + first + second)} for side in (0, 1))
    result = compare_arms.mcnemar_exact(a, b)
    assert (result["only_a"], result["only_b"]) == (8, 2)
    assert result["p"] == pytest.approx(2 * (1 + 10 + 45) / 2 ** 10)      # two-sided binomial tail, by hand
    assert compare_arms.mcnemar_exact(a, a)["p"] == 1.0


def test_holm_correction_matches_a_worked_example():
    assert compare_arms.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert compare_arms.holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_every_pair_of_graded_modes_is_compared_once():
    outcomes = {i: i % 2 for i in range(20)}
    rows = {run: {"outcomes": outcomes} for run, _ in compare_arms.ARMS}
    comparisons = compare_arms.compare_all(rows)
    assert len({frozenset((c["a"], c["b"])) for c in comparisons}) == len(comparisons) == 6
    assert comparisons[0]["label"] == "LangGraph graph vs One-step"
    assert all(c["difference"] == 0 and not c["clear"] for c in comparisons)


def test_latency_is_timed_on_the_same_dev_questions_every_time():
    questions = latency_eval.pick_questions()
    assert len(questions) == 8 and {q["split"] for q in questions} == {"dev"}
    assert [q["id"] for q in questions] == [q["id"] for q in latency_eval.pick_questions()]


def test_readme_comparison_tables_match_the_saved_results():
    readme = (RESULTS.parent.parent / "README.md").read_text()
    lines = update_readme.arms_section(json.loads((RESULTS / "comparison_test.json").read_text()))
    assert lines and "\n".join(lines) in readme
