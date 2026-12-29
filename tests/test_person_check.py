"""The page on which a person grades answers: it shows the rule, and never says which version wrote an answer."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import person_check  # noqa: E402


def test_the_words_that_settle_a_question_are_marked_and_the_rest_is_safe_html():
    text = "A student\u2019s guest <must> sign\nin first."
    assert person_check.marked(text, ["student's guest", "sign in"]) == (
        "A <mark>student\u2019s guest</mark> &lt;must&gt; <mark>sign\nin</mark> first.")


def test_the_page_does_not_say_which_version_wrote_an_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(person_check, "KEY", tmp_path / "key.json")
    person_check.sheet(tmp_path / "page.html")
    page, key = (tmp_path / "page.html").read_text(), json.loads((tmp_path / "key.json").read_text())
    assert len(key) == 2 * person_check.QUESTIONS and sorted(key.values()).count("now") == person_check.QUESTIONS
    assert all(answer in page for answer in key)
    assert not any(run in page for run in person_check.VERSIONS.values()) and "@@" not in page
