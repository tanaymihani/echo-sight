import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from common import contains_quote, load_questions, match_key, ranking_metrics  # noqa: E402

from echosight.config import PDF_PATH  # noqa: E402
from echosight.document import parse_pdf  # noqa: E402


def test_quote_matching_is_typography_insensitive():
    assert contains_quote("the student’s record and the ﬁle", "student's record and the file")


def test_quote_cut_by_a_chunk_boundary_gets_credit():
    quote = "If a guest violates university policy, the host may be held accountable"
    assert contains_quote("... for specific regulations. If a guest violates university policy, the host", quote)
    assert contains_quote("violates university policy, the host may be held accountable for actions.", quote)
    assert not contains_quote("A guest is someone you invite.", quote)


def test_shared_generic_opening_elsewhere_gets_no_credit():
    quote = "the university reserves the right to notify a student's parents"
    unrelated = "In such cases the university reserves the right to delay the awarding of a degree."
    assert not contains_quote(unrelated, quote)


def test_ranking_metrics():
    item = {"evidence": [["five business days"], ["Appeals Board"]]}
    texts = ["irrelevant", "appeal within five business days", "heard by the Appeals Board", "other"]
    m = ranking_metrics(texts, item)
    assert m["rank"] == 2 and m["hit@1"] == 0 and m["hit@3"] == 1
    assert m["mrr"] == 0.5 and m["recall@4"] == 1.0


def test_every_evidence_quote_is_verbatim_in_the_pdf():
    document = match_key(" ".join(s.text for s in parse_pdf(PDF_PATH)))
    questions = load_questions()
    assert len(questions) == 186 and {q["split"] for q in questions} == {"dev", "test"}
    for q in questions:
        for group in q.get("evidence", []):
            for quote in group:
                assert match_key(quote) in document, (q["id"], quote)


def test_the_second_question_set_is_sound_and_its_splits_share_no_topic():
    import check_dataset
    from common import NEW_DATA
    from echosight.index import load_chunks
    items = [json.loads(line) for line in NEW_DATA.read_text().splitlines()]
    document = match_key(" ".join(s.text for s in parse_pdf(PDF_PATH)))
    assert check_dataset.problems_in_second_set(items, document, [c.text for c in load_chunks(800)]) == []
    assert len(items) == len(load_questions("dev2")) + len(load_questions("test2")) == 221
    assert not {q["question"] for q in items} & {q["question"] for q in load_questions()}


def test_problems_in_the_second_set_are_found():
    import check_dataset
    good = {"id": "n1", "question": "Can I vape?", "type": "single", "topic": "vape", "split": "dev2",
            "evidence": [["smoking is prohibited"]], "points": [{"text": "No", "must": True}]}
    items = [good, {**good, "split": "test2", "evidence": [["vaping is fine"]], "points": [{"text": "No", "must": False}]}]
    found = "\n".join(check_dataset.problems_in_second_set(items, "smoking is prohibited", ["Smoking is prohibited."]))
    for expected in ("not in the PDF", "no passage holds", "no must-have point", "topic vape is in both splits", "twice: n1"):
        assert expected in found


def test_a_question_that_holds_several_is_cut_into_them():
    from search_experiments import parts_of
    assert parts_of("how many days do i have to appeal and uh who do i send it to") == ["how many days do i have to appeal", "who do i send it to"]
    assert parts_of("Is that a threat? Can he be sent home?") == ["Is that a threat", "Can he be sent home?"]
    assert parts_of("my roommate and i got written up, what now") == []


def test_a_cut_answer_keeps_two_sentences_with_their_citations(tmp_path, monkeypatch):
    import answer_variants
    monkeypatch.setattr(answer_variants, "NEW_RESULTS", tmp_path)
    (tmp_path / "run.jsonl").write_text(json.dumps({"id": "n1", "text": "Yes. It is allowed. [2] [3] But ask first [4]."}) + "\n")
    answer_variants.cut(["run"])
    assert json.loads((tmp_path / "run.two.jsonl").read_text())["text"] == "Yes. It is allowed. [2] [3]"
