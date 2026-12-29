"""The corrections to an answer give the same text whether it arrives at once or letter by letter."""

import pytest

from echosight.polish import Polish, polished, takes_yes_or_no, without_false_yes
from echosight.prompts import REFUSAL


def streamed(answer: str, size: int, question: str = "") -> str:
    """What comes out when the answer arrives in pieces of this size."""
    heard = []
    polish = Polish(heard.append, question)
    for start in range(0, len(answer), size):
        polish.feed(answer[start:start + size])
    polish.flush()
    return "".join(heard)


@pytest.mark.parametrize("answer, spoken", [
    ("Yes, you may not prop the door open [2].", "You may not prop the door open [2]."),
    ("Yes. The smoking ban doesn't cover patches.", "The smoking ban doesn't cover patches."),
    ("Yes, a club cannot refuse someone because they are gay.", "A club cannot refuse someone because they are gay.")])
def test_a_yes_in_front_of_a_no_is_dropped_however_the_text_arrives(answer, spoken):
    assert without_false_yes(answer) == spoken
    assert polished(answer) == spoken == streamed(answer, 1) == streamed(answer, 5) == streamed(answer, 100)


@pytest.mark.parametrize("question, takes_it", [
    ("Can I appeal?", True), ("if they drink there can i get in trouble", True), ("How bad is it, and can they expel me?", True),
    ("if i tell them what i saw can the guy find out", True), ("when i'm nervous can someone help me", True),
    ("so i can just leave", True), ("", True),
    ("How many days do I have to appeal and who decides?", False), ("where do i go to report him", False),
    ("Someone took my packages. What happens to him?", False), ("what\u2019s the first thing that happens now", False)])
def test_which_questions_yes_or_no_can_answer(question, takes_it):
    assert takes_yes_or_no(question) == takes_it


@pytest.mark.parametrize("question, answer, spoken", [
    ("How long do I have to appeal?", "Yes, you have five business days [1].", "You have five business days [1]."),
    ("Do I have time to appeal?", "Yes, you have five business days [1].", "Yes, you have five business days [1]."),
    ("How do I get a room?", "Yes, but only with a permit.", "Yes, but only with a permit.")])
def test_a_yes_that_answers_no_question_is_dropped(question, answer, spoken):
    assert polished(answer, question) == spoken == streamed(answer, 1, question) == streamed(answer, 100, question)


@pytest.mark.parametrize("answer, spoken", [
    ("I couldn't find that. The passages provided do not say.", "I couldn't find that. The parts of the Code I found do not say."),
    ("No coach is named in these passages [2].", "No coach is named in the parts of the Code I found [2]."),
    ("It is listed in Passage [8]. Passage [1] defines theft.", "It is listed in the Code [8]. The Code [1] defines theft."),
    ("See the passage【3】, or passage 1.", "See the Code【3】, or the Code."),
    ("However, this passage does not cover fees.", "However, this part of the Code does not cover fees."),
    ("The record goes with the passage of time.", "The record goes with the passage of time."),
    ("Yes, you may not enter these passages.", "You may not enter the parts of the Code I found.")])
def test_a_listener_never_hears_of_passages_however_the_text_arrives(answer, spoken):
    assert polished(answer) == spoken == streamed(answer, 1) == streamed(answer, 5) == streamed(answer, 100)


@pytest.mark.parametrize("answer, spoken", [
    ("Ask the Office of Student Conduct and Community Relations [1].", "Ask the Office of Student Conduct and Conflict Resolution [1]."),
    ("The Office of the Student Conduct & Community Standards decides.", "The Office of the Student Conduct & Conflict Resolution decides."),
    ("The Office of Student Conduct and Conflict Resolution assigns community service.",) * 2,
    ("Ask the Office of Student Conduct and the Center for Student Involvement.",) * 2])
def test_an_invented_office_gets_its_real_name(answer, spoken):
    assert polished(answer) == spoken == streamed(answer, 1) == streamed(answer, 5) == streamed(answer, 100)


@pytest.mark.parametrize("answer", [
    "Yes, you can appeal.", "Yes, a student who has not started classes can be charged.", "Yes, if you do not come they decide without you.",
    "Yes, you may protest as long as it does not get disruptive.", "No, you may not.", "You may not.", "Yesterday is not a deadline.", "", REFUSAL])
def test_other_answers_stay_as_they_are(answer):
    assert polished(answer) == answer == streamed(answer, 1)


def test_an_answer_is_streamed_on_word_by_word():
    heard = []
    polish = Polish(heard.append)
    for delta in ("Y", "ou may ", "ask the", " office", ". "):
        polish.feed(delta)
    assert heard == ["You may ", "ask ", "the office. "]        # "the" waits: "the passages" could follow
