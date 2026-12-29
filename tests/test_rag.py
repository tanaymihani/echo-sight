from types import SimpleNamespace

import httpx
import openai
import pytest

from echosight.chunking import Chunk
from echosight.document import spoken_title
from echosight.llm import Completion
from echosight.prompts import REFUSAL
from echosight.rag import (EchoSight, Polish, as_rule, build_messages, cited_numbers, condense, is_refusal,
                           is_standard_refusal, polished, rule_messages, strip_citations, without_false_yes)
from echosight.retrieval import BM25Index, Hit, common_words, rrf, tokenize


def chunk(i, section="DOXING", text="Publishing personal identifying information."):
    return Chunk(f"c{i}", text, section, ("Standards of Conduct", section), 9)


def test_rrf_rewards_agreement():
    fused = [doc for doc, _ in rrf([[1, 2, 3], [3, 1, 4]])]
    assert fused[:2] == [1, 3]
    assert set(fused) == {1, 2, 3, 4}


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Filing the appeals") == tokenize("file an appeal")
    assert "the" not in tokenize("the hearing")


def test_words_from_all_over_the_code_are_common_and_topics_are_not():
    assert set(tokenize("student university hearing violation sanction")) <= common_words()
    assert not common_words() & set(tokenize("alcohol appeal suspension weapon hazing guest"))


def test_bm25_matches_keywords():
    chunks = (chunk(0, "SMOKING", "Smoking of any tobacco products is prohibited."),
              chunk(1, "GAMBLING", "A game of chance for money."))
    assert BM25Index(chunks).search("Can I vape or smoke tobacco?", 1)[0][0] == 0


def test_citation_parsing():
    text = "Yes, within five business days [2]. Appeals are written [1, 3].[4]"
    assert cited_numbers(text) == [2, 1, 3, 4]
    assert strip_citations(text) == "Yes, within five business days. Appeals are written."


def test_refusal_detection_tolerates_curly_apostrophes():
    assert is_refusal("I couldn’t find that in the Code of Student Conduct. Try the Housing guide.")
    assert not is_refusal("Yes, you can appeal within five business days.")


def test_refusal_detection_accepts_the_shortened_document_name():
    shortened = "I couldn’t find that in the Code of Conduct. You may want to contact the Registrar's Office."
    assert is_refusal(shortened) and not is_standard_refusal(shortened)
    assert not is_refusal("You can find that in the Code of Conduct under Appeals [1].")


def test_spoken_title():
    assert spoken_title("FAILURE TO COMPLY") == "Failure to Comply"
    assert spoken_title("THE ROLE OF THE OFFICE") == "The Role of the Office"
    assert spoken_title("Interim Suspension") == "Interim Suspension"


def test_prompt_numbers_passages_with_location():
    user = build_messages("What is doxing?", [Hit(chunk(0), 0.9)])[1]["content"]
    assert "[1] Standards of Conduct > DOXING (page 9)" in user
    assert user.endswith("Question: What is doxing?")


class FakeRetriever:
    def __init__(self, score):
        self.cfg = SimpleNamespace(min_score=0.1)
        self.reranker = object()
        self.last_timing = {"retrieval_s": 0.01}
        self.score = score

    def search(self, query, also=None):
        return [Hit(chunk(0), self.score), Hit(chunk(1, "HARASSMENT"), self.score / 2)]


class FakeLLM:
    def __init__(self, text):
        self.text, self.calls = text, 0

    def chat(self, messages, on_text=None, **_):
        self.calls += 1
        if on_text:
            on_text(self.text)
        return Completion(self.text, 0.1, 0.5, 100, 20)


def test_a_follow_up_is_rewritten_before_the_search():
    searched = []
    retriever = FakeRetriever(score=0.9)
    retriever.search = lambda query, also=None: searched.append(query) or [Hit(chunk(0), 0.9)]
    EchoSight(retriever, FakeLLM("What happens after a second alcohol offense?")).ask(
        "What about a second one?", history=[("What happens after an alcohol offense?", "You get a warning [1].")])
    assert searched == ["What happens after a second alcohol offense?"]


def test_an_empty_rewrite_falls_back_to_the_question_as_asked():
    assert condense(FakeLLM(""), "What about a second one?", [("q", "a")]) == "What about a second one?"


def test_a_question_is_reworded_only_if_that_adds_something_from_the_conversation():
    before = [("what can a student get for hazing", "The board can't expel a student for a first violation [1].")]
    asked = "can my mom come with me to the meeting"
    for nothing_added in ("May a student bring a parent to a conduct hearing?", "Can't a student's parent join the meeting [1]?", asked):
        assert condense(FakeLLM(nothing_added), asked, before) == asked
    for added in ("May a parent come to the meeting about hazing?", "May a parent come if the board wants to expel me?"):
        assert condense(FakeLLM(added), asked, before) == added


@pytest.mark.parametrize("before, asked, reworded", [
    (("What happens at a conduct hearing?", "You hear the evidence [1]."), "Can I bring my mom to it?", "Can I bring my mom to a conduct hearing?"),
    (("Can I appeal a sanction?", "Yes, in writing [1]."), "Does it start right away?", "Does a sanction start right away?"),
    (("What happens if someone reports me?", "You may get a hearing [1]."), "Can I bring someone to that?", "Can I bring someone to the hearing?"),
    (("Who do I tell?", "Tell OSCCR [1]."), "How do I reach them?", "How do I reach OSCCR?")])
def test_the_codes_main_topics_count_when_the_conversation_is_about_them(before, asked, reworded):
    assert condense(FakeLLM(reworded), asked, [before]) == reworded
    older = [("Who do I tell about a lost card?", "Any hearing, sanction or OSCCR officer [1]."), ("Is smoking allowed?", "No [1].")]
    assert condense(FakeLLM(reworded), asked, older) == asked            # named in an older answer only: probably by chance


def streamed(answer: str, size: int) -> str:
    """What comes out when the answer arrives in pieces of this size."""
    heard = []
    polish = Polish(heard.append)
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


class Rewriter:
    """An LLM that answers a rewriting prompt with `rule` and any other prompt with an answer."""
    def __init__(self, rule):
        self.rule, self.prompts = rule, []

    def small(self):
        return self

    def chat(self, messages, on_text=None, **_):
        self.prompts.append(messages[-1]["content"])
        if "Statement:" not in messages[-1]["content"]:
            return Completion("Yes, that is allowed [1].", 0.1, 0.5, 100, 20)
        if isinstance(self.rule, Exception):
            raise self.rule
        return Completion(self.rule, 0.1, 0.2, 50, 20)


def test_the_search_also_gets_the_question_as_a_rule_and_the_answer_does_not():
    searched, llm = [], Rewriter("Guests must be registered.")
    retriever = FakeRetriever(score=0.9)
    retriever.cfg.rewrite = True
    retriever.search = lambda query, also=None: searched.append((query, also)) or [Hit(chunk(0), 0.9)]
    answer = EchoSight(retriever, llm).ask("can my friend stay over")
    assert searched == [("can my friend stay over", "Guests must be registered.")]
    assert answer.rule == "Guests must be registered." and answer.rule not in llm.prompts[-1]


def test_without_a_usable_rule_the_search_has_only_the_question():
    offline = openai.APIConnectionError(request=httpx.Request("POST", "http://localhost"))
    for reply in ("", "Can my friend stay over?", offline):
        assert as_rule(Rewriter(reply), "can my friend stay over") is None


def test_reading_ahead_sends_the_fixed_start_of_the_rewriting_prompt_twice_and_only_offline():
    def prompts(provider, rewrite=True, wanted=lambda: False):
        llm, retriever = Rewriter(""), FakeRetriever(score=0.9)
        llm.cfg, retriever.cfg.rewrite = SimpleNamespace(provider=provider), rewrite
        EchoSight(retriever, llm).read_ahead(wanted)
        return llm.prompts

    real = rule_messages("can my friend stay over")[0]["content"]
    fixed = real[:real.index("can my friend stay over")]
    first, second = prompts("ollama")
    assert first.startswith(fixed) and second.startswith(fixed)
    assert first[len(fixed)] != second[len(fixed)]          # they part where the question starts, and not later
    assert prompts("groq") == prompts("ollama", rewrite=False) == prompts("ollama", wanted=lambda: True) == []


def test_low_confidence_retrieval_refuses_without_calling_llm():
    llm = FakeLLM("should not be used")
    answer = EchoSight(FakeRetriever(score=0.01), llm).ask("What is the Wi-Fi password?")
    assert answer.refused and answer.gated and answer.text == REFUSAL
    assert llm.calls == 0


def test_answer_maps_citations_to_sources():
    llm = FakeLLM("Doxing is publishing someone's personal information [1].")
    answer = EchoSight(FakeRetriever(score=0.9), llm).ask("What is doxing?")
    assert not answer.refused and [h.chunk.id for h in answer.cited] == ["c0"]
    assert answer.spoken == "Doxing is publishing someone's personal information. Source: Doxing, page 9."


class Done:
    def __init__(self, value=None, error=None):
        self.value, self.error = value, error

    def result(self):
        if self.error:
            raise self.error
        return self.value


def gated_retriever(score, routed):
    retriever = FakeRetriever(score)
    retriever.cfg = SimpleNamespace(min_score=None, toc_gate_score=0.05)
    retriever.last_routing = routed
    return retriever


def test_toc_gate_needs_both_empty_route_and_low_score():
    llm = FakeLLM("Doxing is defined [1].")
    assert EchoSight(gated_retriever(0.001, Done([])), llm).ask("Wi-Fi password?").gated
    assert not EchoSight(gated_retriever(0.001, Done([4])), llm).ask("Doxing?").gated
    assert not EchoSight(gated_retriever(0.9, Done([])), llm).ask("Doxing?").gated


def test_router_failure_never_refuses():
    llm = FakeLLM("Doxing is defined [1].")
    answer = EchoSight(gated_retriever(0.001, Done(error=TimeoutError())), llm).ask("Doxing?")
    assert not answer.gated and llm.calls == 1


def test_source_line_names_each_section_once():
    llm = FakeLLM("It is doxing [1]. Doxing is defined there [1, 2].")
    retriever = FakeRetriever(score=0.9)
    retriever.search = lambda query, also=None: [Hit(chunk(0), 0.9), Hit(chunk(1), 0.8), Hit(chunk(2, "HARASSMENT"), 0.7)]
    answer = EchoSight(retriever, llm).ask("Is that doxing?")
    assert answer.source_line == "Source: Doxing, page 9."


def test_gpt_oss_native_citations_are_understood():
    text = "It is vandalism【5】. See also 【4†L1-L3】 and [2, 3]."
    assert cited_numbers(text) == [5, 4, 2, 3]
    assert strip_citations(text) == "It is vandalism. See also and."
