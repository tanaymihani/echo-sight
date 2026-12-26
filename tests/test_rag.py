from types import SimpleNamespace

import httpx
import openai

from echosight.chunking import Chunk
from echosight.document import spoken_title
from echosight.llm import Completion
from echosight.prompts import REFUSAL
from echosight.rag import (AnswerOnly, EchoSight, answer_only, as_rule, build_messages, cited_numbers, condense,
                           is_refusal, is_standard_refusal, strip_citations)
from echosight.retrieval import BM25Index, Hit, rrf, tokenize


def chunk(i, section="DOXING", text="Publishing personal identifying information."):
    return Chunk(f"c{i}", text, section, ("Standards of Conduct", section), 9)


def test_rrf_rewards_agreement():
    fused = [doc for doc, _ in rrf([[1, 2, 3], [3, 1, 4]])]
    assert fused[:2] == [1, 3]
    assert set(fused) == {1, 2, 3, 4}


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Filing the appeals") == tokenize("file an appeal")
    assert "the" not in tokenize("the hearing")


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
        self.text, self.calls, self.cfg = text, 0, SimpleNamespace(provider="groq")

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


class Rewriter:
    """An LLM that answers a rewriting prompt with `rule` and any other prompt with an answer."""
    def __init__(self, rule):
        self.rule, self.prompts, self.cfg = rule, [], SimpleNamespace(provider="groq")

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


REPLIES = {     # what the model writes: what the student hears
    "FACTS: five days; in writing.\n\nANSWER: You have five days [1]. Write it down.": "You have five days [1]. Write it down.",
    "**FACTS:** five days\n**ANSWER:** Five days.": "Five days.",
    "You have five days [1].": "You have five days [1].",
    "Five days.\n\nFACTS: five days; in writing.": "Five days.",
    "I couldn't find that.\n\nFACTS: none\nANSWER: I couldn't find that.": "I couldn't find that.",
    "Facts are listed in the letter.\nAnswers come later.": "Facts are listed in the letter.\nAnswers come later.",
    "FACTS: five days": "",
    "No": "No",
}


def test_only_the_answer_is_spoken_however_the_stream_is_cut():
    for reply, heard in REPLIES.items():
        assert answer_only(reply) == heard
        for size in range(1, 12):
            parts = []
            stream = AnswerOnly(parts.append)
            for start in range(0, len(reply), size):
                stream.feed(reply[start: start + size])
            stream.finish()
            assert "".join(parts).strip() == heard


def test_a_small_offline_model_lists_facts_first_and_never_says_them():
    llm = FakeLLM("FACTS: doxing is publishing private details\nANSWER: Doxing is publishing private details [1].")
    llm.cfg.provider = "ollama"
    heard = []
    answer = EchoSight(FakeRetriever(score=0.9), llm).ask("What is doxing?", on_text=heard.append)
    assert "".join(heard) == answer.text == "Doxing is publishing private details [1]."
    assert [h.chunk.id for h in answer.cited] == ["c0"]
    llm.text, heard[:] = "FACTS: nothing about that", []
    answer = EchoSight(FakeRetriever(score=0.9), llm).ask("What is the Wi-Fi password?", on_text=heard.append)
    assert answer.refused and "".join(heard) == answer.text == REFUSAL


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
