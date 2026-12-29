"""Retrieval-augmented answering: retrieve, gate on retrieval confidence, generate with citations."""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from openai import OpenAIError

from echosight.index import load_sections
from echosight.llm import LLM
from echosight.prompts import (CONDENSE_PROMPT, PASSAGE_TEMPLATE, REFUSAL, RULE_PROMPT, SYSTEM_PROMPT,
                               USER_TEMPLATE)
from echosight.retrieval import MAIN_TOPICS, Hit, Retriever, common_words, tokenize

# [2], [1, 3], and gpt-oss's native style 【2】 or 【2†L1-L4】
_CITATION = re.compile(r"\s*[\[【](\d+(?:\s*,\s*\d+)*)(?:†[^\]】]*)?[\]】]")


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text).strip()


_WEB_ADDRESS = re.compile(r"(?:https?://(?:www\.)?|www\.)([\w-]+(?:\.[\w-]+)+)(?:/(?:[^\s)]*[^\s).,;:!?])?)?")


def as_heard(text: str) -> str:
    """An answer as it is read out: no citation numbers, and of a web address only the site's name.

    The address of the page for reporting an incident takes 10 seconds to say, its site 2. All of it is still printed."""
    return _WEB_ADDRESS.sub(r"\1", strip_citations(text))


def cited_numbers(text: str) -> list[int]:
    numbers = []
    for group in _CITATION.findall(text):
        numbers += [int(n) for n in re.split(r"\s*,\s*", group)]
    return list(dict.fromkeys(numbers))


# The same sentence with the document's name shortened, which models sometimes write ("in the Code of Conduct").
_NEAR_REFUSAL = re.compile(r"\bi (?:couldn't|could not|can't|cannot) find (?:that|this|it) in the code\b")


def is_standard_refusal(text: str) -> bool:
    """True if the text holds the refusal sentence exactly as the prompt words it."""
    return REFUSAL.lower().rstrip(".") in text.replace("’", "'").lower()


def is_refusal(text: str) -> bool:
    """True if the text holds the refusal sentence, exactly or with the document's name shortened."""
    return is_standard_refusal(text) or bool(_NEAR_REFUSAL.search(text.replace("’", "'").lower()))


# "Yes, you may not prop the door open." The "not" comes before any side clause ("if", "who", a comma), so the main statement is a no.
_YES_BUT_NO = re.compile(r"\s*yes\b[,.:]?\s+(?=(?:(?!\b(?:if|because|unless|but|who|that|which|while|provided|as long as)\b)[^,;:.!?])*?"
                         r"(?:\b(?:not|cannot)\b|n['’]t\b))", re.I)


def without_false_yes(text: str) -> str:
    """Models sometimes open with "Yes" and then say no, and a listener hears the "Yes" first. The rest is true without it."""
    opening = _YES_BUT_NO.match(text)
    return text[opening.end()].upper() + text[opening.end() + 1:] if opening else text


# "The passages provided do not say", "this passage", "as listed in passage [5]"
_PASSAGES = re.compile(r"\b(?:(?P<all>(?:the|these|those|your)\s+(?:specific\s+)?passages(?:\s+(?:provided|given)\b)?)"
                       r"|(?:the\s+)?passages?(?:\s+(?:\d+|one|two|three|four|five|six|seven|eight)\b|(?=\s*[\[【]\d))"
                       r"|(?P<this>(?:the|this|that)\s+passage(?!\s+of\b)))\b", re.I)
# "Office of Student Conduct and Community Relations". It is the Office of Student Conduct and Conflict Resolution.
_INVENTED_OFFICE = re.compile(r"(\bOffice (?:of|for) (?:the )?Student Conduct (?:and|&) )Community \w+", re.I)
# The end of a text that may still grow into one of them: "the ", "these pass", "the passages pro", "passage [", "Community Rel"
_UNFINISHED = re.compile(r"(?:\b(?:the|these|those|your|this|that)\s+(?:specific\s+)?(?:passages?\s*[\[【]?)?\w*"
                         r"|\bpassages?\s*[\[【]?\w*|\bcommunity\s+\w*|\w+)$", re.I)


def without_passages(text: str) -> str:
    """Models talk about "the passages" they were given. A listener has never heard of them."""
    def plain(match: re.Match) -> str:
        words = "the parts of the Code I found" if match["all"] else "this part of the Code" if match["this"] else "the Code"
        before = text[:match.start()].rstrip()
        return words if before and before[-1] not in ".!?]】" else words[0].upper() + words[1:]
    return _PASSAGES.sub(plain, text)


def polished(text: str) -> str:
    """A model's answer without three habits that mislead a listener. The third is an office that does not exist."""
    return _INVENTED_OFFICE.sub(r"\1Conflict Resolution", without_passages(without_false_yes(text)))


class Polish:
    """Streams an answer on, polished. Holds back only what can still change: a "Yes" at the start, and an unfinished phrase."""

    def __init__(self, on_text: Callable[[str], None]):
        self.on_text, self.text, self.sent = on_text, "", 0

    def feed(self, delta: str) -> None:
        self.text += delta
        start = self.text.lstrip().lower()
        if (start.startswith("yes") or "yes".startswith(start)) and not re.search(r"[.!?]\s", start[len("yes. "):]):
            return
        unfinished = _UNFINISHED.search(self.text)
        self._send(self.text[:unfinished.start()] if unfinished else self.text)

    def flush(self) -> None:
        self._send(self.text)

    def _send(self, ready: str) -> None:
        new = polished(ready)[self.sent:]
        if new:
            self.on_text(new)
            self.sent += len(new)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    passages = "\n\n".join(
        PASSAGE_TEMPLATE.format(n=i, breadcrumb=h.chunk.breadcrumb, page=h.chunk.page, text=h.chunk.text)
        for i, h in enumerate(hits, 1))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(passages=passages, question=question)}]


def reword(llm: LLM, question: str, history: list[tuple[str, str]]) -> str:
    """Rewrite a follow-up ("what about a second offense?") as a standalone question."""
    turns = "\n".join(f"User: {q}\nAssistant: {strip_citations(a)}" for q, a in history[-3:])
    prompt = CONDENSE_PROMPT.format(history=turns, question=question)
    return llm.chat([{"role": "user", "content": prompt}], max_tokens=400, temperature=0).text


def condense(llm: LLM, question: str, history: list[tuple[str, str]]) -> str:
    """The question that is searched for and answered, in every answer mode: reworded if it needs the conversation, else as asked.

    Models reword every question, also one about something new, and then a little less of the text it needs is found
    (eval/conversation_eval.py). So the new wording counts only if it brings in what the conversation is about, like "packages"
    for "it". Words that are all over the Code don't show that, except its main topics when an earlier question or the last answer
    named them, like "the hearing" for "that"."""
    reworded, recent = reword(llm, question, history), history[-3:]
    said = set(tokenize(" ".join(text for turn in recent for text in turn)))
    topics = MAIN_TOPICS.intersection(tokenize(" ".join([*(asked for asked, _ in recent), recent[-1][1]])))
    borrowed = (((said - common_words()) | topics) & set(tokenize(reworded))) - set(tokenize(question))
    return reworded if any(len(word) > 1 for word in borrowed) else question      # one letter: the "t" of "can't", a citation


def rule_messages(question: str) -> list[dict]:
    titles = "\n".join(dict.fromkeys(section.path[-1] for section in load_sections()))
    return [{"role": "user", "content": RULE_PROMPT.format(titles=titles, question=question)}]


def as_rule(llm: LLM, question: str) -> str | None:
    """The rule that would settle the question, guessed in the Code's own wording, to search with next to the question.

    The guess may be wrong and is never shown to the answering model. None when the model gives nothing usable or cannot
    be reached: the search then has only the question."""
    try:
        rule = llm.chat(rule_messages(question), max_tokens=400, temperature=0).text
    except OpenAIError:
        return None
    return rule if rule and not rule.endswith("?") else None      # a copied question adds nothing


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    cited: list[Hit] = field(default_factory=list)
    refused: bool = False
    gated: bool = False           # refused by the retrieval-confidence gate, without calling the LLM
    timings: dict = field(default_factory=dict)
    tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rule: str | None = None       # the second wording the search used (see as_rule)

    @property
    def source_line(self) -> str:
        """Up to two distinct cited sections, e.g. 'Source: Medical Amnesty, page 8.'"""
        first: dict[str, str] = {}
        for hit in self.cited:
            first.setdefault(hit.chunk.section, hit.citation)
        sources = "; ".join(list(first.values())[:2])
        return f"Source: {sources}." if sources else ""

    @property
    def spoken(self) -> str:
        return f"{as_heard(self.text)} {self.source_line}".strip()


class EchoSight:
    def __init__(self, retriever: Retriever | None = None, llm: LLM | None = None):
        self.retriever = retriever or Retriever()
        self.llm = llm or LLM()
        self.rewriter = self.llm.small() if getattr(self.retriever.cfg, "rewrite", False) else None

    def read_ahead(self, wanted: Callable[[], bool] = lambda: False) -> None:
        """Offline: let the model read the fixed start of the rewriting prompt while nobody is waiting for it.

        Ollama can continue a prompt from the point where two earlier ones went separate ways, so it takes two short calls.
        Every question after them waits about 4 seconds less on an 8 GB laptop, for the same rewriting. Stops between the
        calls once `wanted` says that a question has come in."""
        if self.rewriter and self.llm.cfg.provider == "ollama":
            for question in ("Can I see an example?", "Where do I start?"):
                if not wanted():
                    self.rewriter.chat(rule_messages(question), max_tokens=1, temperature=0)

    def _out_of_scope(self, hits: list[Hit], timings: dict) -> bool:
        """Refuse before generation when retrieval is not confident (see RetrievalConfig)."""
        cfg, top = self.retriever.cfg, max((hit.score for hit in hits), default=0.0)
        if not self.retriever.reranker:
            return False
        if cfg.min_score is not None and top < cfg.min_score:
            return True
        routing, gate = getattr(self.retriever, "last_routing", None), getattr(cfg, "toc_gate_score", None)
        if routing is not None and gate is not None and top < gate:
            wait = time.perf_counter()
            try:
                routed = routing.result()      # only low-confidence queries wait for the ToC router
            except Exception:
                return False                   # a router outage must never cause a refusal
            finally:
                timings["toc_wait_s"] = time.perf_counter() - wait
            return not routed
        return False

    def ask(self, question: str, on_text: Callable[[str], None] | None = None,
            history: list[tuple[str, str]] | None = None) -> Answer:
        start = time.perf_counter()
        query = condense(self.llm, question, history) if history else question
        timings, rule = {}, None
        if self.rewriter:
            rewriting = time.perf_counter()
            rule = as_rule(self.rewriter, query)
            timings["rewrite_s"] = time.perf_counter() - rewriting
        hits = self.retriever.search(query, also=rule)
        timings["retrieval_s"] = self.retriever.last_timing["retrieval_s"]
        if self._out_of_scope(hits, timings):
            if on_text:
                on_text(REFUSAL)
            timings["total_s"] = time.perf_counter() - start
            return Answer(question, REFUSAL, hits, refused=True, gated=True, timings=timings, rule=rule)

        polish = Polish(on_text) if on_text else None
        completion = self.llm.chat(build_messages(query, hits), on_text=polish.feed if polish else None)
        if polish:
            polish.flush()
        text = polished(completion.text)
        cited = [hits[n - 1] for n in cited_numbers(text) if 0 < n <= len(hits)]
        timings.update(ttft_s=completion.ttft_s, llm_s=completion.total_s,
                       total_s=time.perf_counter() - start)
        return Answer(question, text, hits, cited, refused=is_refusal(text),
                      timings=timings, tokens=completion.prompt_tokens + completion.completion_tokens,
                      prompt_tokens=completion.prompt_tokens, completion_tokens=completion.completion_tokens, rule=rule)
