"""Retrieval-augmented answering: retrieve, gate on retrieval confidence, generate with citations."""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from openai import OpenAIError

from echosight.config import PROVIDERS
from echosight.index import load_sections
from echosight.llm import LLM
from echosight.prompts import (CONDENSE_PROMPT, FACTS_FIRST_PROMPT, PASSAGE_TEMPLATE, REFUSAL, RULE_PROMPT,
                               SYSTEM_PROMPT, USER_TEMPLATE)
from echosight.retrieval import Hit, Retriever

# [2], [1, 3], and gpt-oss's native style 【2】 or 【2†L1-L4】
_CITATION = re.compile(r"\s*[\[【](\d+(?:\s*,\s*\d+)*)(?:†[^\]】]*)?[\]】]")


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text).strip()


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


class AnswerOnly:
    """Passes on only the part of a streamed reply that is meant to be heard.

    With the FACTS_FIRST_PROMPT the model writes a "FACTS:" line and then an "ANSWER:" line. Everything from FACTS: on is
    held back until ANSWER: comes. A reply without these labels passes through from its first word, and a reply that
    answers first and lists its facts afterwards ends where they begin."""
    LABELS = ("FACTS:", "ANSWER:")

    def __init__(self, on_text: Callable[[str], None]):
        self.on_text, self.speaking = on_text, True
        self.start = ""               # the start of a line, kept while it may still turn into a label; None after that
        self.after_label = False      # nothing said yet since the label
        self.said = self.over = False

    def feed(self, delta: str) -> None:
        for part in delta.splitlines(keepends=True):
            if self.start is not None:
                self.start += part
                head = self.start.lstrip(" *")
                if any(label.startswith(head) and head != label for label in self.LABELS):
                    continue
                label = next((label for label in self.LABELS if head.startswith(label)), None)
                part, self.start = head[len(label):] if label else self.start, None
                if label:
                    self.speaking, self.after_label = label == "ANSWER:", True
                    self.over = self.over or (label == "FACTS:" and self.said)
            if self.after_label:
                part = part.lstrip(" *")
                self.after_label = not part
            if self.speaking and part and not self.over:
                self.on_text(part)
                self.said = self.said or bool(part.strip())
            if part.endswith("\n"):
                self.start = ""

    def finish(self) -> None:
        """The reply is over, so a line start that was still kept is no label."""
        if self.start and self.speaking and not self.over:
            self.on_text(self.start)


def answer_only(text: str) -> str:
    parts: list[str] = []
    stream = AnswerOnly(parts.append)
    stream.feed(text)
    stream.finish()
    return "".join(parts).strip()


def build_messages(question: str, hits: list[Hit], facts_first: bool = False) -> list[dict]:
    passages = "\n\n".join(
        PASSAGE_TEMPLATE.format(n=i, breadcrumb=h.chunk.breadcrumb, page=h.chunk.page, text=h.chunk.text)
        for i, h in enumerate(hits, 1))
    return [{"role": "system", "content": FACTS_FIRST_PROMPT if facts_first else SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(passages=passages, question=question)}]


def condense(llm: LLM, question: str, history: list[tuple[str, str]]) -> str:
    """Rewrite a follow-up ("what about a second offense?") as a standalone question, for every answer mode."""
    turns = "\n".join(f"User: {q}\nAssistant: {strip_citations(a)}" for q, a in history[-3:])
    prompt = CONDENSE_PROMPT.format(history=turns, question=question)
    return llm.chat([{"role": "user", "content": prompt}], max_tokens=400, temperature=0).text or question


def as_rule(llm: LLM, question: str) -> str | None:
    """The rule that would settle the question, guessed in the Code's own wording, to search with next to the question.

    The guess may be wrong and is never shown to the answering model. None when the model gives nothing usable or cannot
    be reached: the search then has only the question."""
    titles = "\n".join(dict.fromkeys(section.path[-1] for section in load_sections()))
    prompt = RULE_PROMPT.format(titles=titles, question=question)
    try:
        rule = llm.chat([{"role": "user", "content": prompt}], max_tokens=400, temperature=0).text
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
        return f"{strip_citations(self.text)} {self.source_line}".strip()


class EchoSight:
    def __init__(self, retriever: Retriever | None = None, llm: LLM | None = None):
        self.retriever = retriever or Retriever()
        self.llm = llm or LLM()
        self.rewriter = self.llm.small() if getattr(self.retriever.cfg, "rewrite", False) else None
        self.facts_first = PROVIDERS.get(self.llm.cfg.provider, {}).get("facts_first", False)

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

        stream = AnswerOnly(on_text) if on_text and self.facts_first else None
        completion = self.llm.chat(build_messages(query, hits, self.facts_first), on_text=stream.feed if stream else on_text)
        text = completion.text
        if self.facts_first:
            text = answer_only(completion.text)
            if stream:
                stream.finish()
            if not text:                      # it listed facts and never answered
                text = REFUSAL
                if on_text:
                    on_text(text)
        cited = [hits[n - 1] for n in cited_numbers(text) if 0 < n <= len(hits)]
        timings.update(ttft_s=completion.ttft_s, llm_s=completion.total_s,
                       total_s=time.perf_counter() - start)
        return Answer(question, text, hits, cited, refused=is_refusal(text),
                      timings=timings, tokens=completion.prompt_tokens + completion.completion_tokens,
                      prompt_tokens=completion.prompt_tokens, completion_tokens=completion.completion_tokens, rule=rule)
