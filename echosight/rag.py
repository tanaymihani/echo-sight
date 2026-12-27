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


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    passages = "\n\n".join(
        PASSAGE_TEMPLATE.format(n=i, breadcrumb=h.chunk.breadcrumb, page=h.chunk.page, text=h.chunk.text)
        for i, h in enumerate(hits, 1))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(passages=passages, question=question)}]


def condense(llm: LLM, question: str, history: list[tuple[str, str]]) -> str:
    """Rewrite a follow-up ("what about a second offense?") as a standalone question, for every answer mode."""
    turns = "\n".join(f"User: {q}\nAssistant: {strip_citations(a)}" for q, a in history[-3:])
    prompt = CONDENSE_PROMPT.format(history=turns, question=question)
    return llm.chat([{"role": "user", "content": prompt}], max_tokens=400, temperature=0).text or question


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
        return f"{strip_citations(self.text)} {self.source_line}".strip()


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

        completion = self.llm.chat(build_messages(query, hits), on_text=on_text)
        cited = [hits[n - 1] for n in cited_numbers(completion.text) if 0 < n <= len(hits)]
        timings.update(ttft_s=completion.ttft_s, llm_s=completion.total_s,
                       total_s=time.perf_counter() - start)
        return Answer(question, completion.text, hits, cited, refused=is_refusal(completion.text),
                      timings=timings, tokens=completion.prompt_tokens + completion.completion_tokens,
                      prompt_tokens=completion.prompt_tokens, completion_tokens=completion.completion_tokens, rule=rule)
