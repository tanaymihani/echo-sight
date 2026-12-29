"""LangGraph multi-agent answer mode: planner -> tools -> answerer -> verifier, with a bounded retry loop.

    planner   decides what to look up: search queries and/or section numbers from the table of contents
    tools     runs the existing search_code / read_section tools (echosight/agent.py), numbering passages
              exactly like the tool-calling agent so citations stay comparable
    answerer  drafts an answer from the numbered passages with the standard prompt, or the standard REFUSAL
    verifier  a deterministic citation check, then a short LLM check that each sentence is supported

Verifier pass -> END. Verifier fail with iteration < max_iterations -> back to the planner with the
verifier's notes. Otherwise -> abstain with REFUSAL. Hard caps on graph steps, tool calls and tokens send
the graph to abstain and record which cap fired.
"""

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from echosight.agent import Agent, toc_text
from echosight.llm import LLM
from echosight.polish import polished
from echosight.prompts import PASSAGE_TEMPLATE, REFUSAL, SYSTEM_PROMPT, USER_TEMPLATE
from echosight.rag import Answer, cited_numbers, condense, is_refusal, is_standard_refusal
from echosight.retrieval import Hit, Retriever

# Groq list prices for openai/gpt-oss-120b (console.groq.com/docs/models, read 2026-12-17), USD per token.
# The free tier costs nothing; these give the pay-as-you-go equivalent.
PRICE_PER_TOKEN = {"prompt": 0.33 / 1e6, "completion": 0.71 / 1e6}

PLANNER_PROMPT = """You plan lookups for Echo-Sight, which answers questions about Northeastern \
University's Code of Student Conduct using only the Code.

Decide what to look up for the question: at most 2 search queries for search_code, in the words a \
policy would use, and at most 1 section number from the table of contents below for read_section, \
only when one section clearly covers the question.{retry}

Reply with JSON only, for example: {{"searches": ["medical amnesty for calling for help"], "sections": ["6.3.3"]}}

### Table of Contents
{toc}"""

RETRY_NOTE = """

A previous attempt failed review: {notes}
Earlier lookups: {earlier}. Plan different lookups, for example other wording or a section from the \
table of contents."""

VERIFIER_PROMPT = """You review an answer written from numbered passages of Northeastern University's \
Code of Student Conduct.

Passages:
{passages}

Answer:
{answer}

Check every sentence of the answer: the passages it cites by number must support it, and a sentence \
without a number must be supported by some passage. Reply with JSON only: \
{{"supported": true or false, "problems": ["one short line per unsupported sentence"]}}"""

ANSWERER_RETRY = "\n\nA reviewer rejected an earlier answer to this question: {notes} Avoid that problem."

_SENTENCES = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class GraphCaps:
    max_iterations: int = 2      # retries after a failed verification
    max_steps: int = 14          # node executions per question (3 full rounds take 12)
    max_tool_calls: int = 9      # search_code + read_section calls per question
    max_tokens: int = 20000      # prompt + completion tokens per question


class GraphState(TypedDict, total=False):
    question: str
    plan: list[dict]             # [{"tool": "search_code" | "read_section", "args": {...}}]
    passages: list[Hit]          # retrieved so far; passage n is passages[n - 1]
    draft: str
    first_draft: str
    verdict: str                 # "pass" | "fail"
    notes: str
    iteration: int               # retries so far
    tokens: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    tool_calls: int
    new_passages: int            # passages the last tools round added
    steps: int
    cap: str | None              # which cap fired, if any
    final: str
    abstained: bool
    trace: list[dict]            # one event per node
    tool_log: list[dict]         # tool name, arguments and the passage numbers it returned
    verdicts: list[dict]         # verifier verdict and reasons per round


def route_after_verifier(state: GraphState, caps: GraphCaps = GraphCaps()) -> Literal["end", "retry", "abstain"]:
    if state.get("verdict") == "pass":          # a verified answer is kept, even if checking it crossed a cap
        return "end"
    if state.get("cap"):
        return "abstain"
    return "retry" if state.get("iteration", 0) < caps.max_iterations else "abstain"


def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def as_list(value) -> list:
    """A list field of a model's JSON reply. A bare string counts as one item, anything else as none."""
    return value if isinstance(value, list) else [value] if isinstance(value, str) else []


def as_bool(value) -> bool | None:
    """A true/false field of a model's JSON reply (the string "false" counts), or None if it is neither."""
    return {"true": True, "false": False}.get(str(value).strip().lower())


def deterministic_check(draft: str, n_passages: int) -> list[str]:
    """Problems found by code alone: citations to passages that weren't retrieved, or no citations at all.

    Inside the graph a refusal means the exact sentence from the prompt, as in the evaluated runs. Any other
    wording cites nothing, so it fails here and gets another look."""
    if is_standard_refusal(draft):
        return []
    cited = cited_numbers(draft)
    problems = [f"cites passage {n}, but only {n_passages} passages were retrieved"
                for n in cited if not 0 < n <= n_passages]
    if not cited:
        problems.append("the answer cites no passage")
    return problems


def uncited_sentences(draft: str) -> list[str]:
    """Sentences of more than three words that cite no passage (flagged, and checked by the LLM step)."""
    if is_standard_refusal(draft):
        return []
    return [s for s in _SENTENCES.split(draft.strip()) if len(s.split()) > 3 and not cited_numbers(s)]


class GraphAgent:
    def __init__(self, retriever: Retriever | None = None, llm: LLM | None = None, caps: GraphCaps = GraphCaps()):
        self.llm = llm or LLM()
        self.tools = Agent(retriever, self.llm)        # the existing tools and passage numbering
        self.retriever = self.tools.retriever
        self.caps = caps
        self.toc = toc_text()
        self.graph = self._build()

    # ---- bookkeeping ---------------------------------------------------------------------------
    def _usage(self, state: GraphState, prompt: int, completion: int) -> dict:
        tokens = state.get("tokens", 0) + prompt + completion
        update = {"tokens": tokens,
                  "prompt_tokens": state.get("prompt_tokens", 0) + prompt,
                  "completion_tokens": state.get("completion_tokens", 0) + completion,
                  "cost_usd": state.get("cost_usd", 0.0) + prompt * PRICE_PER_TOKEN["prompt"]
                  + completion * PRICE_PER_TOKEN["completion"]}
        if tokens > self.caps.max_tokens and not state.get("cap"):
            update["cap"] = "max_tokens"
        return update

    def _enter(self, state: GraphState, node: str, **details) -> dict:
        steps = state.get("steps", 0) + 1
        update = {"steps": steps, "trace": state.get("trace", []) + [{"node": node, **details}]}
        if steps > self.caps.max_steps and not state.get("cap"):
            update["cap"] = "max_steps"
        return update

    def _chat(self, state: GraphState, messages: list[dict], json_mode: bool = False, max_tokens: int = 800):
        completion = self.llm.chat(messages, json_mode=json_mode, max_tokens=max_tokens, temperature=0 if json_mode else None)
        return completion.text, self._usage(state, completion.prompt_tokens, completion.completion_tokens)

    # ---- nodes ---------------------------------------------------------------------------------
    def planner(self, state: GraphState) -> dict:
        update = self._enter(state, "planner")
        if update.get("cap") or state.get("cap"):
            return update
        retrying = bool(state.get("notes"))
        retry = RETRY_NOTE.format(notes=state["notes"], earlier=json.dumps(state.get("plan", []))) if retrying else ""
        messages = [{"role": "system", "content": PLANNER_PROMPT.format(retry=retry, toc=self.toc)},
                    {"role": "user", "content": state["question"]}]
        text, usage = self._chat({**state, **update}, messages, json_mode=True, max_tokens=600)
        reply = parse_json(text)
        plan = [{"tool": "search_code", "args": {"query": str(q)[:200]}}
                for q in as_list(reply.get("searches"))[:2] if isinstance(q, str) and q.strip()]
        plan += [{"tool": "read_section", "args": {"number": str(n)}}
                 for n in as_list(reply.get("sections"))[:1] if str(n) in self.tools.section_paths]
        if not plan:                                   # an unusable plan still searches the question itself
            plan = [{"tool": "search_code", "args": {"query": state["question"][:200]}}]
        update.update(usage, plan=plan, iteration=state.get("iteration", 0) + (1 if retrying else 0))
        update["trace"][-1]["plan"] = plan
        return update

    def tools_node(self, state: GraphState) -> dict:
        update = self._enter(state, "tools")
        if update.get("cap") or state.get("cap"):
            return update
        passages = list(state.get("passages", []))
        calls, log = state.get("tool_calls", 0), list(state.get("tool_log", []))
        for step in state.get("plan", []):
            if calls >= self.caps.max_tool_calls:
                update["cap"] = "max_tool_calls"
                break
            result = json.loads(self.tools._run_tool(step["tool"], step["args"], passages))
            calls += 1
            log.append({"tool": step["tool"], "args": step["args"],
                        "passages": [p["number"] for p in result.get("passages", [])]})
        update.update(passages=passages, tool_calls=calls, tool_log=log,
                      new_passages=len(passages) - len(state.get("passages", [])))
        return update

    def answerer(self, state: GraphState) -> dict:
        update = self._enter(state, "answerer")
        if update.get("cap") or state.get("cap"):
            return update
        passages = state.get("passages", [])
        if not passages:
            draft, usage = REFUSAL, {}
        elif state.get("iteration", 0) and is_standard_refusal(state.get("draft", "")) and not state.get("new_passages"):
            draft, usage = state["draft"], {}           # the retry found nothing new: the refusal stands
            update["trace"][-1]["skipped"] = "no new passages"
        else:
            text = "\n\n".join(PASSAGE_TEMPLATE.format(n=n, breadcrumb=h.chunk.breadcrumb, page=h.chunk.page,
                                                       text=h.chunk.text) for n, h in enumerate(passages, 1))
            user = USER_TEMPLATE.format(passages=text, question=state["question"])
            if state.get("notes"):
                user += ANSWERER_RETRY.format(notes=state["notes"])
            draft, usage = self._chat({**state, **update}, [{"role": "system", "content": SYSTEM_PROMPT},
                                                            {"role": "user", "content": user}])
            draft = polished(draft.strip(), state["question"]) or REFUSAL
        update.update(usage, draft=draft)
        if not state.get("first_draft"):
            update["first_draft"] = draft
        return update

    def verifier(self, state: GraphState) -> dict:
        update = self._enter(state, "verifier")
        if update.get("cap") or state.get("cap"):
            return update
        draft, passages = state.get("draft", ""), state.get("passages", [])
        problems, llm_checked, usage = deterministic_check(draft, len(passages)), False, {}
        if is_standard_refusal(draft):
            # Nothing to verify, but a refusal on the first round may be a retrieval miss: look again once.
            if state.get("iteration", 0) == 0:
                problems = ["the passages found did not answer the question"]
        elif not problems:
            text = "\n\n".join(f"[{n}] {h.chunk.text}" for n, h in enumerate(passages, 1))
            request = [{"role": "user", "content": VERIFIER_PROMPT.format(passages=text, answer=draft)}]
            for max_tokens in (500, 1000):              # an unusable reply, e.g. cut off, is asked for once more
                reply, used = self._chat({**state, **update, **usage}, request, json_mode=True, max_tokens=max_tokens)
                usage = {**usage, **used}
                verdict = parse_json(reply)
                supported = as_bool(verdict.get("supported"))
                if supported is not None:
                    break
            llm_checked = supported is not None
            if not supported:                           # an answer that could not be checked does not pass
                problems = [str(p) for p in as_list(verdict.get("problems")) if p][:3] or [
                    "a claim is not supported" if llm_checked else "the answer could not be checked"]
        passed = not problems
        record = {"round": state.get("iteration", 0), "verdict": "pass" if passed else "fail",
                  "reasons": problems, "uncited": uncited_sentences(draft), "llm_checked": llm_checked}
        update.update(usage, verdict=record["verdict"], notes="; ".join(problems),
                      verdicts=state.get("verdicts", []) + [record])
        return update

    def finish(self, state: GraphState) -> dict:
        update = self._enter(state, "finish")
        update.pop("cap", None)                        # a verified answer is kept even on the last step
        return {**update, "final": state["draft"], "abstained": False}

    def abstain(self, state: GraphState) -> dict:
        update = self._enter(state, "abstain", cap=state.get("cap"))
        update.pop("cap", None)                        # keep the cap that sent us here, not a new one
        return {**update, "final": REFUSAL, "abstained": True}

    def _build(self):
        graph = StateGraph(GraphState)
        for name, node in (("planner", self.planner), ("tools", self.tools_node), ("answerer", self.answerer),
                           ("verifier", self.verifier), ("finish", self.finish), ("abstain", self.abstain)):
            graph.add_node(name, node)
        graph.add_edge(START, "planner")
        for node, nxt in (("planner", "tools"), ("tools", "answerer"), ("answerer", "verifier")):
            graph.add_conditional_edges(node, lambda s, nxt=nxt: "abstain" if s.get("cap") else nxt,
                                        {nxt: nxt, "abstain": "abstain"})
        graph.add_conditional_edges("verifier", lambda s: route_after_verifier(s, self.caps),
                                    {"end": "finish", "retry": "planner", "abstain": "abstain"})
        graph.add_edge("finish", END)
        graph.add_edge("abstain", END)
        return graph.compile()

    # ---- public API, same shape as EchoSight.ask and Agent.ask ---------------------------------
    def ask(self, question: str, on_text: Callable[[str], None] | None = None,
            history: list[tuple[str, str]] | None = None) -> Answer:
        start = time.perf_counter()
        query = condense(self.llm, question, history) if history else question
        state = self.graph.invoke({"question": query, "iteration": 0, "trace": [], "passages": []},
                                  {"recursion_limit": 4 * self.caps.max_steps})
        text = state.get("final") or REFUSAL
        if on_text:
            on_text(text)
        passages = state.get("passages", [])
        cited = [passages[n - 1] for n in cited_numbers(text) if 0 < n <= len(passages)]
        total = time.perf_counter() - start
        answer = Answer(question, text, passages, cited, refused=is_refusal(text), tokens=state.get("tokens", 0),
                        prompt_tokens=state.get("prompt_tokens", 0),
                        completion_tokens=state.get("completion_tokens", 0),
                        timings={"retrieval_s": None, "ttft_s": None, "total_s": total})
        answer.tool_calls = state.get("tool_log", [])
        answer.graph = {
            "nodes": [e["node"] for e in state.get("trace", [])],
            "plans": [e.get("plan") for e in state.get("trace", []) if e["node"] == "planner"],
            "tool_calls": state.get("tool_log", []),
            "passage_ids": [h.chunk.id for h in passages],
            "verdicts": state.get("verdicts", []),
            "iterations": state.get("iteration", 0),
            "cap": state.get("cap"),
            "abstained": state.get("abstained", False),
            "first_draft": state.get("first_draft", ""),
            "tokens": state.get("tokens", 0),
            "prompt_tokens": answer.prompt_tokens,
            "completion_tokens": answer.completion_tokens,
            "cost_usd": state.get("cost_usd", 0.0),
            "latency_s": total,
        }
        return answer


def trace_line(question_id: str, question: str, answer: Answer) -> dict:
    """One JSONL trace record per question: node sequence, tool calls, passage ids, verdicts, tokens, latency."""
    return {"id": question_id, "question": question, **answer.graph}
