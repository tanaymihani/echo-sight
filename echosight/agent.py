"""Tool-use answer mode: the LLM decides what to look up in the Code before it answers.

Instead of one fixed retrieve-then-generate step, the model gets two tools, `search_code` (the hybrid
retriever) and `read_section` (open a section by its number in the table of contents, which is in the
system prompt, as in STAIR), and calls them until it can answer. Passages are numbered as the tools
return them, so the final answer cites them exactly like the standard mode.
"""

import json
import time
from collections.abc import Callable

from echosight.index import load_sections
from echosight.llm import LLM
from echosight.polish import polished
from echosight.prompts import AGENT_PROMPT, REFUSAL
from echosight.rag import Answer, cited_numbers, condense, is_refusal
from echosight.retrieval import Hit, Retriever
from echosight.toc import number_sections

MAX_TOOL_ROUNDS = 3          # after this the model must answer with what it has
SEARCH_PASSAGES = 4          # search_code returns this many: a model that can search again needs fewer at once
SECTION_PASSAGES = 6         # read_section returns at most this many passages of a long section, and says so


def tool_schemas(section_numbers: list[str]) -> list[dict]:
    return [
        {"type": "function", "function": {
            "name": "search_code",
            "description": "Search the Code of Student Conduct and return the most relevant passages, "
                           "each with a number to cite, its section and its page.",
            "parameters": {"type": "object", "additionalProperties": False, "required": ["query"],
                           "properties": {"query": {"type": "string",
                                                    "description": "What to look for, in the words a policy would use."}}},
        }},
        {"type": "function", "function": {
            "name": "read_section",
            "description": "Read one section of the Code by its number in the table of contents.",
            "parameters": {"type": "object", "additionalProperties": False, "required": ["number"],
                           "properties": {"number": {"type": "string", "enum": section_numbers,
                                                     "description": "Section number, e.g. 6.3.3"}}},
        }},
    ]


def toc_text() -> str:
    from echosight.document import spoken_title
    sections = list(load_sections())
    return "\n".join(f"{n} {spoken_title(s.title)}" for n, s in zip(number_sections(sections), sections))


class Agent:
    def __init__(self, retriever: Retriever | None = None, llm: LLM | None = None):
        self.retriever = retriever or Retriever()
        self.llm = llm or LLM()
        sections = list(load_sections())
        self.numbers = number_sections(sections)
        self.section_paths = {n: s.path for n, s in zip(self.numbers, sections)}
        self.system = AGENT_PROMPT.format(toc=toc_text())
        self.tools = tool_schemas(self.numbers)

    def _run_tool(self, name: str, args: dict, passages: list[Hit],
                  section_limit: int | None = SECTION_PASSAGES) -> str:
        notes = []
        if name == "search_code" and str(args.get("query") or "").strip():
            found = self.retriever.search(str(args["query"])[:300], SEARCH_PASSAGES)
        elif name == "read_section" and str(args.get("number")) in self.section_paths:
            number = str(args["number"])
            section = [Hit(c, 1.0) for c in self.retriever.chunks if c.path == self.section_paths[number]]
            found = section[:section_limit]
            if len(found) < len(section):
                notes.append(f"only the first {len(found)} of this section's {len(section)} passages; "
                             "use search_code to find the rest")
            inside = [n for n in self.section_paths if n.rpartition(".")[0] == number]
            if inside:
                notes.append(f"only the start of section {number}, which goes on in {' to '.join(dict.fromkeys((inside[0], inside[-1])))}")
        else:
            return json.dumps({"error": f"unknown tool or section, or no query: {name} {args}"})
        known = {p.chunk.id: n for n, p in enumerate(passages, 1)}
        results = []
        for hit in found:
            if hit.chunk.id not in known:
                passages.append(hit)
                known[hit.chunk.id] = len(passages)
            results.append({"number": known[hit.chunk.id], "section": hit.chunk.breadcrumb,
                            "page": hit.chunk.page, "text": hit.chunk.text})
        if not results and not notes:
            notes = ["nothing found"]
        return json.dumps({"passages": results, "note": "; ".join(notes)} if notes else {"passages": results})

    def ask(self, question: str, on_text: Callable[[str], None] | None = None, history: list[tuple[str, str]] | None = None,
            on_question: Callable[[str], None] | None = None) -> Answer:
        start = time.perf_counter()
        query = condense(self.llm, question, history) if history else question
        if on_question:
            on_question(query)
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": query}]
        passages: list[Hit] = []
        tokens, tool_s, calls, prompt_tokens, completion_tokens = 0, 0.0, [], 0, 0
        for round_ in range(MAX_TOOL_ROUNDS + 1):
            final = round_ == MAX_TOOL_ROUNDS
            message, used = self.llm.complete(messages, tools=self.tools, tool_choice="none" if final else "auto")
            tokens += used
            prompt_used, completion_used = getattr(self.llm, "last_usage", (0, 0))
            prompt_tokens, completion_tokens = prompt_tokens + prompt_used, completion_tokens + completion_used
            if not message.tool_calls or final:
                break
            messages.append({"role": "assistant", "content": message.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                            for c in message.tool_calls]})
            for call in message.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                if not isinstance(args, dict):      # valid JSON, but null or a bare string
                    args = {}
                t = time.perf_counter()
                result = self._run_tool(call.function.name, args, passages)
                tool_s += time.perf_counter() - t
                calls.append({"tool": call.function.name, "args": args})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        text = polished((message.content or "").strip(), query) or REFUSAL
        if on_text:
            on_text(text)
        cited = [passages[n - 1] for n in cited_numbers(text) if 0 < n <= len(passages)]
        total = time.perf_counter() - start
        return Answer(question, text, passages, cited, refused=is_refusal(text), tokens=tokens,
                      prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, tool_calls=calls,
                      timings={"retrieval_s": tool_s, "llm_s": total - tool_s, "ttft_s": None, "total_s": total})
