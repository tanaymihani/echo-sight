"""Which way of asking gets complete answers from the small offline model? Practice questions only.

    python eval/answer_variants.py passages --split dev2 --search words+vectors                  # no LLM
    python eval/answer_variants.py answer --split dev2 --search words+vectors --variant current october
    python eval/point_judge.py grade dev2.words+vectors.current dev2.words+vectors.october --split dev2

Passages are searched once and saved, so every variant gets exactly the same ones and the search models need not
share an 8 GB laptop with the language model. A variant's extra steps are part of its time.
"""

import argparse
import json
import re
import time

from common import NEW_RESULTS, load_questions
from e2e_eval import append_jsonl, load_jsonl

from echosight.config import LLMConfig
from echosight.llm import LLM, LOCAL_REFRESH_EVERY
from echosight.prompts import PASSAGE_TEMPLATE, REFUSAL, SYSTEM_PROMPT, USER_TEMPLATE

START_LINE = SYSTEM_PROMPT[SYSTEM_PROMPT.index("- Start with the direct answer."):SYSTEM_PROMPT.index("- End each sentence")]
OCTOBER_LINE = ('- Start with the direct answer (for example "Yes," or "No,"), then give the key details: deadlines, numbers, '
                'who decides, and exceptions.\n')
WHOLE_LINE = ('- Start with the direct answer, and answer every part of the question. Then say what the outcome depends on: the '
              'condition, exception, deadline or number in the passages that matters for this student, and who decides.\n')
EXAMPLE = """

Example, about another document:
Passages: [1] A resident may keep one bicycle in the storage room if it has a permit. [2] Permits are issued by the \
front desk and cost 5 dollars. [3] Bicycles in hallways are removed after 24 hours.
Question: can i leave my bike in the hallway for the weekend and where else can it go
Answer: No, a bicycle left in a hallway is removed after 24 hours [3]. You can keep one bicycle in the storage room if it \
has a permit [1]. The front desk issues permits for 5 dollars [2]."""
FACTS = """

Work in two steps, with these exact labels:
FACTS: one line with every fact in the passages that this student needs, a few words each: the answer to each part of the \
question, then conditions, exceptions, deadlines, numbers and who decides. Leave out facts that don't matter for the question.
ANSWER: the spoken reply, following all the rules above and using those facts."""
CHECK = """Passages from the Code of Student Conduct:

{passages}

Question: {question}

Draft answer: {draft}

Compare the draft with the passages. Does it miss a part of the question, or a condition, exception, deadline, number or \
person who decides that changes what this student should do? Does it say anything the passages do not support? Write the \
final answer: the draft unchanged if it is complete, otherwise the corrected one. Reply with the final answer only."""


def with_start(line: str) -> str:
    return SYSTEM_PROMPT.replace(START_LINE, line)


SYSTEMS = {"current": SYSTEM_PROMPT, "october": with_start(OCTOBER_LINE), "whole": with_start(WHOLE_LINE),
           "example": with_start(WHOLE_LINE) + EXAMPLE, "facts": with_start(WHOLE_LINE) + FACTS,
           "check": with_start(WHOLE_LINE)}


def passages_path(split: str, search: str):
    return NEW_RESULTS / f"{split}.{search}.passages.json"


def run_name(split: str, search: str, variant: str, model: str | None = None, k: int = 4) -> str:
    """dev2.default.current, with the model and the number of passages when they are not the usual ones."""
    return ".".join([split, search, variant] + ([model.split("/")[-1]] if model else []) + ([f"k{k}"] if k != 4 else []))


def save_passages(split: str, name: str, k: int) -> None:
    from search_experiments import REWRITES, Lab, search
    items = load_questions(split)
    rewrites = json.loads(REWRITES.read_text()) if REWRITES.exists() else {}
    lab = Lab([q["question"] for q in items], rewrites)
    out = {}
    for q in items:
        ranked, _ = search(lab, name, q["question"])
        out[q["id"]] = [{"breadcrumb": lab.chunks[i].breadcrumb, "page": lab.chunks[i].page, "text": lab.chunks[i].text}
                        for i in ranked[:k]]
    passages_path(split, name).write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(f"{len(out)} questions, {k} passages each, search: {name}")


def answer_one(llm: LLM, variant: str, question: str, passages: list[dict]) -> dict:
    shown = "\n\n".join(PASSAGE_TEMPLATE.format(n=n, **p) for n, p in enumerate(passages, 1))
    messages = [{"role": "system", "content": SYSTEMS[variant]},
                {"role": "user", "content": USER_TEMPLATE.format(passages=shown, question=question)}]
    start = time.perf_counter()
    reply = llm.chat(messages)
    text, tokens, row = reply.text, reply.prompt_tokens + reply.completion_tokens, {}
    if variant == "facts":
        row["raw"], match = text, re.search(r"ANSWER:\s*(.+)", text, re.S)
        text = match.group(1).strip() if match else re.sub(r"^FACTS:.*?(\n|$)", "", text, flags=re.S).strip() or REFUSAL
    if variant == "check":
        row["draft"] = text
        second = llm.chat([messages[0], {"role": "user", "content": CHECK.format(passages=shown, question=question, draft=text)}])
        text, tokens = second.text or text, tokens + second.prompt_tokens + second.completion_tokens
    return {"text": text, "tokens": tokens, "total_s": time.perf_counter() - start, "ttft_s": reply.ttft_s, **row}


def answer(split: str, search: str, variants: list[str], provider: str, model: str | None, k: int, limit: int | None) -> None:
    llm = LLM(LLMConfig.from_env(provider, model))
    saved, items = json.loads(passages_path(split, search).read_text()), load_questions(split)[:limit]
    named = model or (None if provider == "ollama" else llm.cfg.model)
    paths = {v: NEW_RESULTS / f"{run_name(split, search, v, named, k)}.jsonl" for v in variants}
    done = {v: load_jsonl(paths[v]) for v in variants}
    todo = [(v, q) for q in items for v in variants if q["id"] not in done[v]]
    print(f"{llm.name}: {len(todo)} answers to write", flush=True)
    llm.calls = LOCAL_REFRESH_EVERY                      # start from a fresh model
    for i, (v, q) in enumerate(todo, 1):                 # all variants of a question in a row, so a stop leaves pairs
        if provider == "ollama" and llm.calls >= LOCAL_REFRESH_EVERY:
            llm.free_prompt_cache()
        row = answer_one(llm, v, q["question"], saved[q["id"]][:k])
        append_jsonl(paths[v], {"id": q["id"], "model": llm.name, "variant": v, **row})
        print(f"  [{i}/{len(todo)}] {q['id']} {v} {row['total_s']:.1f}s {row['text'][:80]!r}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["passages", "answer"])
    parser.add_argument("--split", default="dev2")
    parser.add_argument("--search", default="default", help="a configuration of eval/search_experiments.py")
    parser.add_argument("--variant", nargs="+", choices=list(SYSTEMS), default=list(SYSTEMS))
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--k", type=int, default=4, help="passages given to the model")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    NEW_RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command == "passages":
        save_passages(args.split, args.search, 8)
    else:
        answer(args.split, args.search, args.variant, args.provider, args.model, args.k, args.limit)


if __name__ == "__main__":
    main()
