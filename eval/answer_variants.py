"""Answers for the second question set: styles on the practice questions, then the final test.

    python eval/answer_variants.py passages --split dev2 --search rewrite                  # no answers yet
    python eval/answer_variants.py evidence --split dev2 --runs default rewrite rewrite.k8       # what the model is given
    python eval/answer_variants.py answer --split dev2 --search rewrite --variant current october
    python eval/point_judge.py grade dev2.rewrite.current dev2.rewrite.october --split dev2

Would shorter answers mislead less? `cut --runs dev2.rewrite.current.k8 conversation.now` writes the same answers without what
comes after the second sentence (<run>.two.jsonl), to be graded with point_judge.py.

The final test: `passages` for `default` and `rewrite` (offline) or `hosted` (default mode) with --split test2, then
`answer --split test2 --runs default.current rewrite.current.k8`, or with `hosted.current.k8 --provider groq`.

Passages are searched once and saved, so every variant gets exactly the same ones and the search models need not
share an 8 GB laptop with the language model. A variant's extra steps are part of its time.
"""

import argparse
import json
import re
import time

from common import NEW_RESULTS, load_questions
from e2e_eval import append_jsonl, load_jsonl

from echosight.config import FIRST_SEARCH, TESTED_SEARCH, LLMConfig, RetrievalConfig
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


NAMED = """
- The office that runs the conduct process is the Office of Student Conduct and Conflict Resolution (OSCCR).
- The listener does not see the passages, so never mention them."""
FIT = """
- Use only the rule that fits the student's situation, and leave out what else the passages say. If somebody else broke \
the rule, say what happens to them, not to the student."""
SENTENCE_END = re.compile(r"[.!?][\"')\u201d\u2019]*(?:\s*\[\d+\])*(?=\s|$)")       # with the citations after it


def with_start(line: str) -> str:
    return SYSTEM_PROMPT.replace(START_LINE, line)


SYSTEMS = {"current": SYSTEM_PROMPT, "october": with_start(OCTOBER_LINE), "whole": with_start(WHOLE_LINE),
           "example": with_start(WHOLE_LINE) + EXAMPLE, "facts": with_start(WHOLE_LINE) + FACTS,
           "check": with_start(WHOLE_LINE), "named": SYSTEM_PROMPT + NAMED, "fit": SYSTEM_PROMPT + NAMED + FIT}


def passages_path(split: str, search: str):
    return NEW_RESULTS / f"{split}.{search}.passages.json"


def run_name(split: str, search: str, variant: str, model: str | None = None, k: int = 4) -> str:
    """dev2.default.current, with the model and the number of passages when they are not the usual ones."""
    return ".".join([split, search, variant] + ([model.split("/")[-1]] if model else []) + ([f"k{k}"] if k != 4 else []))


# Searches of the app, by name, with the provider that rewrites the questions: until December 2026, in the locked test
# (offline and hosted), and since then without the re-ranker.
SEARCHES = {"default": (FIRST_SEARCH, None), "votes": (TESTED_SEARCH, None),
            "rewrite": (TESTED_SEARCH, "ollama"), "hosted": (TESTED_SEARCH, "groq"), "plain": (RetrievalConfig(), "ollama"),
            "plain_hosted": (RetrievalConfig(), "groq")}


def save_passages(split: str, name: str, k: int, rest: bool = False) -> None:
    """The first k passages for every question, once it has been rewritten (eval/search_experiments.py rewrite). With
    rest, a question that got no usable rewrite is searched on its own, as the app does."""
    from echosight.retrieval import Retriever
    from search_experiments import load_rewrites
    cfg, provider = SEARCHES[name]
    path, rules = passages_path(split, name), load_rewrites(provider) if provider else {}
    out = json.loads(path.read_text()) if path.exists() else {}
    todo = [q for q in load_questions(split) if q["id"] not in out and (not provider or rest or q["question"] in rules)]
    retriever = Retriever(cfg) if todo else None
    for q in todo:
        hits = retriever.search(q["question"], k, also=rules.get(q["question"]))
        out[q["id"]] = [{"breadcrumb": h.chunk.breadcrumb, "page": h.chunk.page, "text": h.chunk.text} for h in hits]
    path.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(f"{len(todo)} questions searched, {len(out)} of {len(load_questions(split))} saved, {k} passages each, search: {name}")


def evidence(split: str, runs: list[str], save: str | None) -> dict:
    """How much of the needed evidence the model is given: "search" or "search.k8", each compared with the first one."""
    from common import covers, markdown_table, mean
    from compare_arms import paired_bootstrap
    from point_judge import topic_interval
    items = load_questions(split, answerable=True)
    topics, rows, found = {q["id"]: q["topic"] for q in items}, [], {}
    for run in runs:
        search, *k = run.split(".")
        k, saved = int(k[0][1:]) if k else 4, json.loads(passages_path(split, search).read_text())
        found[run] = {q["id"]: mean(any(covers(p["text"], group) for p in saved[q["id"]][:k]) for group in q["evidence"]) for q in items}
        rows.append({"run": run, "passages": str(k), "evidence": mean(found[run].values()), "all": mean(v == 1 for v in found[run].values()),
                     "none": mean(v == 0 for v in found[run].values()),
                     **{kind: mean(found[run][q["id"]] for q in items if q["type"] == kind) for kind in ("single", "multi")}})
    result = {"split": split, "questions": len(items), "rows": rows, "comparisons": {}}
    text = markdown_table(rows, [("run", "Search"), ("passages", "Passages given"), ("evidence", "Needed evidence among them"),
                                 ("all", "All of it"), ("none", "None of it"), ("single", "Questions that ask one thing"),
                                 ("multi", "Questions that ask several things")])
    for run in runs[1:]:
        new, old = found[run], found[runs[0]]
        d = result["comparisons"][f"{run} - {runs[0]}"] = {
            **paired_bootstrap(new, old), "ci95_topics": topic_interval(new, old, topics),
            "better": sum(new[i] > old[i] for i in new), "worse": sum(new[i] < old[i] for i in new)}
        text += (f"\n\n{run} minus {runs[0]}: {d['difference']:+.1%} [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}], by topic "
                 f"[{d['ci95_topics'][0]:+.1%}, {d['ci95_topics'][1]:+.1%}], better on {d['better']} and worse on {d['worse']} questions")
    if save:
        (NEW_RESULTS / f"{save}.json").write_text(json.dumps(result, indent=1))
        (NEW_RESULTS / f"{save}.md").write_text(f"{text}\n\n{len(items)} answerable questions of `{split}`.\n")
    print(text)
    return result


def answer_one(llm: LLM, variant: str, question: str, passages: list[dict]) -> dict:
    shown = "\n\n".join(PASSAGE_TEMPLATE.format(n=n, **p) for n, p in enumerate(passages, 1))
    messages = [{"role": "system", "content": SYSTEMS[variant]},
                {"role": "user", "content": USER_TEMPLATE.format(passages=shown, question=question)}]
    waited, start = llm.waited_s, time.perf_counter()
    reply = llm.chat(messages)
    text, tokens, row = reply.text, reply.prompt_tokens + reply.completion_tokens, {}
    if variant == "facts":
        row["raw"], match = text, re.search(r"ANSWER:\s*(.+)", text, re.S)
        text = match.group(1).strip() if match else re.sub(r"^FACTS:.*?(\n|$)", "", text, flags=re.S).strip() or REFUSAL
    if variant == "check":
        row["draft"] = text
        second = llm.chat([messages[0], {"role": "user", "content": CHECK.format(passages=shown, question=question, draft=text)}])
        text, tokens = second.text or text, tokens + second.prompt_tokens + second.completion_tokens
    waited = llm.waited_s - waited                       # waiting for a free limit is not the app's speed
    return {"text": text, "tokens": tokens, "total_s": time.perf_counter() - start - waited,
            "ttft_s": reply.ttft_s - waited if reply.ttft_s else None, **row}


def answer(split: str, runs: list[str], provider: str, model: str | None, limit: int | None) -> None:
    """Each run is "search.style" or "search.style.k8". Every question goes through all runs before the next one starts."""
    llm = LLM(LLMConfig.from_env(provider, model))
    named = model or (None if provider == "ollama" else llm.cfg.model)
    plans = []
    for run in runs:
        search, variant, *k = run.split(".")
        k = int(k[0][1:]) if k else 4
        path = NEW_RESULTS / f"{run_name(split, search, variant, named, k)}.jsonl"
        plans.append((variant, k, json.loads(passages_path(split, search).read_text()), path, load_jsonl(path)))
    todo = [(plan, q) for q in load_questions(split)[:limit] for plan in plans if q["id"] not in plan[4] and q["id"] in plan[2]]
    print(f"{llm.name}: {len(todo)} answers to write", flush=True)
    llm.calls = LOCAL_REFRESH_EVERY                      # start from a fresh model
    for i, ((variant, k, saved, path, _), q) in enumerate(todo, 1):
        if provider == "ollama" and llm.calls >= LOCAL_REFRESH_EVERY:
            llm.free_prompt_cache()
        row = answer_one(llm, variant, q["question"], saved[q["id"]][:k])
        append_jsonl(path, {"id": q["id"], "model": llm.name, "variant": variant, **row})
        shown = "" if split.startswith("test") else repr(row["text"][:80])      # nobody reads test answers before the choice
        print(f"  [{i}/{len(todo)}] {q['id']} {path.stem} {row['total_s']:.1f}s {shown}", flush=True)


def cut(runs: list[str], sentences: int = 2) -> None:
    for run in runs:
        path = NEW_RESULTS / f"{run}.two.jsonl"
        path.unlink(missing_ok=True)
        for i, row in load_jsonl(NEW_RESULTS / f"{run}.jsonl").items():
            ends = [m.end() for m in SENTENCE_END.finditer(row["text"])]
            append_jsonl(path, {"id": i, "text": row["text"][:ends[sentences - 1]] if len(ends) > sentences else row["text"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["passages", "evidence", "answer", "cut"])
    parser.add_argument("--split", default="dev2")
    parser.add_argument("--search", choices=list(SEARCHES), default="default")
    parser.add_argument("--variant", nargs="+", choices=list(SYSTEMS), default=list(SYSTEMS))
    parser.add_argument("--runs", nargs="+", help="for example default.current rewrite.october.k8, instead of the three options")
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--k", type=int, default=4, help="passages given to the model")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rest", action="store_true", help="for passages: also the questions that got no usable rewrite")
    parser.add_argument("--save", help="for evidence: also write it to this name in eval/results/new_questions")
    args = parser.parse_args()
    NEW_RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command == "passages":
        save_passages(args.split, args.search, 8, args.rest)
    elif args.command == "evidence":
        evidence(args.split, args.runs, args.save)
    elif args.command == "cut":
        cut(args.runs)
    else:
        runs = args.runs or [f"{args.search}.{v}.k{args.k}" for v in args.variant]
        answer(args.split, runs, args.provider, args.model, args.limit)


if __name__ == "__main__":
    main()
