"""How long the listener waits, before and after December 2026: the whole app, both versions on the same questions.

    python eval/latency_versions.py --provider ollama        # about 6 minutes on a laptop that is otherwise idle

Conversations of four practice questions each, the version that goes first alternating, search models warm. What the app
does in the background while it reads an answer out (app.Background) is finished before the next question and not
counted, as for a listener who hears the answer to its end. "Now" has the search of the locked test, like the other numbers in
that table. Writes eval/results/new_questions/latency_<provider>.json.
"""

import argparse
import json
import time

from common import NEW_RESULTS, load_questions, percentile
from e2e_eval import first_sentence_timer

from app import Background
from echosight.config import FIRST_SEARCH, TESTED_SEARCH, LLMConfig
from echosight.llm import LLM, LOCAL_REFRESH_EVERY
from echosight.rag import EchoSight
from echosight.retrieval import Retriever

TURNS = 4            # questions in one conversation


def conversation(assistant: EchoSight, questions: list[dict]):
    """Ask the questions one after another, each with the conversation so far, and yield what each one took."""
    llm, background, history = assistant.llm, Background(assistant), []
    background.work(free_memory=True)
    for turn, q in enumerate(questions, 1):
        if llm.calls >= LOCAL_REFRESH_EVERY:
            background.work(free_memory=True)
        waited, start = llm.waited_s, time.perf_counter()
        stream, first = first_sentence_timer(start)
        answer = assistant.ask(q["question"], on_text=stream.feed, history=history)
        total = time.perf_counter() - start
        stream.flush()
        waited = llm.waited_s - waited
        history.append((q["question"], answer.text))
        yield {"id": q["id"], "turn": turn, "first_sentence_s": (first["first"] or total) - waited, "total_s": total - waited,
               "rewrite_s": answer.timings.get("rewrite_s", 0.0), "search_s": answer.timings["retrieval_s"], "tokens": answer.tokens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--conversations", type=int, default=2)
    args = parser.parse_args()
    llm = LLM(LLMConfig.from_env(args.provider))
    versions = {"before": EchoSight(Retriever(FIRST_SEARCH), llm), "now": EchoSight(Retriever(TESTED_SEARCH), llm)}
    questions, rows = load_questions("dev2", answerable=True), []
    for assistant in versions.values():
        assistant.retriever.search("warm up the search models")
    for i in range(args.conversations):
        for name in sorted(versions, reverse=i % 2 == 1):
            for row in conversation(versions[name], questions[i * TURNS:(i + 1) * TURNS]):
                rows.append({"version": name, "conversation": i + 1, **row})
                print(f"  {row['id']} {name:6s} first sentence {row['first_sentence_s']:5.1f} s, all {row['total_s']:5.1f} s", flush=True)
    summary = {name: {key: percentile([r[key] for r in rows if r["version"] == name], 50)
                      for key in ("first_sentence_s", "total_s", "rewrite_s", "search_s", "tokens")} for name in versions}
    (NEW_RESULTS / f"latency_{args.provider}.json").write_text(json.dumps(
        {"model": llm.name, "questions": args.conversations * TURNS, "conversations": args.conversations,
         "medians": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
